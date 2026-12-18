import asyncio
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import httpx
import pymupdf as pdf
from aiogram.types import FSInputFile

from .auto import needs_scan_ocr, prepare_auto, visible_scan_image
from .auto_budget import RequestBudget, RequestLimitReached
from .auto_layout import compose_one
from .auto_scan import segments
from .recovery import delay, recover, shorten
from .settings import MAX_OUTPUT, ROOT


def meter(source, start, span, title, unit):
    previous = None

    def update(current, total):
        nonlocal previous
        if not total:
            return
        percentage = start + int(span * current / total)
        if previous == (percentage, current):
            return
        previous = (percentage, current)
        path = source.parent / "progress.json"
        path.write_text(
            json.dumps([percentage, title, f"{unit} · {current} из {total}"]),
            encoding="utf8",
        )

    return update


async def watch(source, progress):
    path = source.parent / "progress.json"
    last = None
    while True:
        await asyncio.sleep(1)
        try:
            event = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if event != last and event[0] >= progress.percent and not progress.final:
            progress.set(*event)
            last = event


class UploadRejected(ValueError):
    """Retrying the identical source cannot repair this input."""


class TranslationAttempt(NamedTuple):
    reason: str
    requests: int


class AssemblySummary(NamedTuple):
    detail: str
    partial: bool


CAPTION_PREFIX = "Перевод на русский\n"
CAPTION_LIMIT = 1024
LIMIT_NOTE = "Достигнут заданный лимит запросов на одну попытку."

# Only these labels and page numbers are exposed in Telegram. Never surface
# document excerpts, rejected model output, IDs, or paths in a caption.
_DIAGNOSTIC_LABELS = {
    "technical-values": "Отклонён перевод с другими техническими значениями",
    "critical-wording": "Отклонён перевод с потерей важных формулировок",
    "invalid-translation": "Перевод не прошёл проверку",
    "ocr-evidence": "Недостаточно данных OCR",
    "ocr-no-text": "OCR не нашёл текст; проверьте страницу",
    "scan-verification": "Не удалось проверить области скана",
    "layout-fit": "Перевод не поместился",
    "layout-artwork": "Не заменяли текст рядом с графикой",
    "translation-missing": "Нет готового перевода",
    "layout-review": "Проверьте вёрстку",
    "small-print": "Проверьте мелкие подписи",
    "page-review": "Проверьте содержание страницы",
}
_SCAN_CODES = {"scan-input", "scan-geometry", "scan-response"}
_LAYOUT_ADVISORIES = {"layout-font", "layout-overlap"}


def _utf16_units(text):
    return len(text.encode("utf-16-le")) // 2


def _page_ranges(pages, budget):
    groups = []
    for page in sorted(pages):
        if groups and groups[-1][1] == page - 1:
            groups[-1][1] = page
        else:
            groups.append([page, page])
    parts, remaining, size = [], len(pages), 0
    for first, last in groups:
        token = str(first) if first == last else f"{first}–{last}"
        left = remaining - (last - first + 1)
        sep = 2 if parts else 0
        more = f" и ещё {left}" if left else ""
        if size + sep + _utf16_units(token + more) > budget:
            break
        parts.append(token)
        size += sep + _utf16_units(token)
        remaining = left
    if not parts:
        return f"всего {remaining}"  # Fixed labels leave room for normal page numbers.
    return ", ".join(parts) + (f" и ещё {remaining}" if remaining else "")


def _remember_causes(row, page, causes):
    codes = {code for code, count in row.get("diagnostics", {}).items() if count > 0}
    found = codes.intersection(_DIAGNOSTIC_LABELS)
    issues = [i[0] if isinstance(i, (tuple, list)) else i for i in row["issues"] if i]
    if codes & _SCAN_CODES or (not codes and "scan-region-review" in issues):
        found.add("scan-verification")
    if codes & _LAYOUT_ADVISORIES or any(issue not in {"no-cyrillic", "scan-region-review"} for issue in issues):
        found.add("layout-review")
    if row["small"]:
        found.add("small-print")
    # For older report rows, use the stored omissions. Diagnostic warnings on
    # their own don't imply that the verified local fallback left original text.
    incomplete = row.get("incomplete", bool(row["missing"] or row["miss"]))
    if incomplete and not codes:
        if row["miss"]:
            found.add("layout-fit")
        if row["missing"]:
            found.add("translation-missing")
    for code in found:
        causes[code].add(page)
    return incomplete


def _summary(page_count, causes, partial, notes=()):
    lines = [f"Страниц — {page_count}."]
    lines.extend(notes)
    if partial:
        lines.append("Часть текста оставлена в оригинале.")
    active = [
        (label + ": стр. ", causes[code])
        for code, label in _DIAGNOSTIC_LABELS.items() if causes.get(code)
    ]
    if active:
        budget = CAPTION_LIMIT - _utf16_units(CAPTION_PREFIX + "\n".join(lines))
        budget -= sum(1 + _utf16_units(label) + 1 for label, _ in active)
        per_list = budget // len(active)
        for label, pages in active:
            lines.append(label + _page_ranges(pages, per_list) + ".")
    return AssemblySummary("\n".join(lines), partial)


def _translation_client(key, maximum):
    budget = RequestBudget(maximum) if maximum is not None else None
    opts = {"event_hooks": {"request": [budget.before_request]}} if budget is not None else {}
    return httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=85, **opts), budget


def prepare_upload(source, cache, tessdata, max_pages=None):
    try:
        with pdf.open(source) as doc:
            if not doc.is_pdf or doc.needs_pass or not len(doc):
                raise UploadRejected("Нужен непустой PDF без пароля.")
            if max_pages is not None and len(doc) > max_pages:
                raise UploadRejected(
                    f"В PDF {len(doc)} стр., допустимо до {max_pages}. Пришлите файл по частям."
                )
            for page in doc:
                if page.rotation:
                    raise UploadRejected("Повернутые страницы пока не поддерживаются.")
                if max(page.rect) > 4000 or page.rect.get_area() > 6000000:
                    raise UploadRejected(
                        "Страница слишком велика для безопасной отрисовки."
                    )
                if (
                    needs_scan_ocr(page)
                    and not (tessdata / "eng.traineddata").is_file()
                ):
                    raise UploadRejected("Для сканов на сервере нужен eng.traineddata.")
    except pdf.FileDataError:
        raise UploadRejected("Не удалось открыть PDF.") from None
    jobs = prepare_auto(
        source, cache, tessdata, meter(source, 11, 8, "Читаю инструкцию", "Страницы")
    )
    empty_ocr = []
    for index, path in enumerate(jobs):
        data = json.loads(path.read_text(encoding="utf8"))
        if data["source"]:
            return jobs
        if data["ocr"] and not data["items"]:
            empty_ocr.append(index)
    if empty_ocr:
        with pdf.open(source) as doc:
            scanned = {i + 1 for i in empty_ocr if visible_scan_image(doc[i])}
        if scanned:
            raise UploadRejected(
                f"OCR не нашёл текст: стр. {_page_ranges(scanned, 90)}. "
                "Если на этих страницах есть текст, пришлите чёткий скан или PDF с текстовым слоем."
            )
    raise UploadRejected("В документе не найден английский текст для перевода.")


def translate_upload(source, cache, jobs, key, max_requests=None):
    import time

    client, budget = _translation_client(key, max_requests)

    def result(reason):
        return TranslationAttempt(reason, budget.attempts if budget else 0)

    with client:
        reason = recover(
            client, jobs, meter(source, 20, 47, "Перевожу текст", "Фрагменты")
        )
        if reason:
            return result(reason)
        meter(source, 68, 1, "Проверяю перевод", "Страницы")(len(jobs), len(jobs))
        for attempt in range(3):
            try:
                segments(client, [source], cache, 2)
                return result("")
            except RequestLimitReached:
                return result("request-limit")
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code in (401, 402, 403):
                    return result("balance" if code == 402 else "auth")
                pause = delay(exc.response, attempt)
                if pause > 180:
                    return result("unavailable")
            except (ValueError, TypeError, KeyError, IndexError, httpx.HTTPError):
                pause = 3 * 2**attempt
            if attempt < 2:
                time.sleep(pause)
    return result("unavailable")


def _assemble_upload(source, cache, output, limit, key=None, jobs=None, reason="", max_requests=None, footer=None):
    limited = reason == "request-limit"
    rows = compose_one(
        (source, cache, output),
        partial=True,
        tick=meter(source, 70, 19, "Собираю PDF", "Страницы"),
    )
    if key and not reason and any(r["miss"] and not r["ocr"] for r in rows):
        meter(source, 90, 1, "Уточняю длинные подписи", "Страницы")(
            len(rows), len(rows)
        )
        client, budget = _translation_client(key, max_requests)
        with client:
            if shorten(client, jobs, rows):
                rows = compose_one((source, cache, output), partial=True)
        limited = budget is not None and budget.exhausted
    if output.stat().st_size > limit:
        raise ValueError("Получившийся PDF превышает лимит отправки Telegram.")

    causes = defaultdict(set)
    partial = False
    has_translation = any(row["blocks"] and "no-cyrillic" not in row["issues"] for row in rows)
    verify = meter(source, 92, 2, "Проверяю PDF", "Страницы")
    with pdf.open(output) as doc:
        for index, (page, row) in enumerate(zip(doc, rows, strict=True), 1):
            if "font" in row["issues"] or any(
                isinstance(i, (list, tuple)) and i and i[0] == "outside" for i in row["issues"]
            ):
                raise ValueError(f"Повреждён текст документа на стр. {index}. PDF не отправлен.")
            missed = _remember_causes(row, index, causes)
            partial |= missed
            if has_translation:
                page.get_pixmap(matrix=pdf.Matrix(0.5, 0.5))
                verify(index, len(rows))
                already_flagged = any(
                    index in causes[code] for code in ("ocr-no-text", "ocr-evidence", "scan-verification")
                )
                if (not missed and not already_flagged and "no-cyrillic" in row["issues"]
                        and page.get_pixmap(matrix=pdf.Matrix(0.2, 0.2)).color_topusage()[0] < 0.999):
                    causes["page-review"].add(index)
    notes = []
    if limited:
        notes.append(LIMIT_NOTE)
    if reason == "unavailable":
        notes.append("Сервис перевода временно недоступен.")
    if has_translation and footer and footer.url:
        from .footer_pdf import apply_footer

        notes.append(apply_footer(output, footer, limit).note)
    report = _summary(len(rows), causes, has_translation and partial, notes)
    if not has_translation:
        if limited:
            raise RequestLimitReached(report.detail)
        raise ValueError("Не удалось разместить русский текст. PDF не отправлен.\n" + report.detail)
    return report


def assemble_upload(source, cache, output, limit, key=None, jobs=None, reason="", max_requests=None, footer=None):
    """Compatibility wrapper for callers that only need the human-readable detail."""
    return _assemble_upload(source, cache, output, limit, key, jobs, reason, max_requests, footer).detail


async def deliver_auto(
    m, progress, run_pdf, source, output, cache, key, limit=MAX_OUTPUT, transfer=None,
    *, max_pages=None, max_requests=None, footer=None
):
    watcher = asyncio.create_task(watch(source, progress))
    try:
        progress.set(11, "Читаю инструкцию")
        jobs = await run_pdf(
            prepare_upload,
            source,
            cache,
            Path(os.getenv("MANUALBOT_OCR_DIR") or ROOT / "local" / "ocr"),
            max_pages,
        )
        progress.set(20, "Перевожу текст", f"Страниц — {len(jobs)}")
        reason, attempts = await run_pdf(translate_upload, source, cache, jobs, key, max_requests)
        if reason in ("balance", "auth"):
            progress.set(
                69,
                "Перевод приостановлен",
                "Пополните баланс и нажмите «Повторить»."
                if reason == "balance"
                else "Проверьте доступ к сервису перевода.",
                outcome="error",
            )
            return True
        progress.set(70, "Собираю PDF")
        remaining = max_requests - attempts if max_requests is not None else None
        report = await run_pdf(
            _assemble_upload, source, cache, output, limit, key, jobs, reason, remaining, footer
        )
    except RequestLimitReached as exc:
        reason_detail = str(exc) or LIMIT_NOTE
        progress.set(progress.percent, "Перевод приостановлен",
                     f"{reason_detail} Можно продолжить с сохранённого места.", outcome="error")
        return True
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
    stem = (
        re.sub(r"[^\w .-]", "_", Path((m.document.file_name or "manual.pdf").replace(chr(92), "/")).stem)[
            :87
        ].strip(" .")
        or "manual"
    )
    progress.set(95, "Отправляю PDF")
    caption = CAPTION_PREFIX + report.detail
    if transfer and output.stat().st_size > MAX_OUTPUT:
        await transfer.send(m.from_user.id, output, stem + "_RU.pdf", caption, progress)
    else:
        await m.answer_document(
            FSInputFile(output, filename=stem + "_RU.pdf"),
            caption=caption,
            request_timeout=600,
        )
    if report.partial:
        progress.set(
            99,
            "Отправил доступный перевод",
            "Можно продолжить с сохранённого места.",
            outcome="partial",
        )
        return True
    progress.set(
        100, "PDF отправлен", "Можно прислать следующую инструкцию.", outcome="success"
    )
    return False

import asyncio
import json
import os
import re
from pathlib import Path
from typing import NamedTuple

import httpx
import pymupdf as pdf
from aiogram.types import FSInputFile

from .auto import prepare_auto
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


LIMIT_NOTE = "Достигнут заданный лимит запросов на одну попытку."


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
                    len(page.get_text().strip()) < 15
                    and not (tessdata / "eng.traineddata").is_file()
                ):
                    raise UploadRejected("Для сканов на сервере нужен eng.traineddata.")
    except pdf.FileDataError:
        raise UploadRejected("Не удалось открыть PDF.") from None
    jobs = prepare_auto(
        source, cache, tessdata, meter(source, 11, 8, "Читаю инструкцию", "Страницы")
    )
    if not any(json.loads(p.read_text(encoding="utf8"))["source"] for p in jobs):
        raise UploadRejected("В документе не найден английский текст для перевода.")
    return jobs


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


def assemble_upload(source, cache, output, limit, key=None, jobs=None, reason="", max_requests=None):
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
    if not any(r["blocks"] and "no-cyrillic" not in r["issues"] for r in rows):
        if limited:
            raise RequestLimitReached
        raise ValueError("Не удалось разместить русский текст.")
    warnings = []
    verify = meter(source, 92, 2, "Проверяю PDF", "Страницы")
    with pdf.open(output) as doc:
        for page, row in zip(doc, rows, strict=True):
            if "font" in row["issues"] or any(
                isinstance(i, list) and i[0] == "outside" for i in row["issues"]
            ):
                raise ValueError("Повреждён текст документа.")
            page.get_pixmap(matrix=pdf.Matrix(0.5, 0.5))
            verify(row["page"], len(rows))
            if (
                row["missing"]
                or any(i != "no-cyrillic" for i in row["issues"])
                or row["miss"]
                or row["small"]
                or (
                    "no-cyrillic" in row["issues"]
                    and page.get_pixmap(matrix=pdf.Matrix(0.2, 0.2)).color_topusage()[0]
                    < 0.999
                )
            ):
                warnings.append(str(row["page"]))
    detail = f"Страниц — {len(rows)}." + (f" {LIMIT_NOTE}" if limited else "")
    skipped = [str(row["page"]) for row in rows if row["missing"] or row["miss"]]
    if skipped:
        return (
            detail
            + " Часть текста осталась в оригинале на стр. "
            + ", ".join(skipped[:25])
            + (" и др." if len(skipped) > 25 else ".")
        )
    if warnings:
        detail += (
            " Проверьте мелкие подписи или пропуски на стр. "
            + ", ".join(warnings[:20])
            + (" и др." if len(warnings) > 20 else ".")
        )
    return detail


async def deliver_auto(
    m, progress, run_pdf, source, output, cache, key, limit=MAX_OUTPUT, transfer=None,
    *, max_pages=None, max_requests=None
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
        detail = await run_pdf(
            assemble_upload, source, cache, output, limit, key, jobs, reason, remaining
        )
    except RequestLimitReached:
        progress.set(progress.percent, "Перевод приостановлен",
                     f"{LIMIT_NOTE} Можно продолжить с сохранённого места.", outcome="error")
        return True
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
    stem = (
        re.sub(r"[^\w .-]", "_", Path(m.document.file_name or "manual.pdf").stem)[
            :87
        ].strip(" .")
        or "manual"
    )
    progress.set(95, "Отправляю PDF")
    caption = "Перевод на русский\n" + detail
    if transfer and output.stat().st_size > MAX_OUTPUT:
        await transfer.send(m.from_user.id, output, stem + "_RU.pdf", caption, progress)
    else:
        await m.answer_document(
            FSInputFile(output, filename=stem + "_RU.pdf"),
            caption=caption,
            request_timeout=600,
        )
    if "осталась в оригинале" in detail:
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

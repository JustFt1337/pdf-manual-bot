"""Delivery diagnostics are localized, bounded and independent of job status."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import pymupdf as pdf

from manualbot import auto_bot
from manualbot.progress import Progress


def row(*, diagnostics=None, incomplete=None, missing=(), miss=(), issues=(), blocks=True):
    result = {
        "diagnostics": diagnostics or {}, "missing": list(missing), "miss": list(miss),
        "issues": list(issues), "small": [], "blocks": [[0, 10, []]] if blocks else [],
        "ocr": True,
    }
    if incomplete is not None:
        result["incomplete"] = incomplete
    return result


class AutoDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    def test_report_lists_distinct_causes_and_deduplicates_scan_checks(self):
        causes = defaultdict(set)
        self.assertTrue(auto_bot._remember_causes(row(
            diagnostics={"technical-values": 2, "ocr-evidence": 1, "scan-input": 3,
                         "scan-geometry": 2, "scan-response": 1},
            incomplete=True, missing=(15, 17), issues=("scan-region-review",),
        ), 1, causes))
        self.assertTrue(auto_bot._remember_causes(row(
            diagnostics={"technical-values": 1, "layout-fit": 2}, incomplete=True,
            miss=((9, "PRIVATE TRANSLATION"),),
        ), 2, causes))
        detail = auto_bot._summary(2, causes, True).detail
        self.assertIn("техническими значениями: стр. 1–2.", detail)
        self.assertIn("Недостаточно данных OCR: стр. 1.", detail)
        self.assertIn("Не удалось проверить области скана: стр. 1.", detail)
        self.assertIn("Перевод не поместился: стр. 2.", detail)
        self.assertNotIn("Нет готового перевода", detail)
        self.assertNotIn("PRIVATE", detail)

    def test_precise_scan_diagnostics_suppress_legacy_generic_warning(self):
        causes = defaultdict(set)
        self.assertTrue(auto_bot._remember_causes(row(
            diagnostics={"technical-values": 1, "ocr-evidence": 1},
            incomplete=True, issues=("scan-region-review",),
        ), 1, causes))
        self.assertNotIn("scan-verification", causes)
        self.assertEqual(causes["technical-values"], {1})
        self.assertEqual(causes["ocr-evidence"], {1})
        auto_bot._remember_causes(row(issues=("scan-region-review",)), 2, causes)
        self.assertEqual(causes["scan-verification"], {2})

    def test_caption_with_all_causes_has_utf16_bound_and_keeps_reason_labels(self):
        pages = set(range(1, 100000, 2))
        causes = {key: pages for key in auto_bot._DIAGNOSTIC_LABELS}
        report = auto_bot._summary(100000, causes, True, (
            auto_bot.LIMIT_NOTE, "Сервис перевода временно недоступен.",
        ))
        caption = auto_bot.CAPTION_PREFIX + report.detail
        self.assertLessEqual(len(caption.encode("utf-16-le")) // 2, 1024)
        self.assertIn("и ещё", caption)
        for label in auto_bot._DIAGNOSTIC_LABELS.values():
            self.assertIn(label, caption)

    async def test_advisory_ocr_with_verified_fallback_has_success_status(self):
        report = row(diagnostics={"ocr-evidence": 2, "scan-response": 1}, incomplete=False, missing=(22,))
        result, progress, sent = await self._deliver(report)
        self.assertFalse(result)
        self.assertEqual(progress.outcome, "success")
        self.assertIn("Недостаточно данных OCR: стр. 1", sent.kwargs["caption"])
        self.assertNotIn("Часть текста оставлена", sent.kwargs["caption"])
        self.assertEqual(sent.args[0].filename, "Manual_RU.pdf")
        self.assertNotIn("secret", sent.args[0].filename)

    async def test_explicit_partial_with_no_legacy_omissions_has_continue_status(self):
        result, progress, sent = await self._deliver(
            row(diagnostics={"technical-values": 1}, incomplete=True))
        self.assertTrue(result)
        self.assertEqual(progress.outcome, "partial")
        self.assertIn("другими техническими значениями: стр. 1", sent.kwargs["caption"])
        self.assertNotIn("осталась в оригинале", sent.kwargs["caption"])

    async def test_diagnostics_explain_no_verified_translation_without_sending(self):
        with self.assertRaisesRegex(ValueError, "Не удалось разместить русский текст") as failure:
            await self._deliver(row(
                diagnostics={"ocr-no-text": 1, "ocr-evidence": 1}, incomplete=True,
                blocks=False, issues=("no-cyrillic",),
            ))
        self.assertIn("OCR не нашёл текст", str(failure.exception))
        self.assertIn("Недостаточно данных OCR", str(failure.exception))
        self.assertIn("стр. 1", str(failure.exception))

    async def _deliver(self, report):
        with TemporaryDirectory() as work:
            folder = Path(work)
            src, output = folder / "input.pdf", folder / "out.pdf"
            with pdf.open() as doc:
                doc.new_page().insert_text((50, 50), "Sample")
                doc.save(output)
            msg = SimpleNamespace(
                document=SimpleNamespace(file_name=r"C:\secret\Manual.pdf"),
                answer_document=AsyncMock(),
            )
            progress = Progress("Manual.pdf", "offline", simple=True)

            async def local(function, *args):
                return function(*args)

            try:
                with (patch.object(auto_bot, "prepare_upload", return_value=[folder/"0001.json"]),
                      patch.object(auto_bot, "translate_upload", return_value=auto_bot.TranslationAttempt("", 0)),
                      patch.object(auto_bot, "compose_one", return_value=[report])):
                    result = await auto_bot.deliver_auto(msg, progress, local, src, output, folder, "fake")
                msg.answer_document.assert_awaited_once()
                return result, progress, msg.answer_document.await_args
            except ValueError:
                msg.answer_document.assert_not_awaited()
                raise

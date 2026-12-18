import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pymupdf as pdf

from manualbot.auto_bot import deliver_auto
from manualbot.progress import Progress
from manualbot.recovery import translation_issue

SOURCE = "Choose 12 hours and 24 hours format, and YYYY-MM-DD or DD-MM-YYYY."
RUSSIAN = "Выберите 12- или 24-часовой формат и YYYY-MM-DD или DD-MM-YYYY."


class ClockFormatTests(unittest.TestCase):
    def test_explicit_clock_adjectives_retain_their_units(self):
        for src, ru in [
            (SOURCE, RUSSIAN),
            ("Choose between 12 hours and 24 hours format, and YYYY-MM-DD or DD-MM-YYYY.", RUSSIAN),
            ("12- or 24-hour format", "12- или 24-часового формата"),
            ("12-hour or 24-hour clock", "12-часовой или 24-часовой формат"),
            ("24-hour time format", "24‑часовой формат"),
        ]:
            with self.subTest(src=src):
                self.assertIsNone(translation_issue(src, ru))
        for bad in [
            "Выберите 12 или 24-часовой формат и YYYY-MM-DD или DD-MM-YYYY.",
            RUSSIAN.replace("24-", "12-"),
            RUSSIAN.replace("часовой", "минутный"),
            RUSSIAN.replace("12- или 24-часовой", "12–24-часовой"),
            RUSSIAN.replace("YYYY-MM-DD", "DD-MM-YYYY"),
            RUSSIAN.replace(" или DD-MM-YYYY", ""),
            RUSSIAN.replace("YYYY-MM-DD", "YYYY/MM/DD"),
        ]:
            with self.subTest(bad=bad):
                self.assertEqual(translation_issue(SOURCE, bad), "technical-values")
        self.assertIsNone(translation_issue(SOURCE, RUSSIAN.replace("YYYY-MM-DD", "ГГГГ-ММ-ДД")))
        self.assertEqual(translation_issue("Wait 12 hours and 24 hours.",
                         "Ждите 12 или 24."), "technical-values")


class ClockDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_clock_choice_delivered_on_first_mock_reply(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out, cache = root/"in.pdf", root/"out.pdf", root/"cache"
            with pdf.open() as doc:
                page = doc.new_page()
                page.insert_text((36, 90), SOURCE)
                doc.save(src)

            async def local(fn, *args):
                return fn(*args)

            m = SimpleNamespace(document=SimpleNamespace(file_name="clock.pdf"),
                                answer_document=AsyncMock())
            progress = Progress("clock.pdf", "clock")
            with (patch("manualbot.auto_bot.httpx.Client"),
                  patch("manualbot.archive_packets.ask", return_value=({"0": RUSSIAN}, {})) as ask):
                retry = await deliver_auto(m, progress, local, src, out, cache, "fake")
            self.assertFalse(retry)
            self.assertEqual(progress.outcome, "success")
            ask.assert_called_once()
            m.answer_document.assert_awaited_once()
            with pdf.open(out) as rendered:
                text = " ".join(rendered[0].get_text().split())
                self.assertIn("24-часовой", text)
                self.assertIn("YYYY-MM-DD", text)
                self.assertNotIn("Choose", text)

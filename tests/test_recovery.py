import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pymupdf as pdf

from manualbot.archive import write
from manualbot.auto_bot import deliver_auto, prepare_upload
from manualbot.progress import Progress
from manualbot.recovery import delay, recover, shorten, valid


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name) / "0001.json"
        write(
            self.p,
            {
                "source": {"0": "Test", "1": "Volume"},
                "ru": {},
                "scan": False,
                "done": False,
            },
        )

    def run_gateway(self, replies):
        with patch("manualbot.archive_packets.ask", side_effect=replies) as ask:
            result = recover(None, [self.p], lambda *_: None)
        return result, ask.call_args_list

    def read(self):
        return json.loads(self.p.read_text(encoding="utf8"))

    def test_partial(self):
        _, calls = self.run_gateway(
            [({"0": "Тест"}, {}), ValueError(), ({"0": "Громкость"}, {})]
        )
        self.assertEqual(len(calls), 3)
        self.assertNotEqual(calls[0].args[3], calls[1].args[3])
        self.assertEqual(json.loads(calls[2].args[2]), {"0": "Volume"})
        self.assertTrue(self.read()["done"])
        self.assertFalse(self.run_gateway([])[1])

    def test_balance(self):
        res = httpx.Response(402, request=httpx.Request("POST", "https://example.org"))
        reason, calls = self.run_gateway(
            [httpx.HTTPStatusError("payment", request=res.request, response=res)]
        )
        self.assertEqual(reason, "balance")
        self.assertEqual(len(calls), 1)

    def test_limit(self):
        self.assertEqual(
            delay(httpx.Response(429, headers={"Retry-After": "17"}), 0), 17
        )
        _, calls = self.run_gateway([ValueError()] * 10)
        self.assertEqual(len(calls), 8)
        self.assertFalse(self.read()["done"])

    def test_numeric_contract_allows_localized_decimals_and_unit_names(self):
        self.assertTrue(valid("Step 2: set to 1.5 V", "Шаг 2: установите 1,5 В"))
        self.assertFalse(valid("Use 5 V (5 V max)", "Подайте 5 В"))
        self.assertFalse(valid("Use 5 V", "Подайте 50 В"))
        self.assertFalse(valid("Turn off", "Выключите на 10 секунд"))
        self.assertFalse(valid("Use 12.5 V", "Используйте 5,12 В"))
        self.assertFalse(valid("A: 5 V; B: 12 V", "A: 12 В; B: 5 В"))
        self.assertTrue(valid("Set -12 dB", "Установите −12 дБ"))
        self.assertFalse(valid("Set -12 dB", "Установите 12 дБ"))
        self.assertTrue(valid("X-12: 5-12 V", "X-12: 5–12 В"))

    def test_optional_editor_cannot_replace_valid_numeric_order(self):
        src = ("Use 12 V for the first input and 5 V for the second input. "
               "When the unit is not in use, disconnect both power supplies.")
        original = "Первый вход: 12 В, второй: 5 В."
        write(self.p, {"source": {"0": src}, "ru": {"0": original},
                       "scan": False, "done": True})
        revision = ("Для первого входа используйте 5 В, для второго входа используйте 12 В. "
                    "Если устройство не используется, отключите оба источника питания.")
        with patch("manualbot.archive_review.ask", return_value=({"0": revision}, {})) as editor:
            self.run_gateway([])
        editor.assert_called_once()
        self.assertEqual(self.read()["ru"]["0"], original)


    def test_compact(self):
        write(self.p, {"ru": {"0": "Проверка 4"}})
        with patch("manualbot.archive_packets.ask", return_value=({"0": "Тест 4"}, {})):
            self.assertTrue(
                shorten(None, [self.p], [{"ocr": False, "miss": [[0, "Проверка 4"]]}])
            )
        self.assertEqual(self.read()["revised"]["0"], "Тест 4")

class NumericDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_cache_and_bad_replies_leave_original_in_partial_pdf(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out, cache = root / "input.pdf", root / "edition.pdf", root / "cache"
            with pdf.open() as doc:
                page = doc.new_page()
                page.insert_text((50, 80), "Use a 12 V adapter.")
                page.insert_text((50, 200), "Connect the instrument.")
                doc.save(src)
            job, = prepare_upload(src, cache, root)
            data = json.loads(job.read_text(encoding="utf8"))
            unsafe = next(k for k, v in data["source"].items() if "12 V" in v)
            safe = next(k for k, v in data["source"].items() if "Connect" in v)
            data.update(ru={unsafe: "Используйте 120 В.", safe: "Подключите инструмент."},
                        revised={unsafe: "Подайте 120 В.", safe: "Подключите 99 приборов."},
                        reviewed={unsafe: "Старый вариант"}, done=True)
            write(job, data)

            async def local(fn, *args):
                return fn(*args)

            m = SimpleNamespace(document=SimpleNamespace(file_name="manual.pdf"),
                                answer_document=AsyncMock())
            progress = Progress("manual.pdf", "numeric")
            with (patch("manualbot.auto_bot.httpx.Client"),
                  patch("manualbot.archive_packets.ask", return_value=({"0": "Подайте 120 В."}, {})),
                  patch("manualbot.recovery.review", side_effect=httpx.ConnectError("offline"))):
                retry = await deliver_auto(m, progress, local, src, out, cache, "fake")
            self.assertTrue(retry)
            self.assertEqual(progress.outcome, "partial")
            m.answer_document.assert_awaited_once()
            self.assertIn("стр. 1", m.answer_document.await_args.kwargs["caption"])
            with pdf.open(out) as rendered:
                text = rendered[0].get_text()
                self.assertIn("12 V", text)
                self.assertIn("Подключите инструмент.", text)
                self.assertNotIn("120", text)
                self.assertNotIn("99", text)
            saved = json.loads(job.read_text(encoding="utf8"))
            self.assertEqual(saved["ru"], {safe: "Подключите инструмент."})
            self.assertFalse(saved["done"])
            self.assertFalse(saved["revised"])
            self.assertNotIn(unsafe, saved["reviewed"])

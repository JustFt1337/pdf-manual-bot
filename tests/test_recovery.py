import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pymupdf as pdf

from manualbot.archive import write
from manualbot.auto_budget import RequestLimitReached
from manualbot.auto_bot import deliver_auto, prepare_upload
from manualbot.progress import Progress
from manualbot.recovery import delay, recover, shorten, translation_issue, valid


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

    def test_calendar_decade_translation_is_persisted_without_retries(self):
        english = "The effect emulates an early 1980s guitar pedal. It adds two lower tones."
        russian = "Эффект имитирует гитарную педаль начала 1980-х годов. Он добавляет два более низких тона."
        write(self.p, {"source": {"0": english}, "ru": {}, "scan": False, "done": False})
        reason, calls = self.run_gateway([({"0": russian}, {})])
        self.assertEqual(reason, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.read()["ru"], {"0": russian})
        self.assertTrue(self.read()["done"])
        self.assertNotIn("translation_checks", self.read())

    def test_limit(self):
        self.assertEqual(
            delay(httpx.Response(429, headers={"Retry-After": "17"}), 0), 17
        )
        _, calls = self.run_gateway([ValueError()] * 10)
        self.assertEqual(len(calls), 8)
        self.assertFalse(self.read()["done"])

    def test_diagnostics_distinguish_omissions_mismatches_and_wording(self):
        for source, target, reason in (
            ("Set 5 mA.", None, "invalid-translation"),
            ("Set 5 mA.", " ", "invalid-translation"),
            ("Set 5 mA.", {"text": "5 мА"}, "invalid-translation"),
            ("Set 5 mA.", "Установите 5 А.", "technical-values"),
            ("Use no higher than 12 V.", "Используйте выше 12 В.", "technical-values"),
            ("Do not open.", "Откройте.", "critical-wording"),
            ("Do not open.", "Do not open.", "invalid-translation"),
            ('Press "ON".', 'Нажмите «OFF».', "critical-wording"),
            ("Check the cable.", "Check the cable.", "invalid-translation"),
            ("Set 5 mA.", "Установите 5 мА.", None),
        ):
            with self.subTest(source=source, target=target):
                self.assertEqual(translation_issue(source, target), reason)
                self.assertEqual(valid(source, target), reason is None)

    def test_cache_issues_survive_missing_replies_and_discard_obsolete_metadata(self):
        write(self.p, {
            "source": {"0": "Set 5 mA.", "1": "Do not touch.", "2": "Press Start.", "3": "Test"},
            "ru": {"0": "Установите 5 А.", "1": "Коснитесь.", "3": "Тест"},
            "revised": {"3": "Тест 99"},
            "translation_checks": {"9": "technical-values", "3": "technical-values", "2": "bogus"},
            "scan": False, "done": False,
        })
        with patch("manualbot.archive_packets.ask", return_value=({}, {})):
            self.assertEqual(recover(None, [self.p], lambda *_: None), "")
        result = self.read()
        self.assertEqual(result["ru"], {"3": "Тест"})
        self.assertEqual(result["translation_checks"], {
            "0": "technical-values", "1": "critical-wording", "2": "invalid-translation",
        })
        self.assertFalse(result["revised"])
        self.assertFalse(result["done"])

    def test_split_retry_keeps_observed_mismatch_when_whole_replies_are_missing(self):
        src = "Set 5 mA. " + "Connect the device as described in this manual. " * 9
        write(self.p, {"source": {"0": src}, "ru": {}, "scan": False, "done": False})

        def gateway(_client, _prompt, payload, _model):
            if json.loads(payload)["0"] == "Set 5 mA.":
                return {"0": "Установите 5 А."}, {}
            return {}, {}

        with patch("manualbot.archive_packets.ask", side_effect=gateway):
            self.assertEqual(recover(None, [self.p], lambda *_: None), "")
        self.assertEqual(self.read()["translation_checks"], {"0": "technical-values"})
        self.assertEqual(self.read()["ru"], {})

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

    def test_prohibitions_and_short_instructions_must_be_translated(self):
        for source, target in (
            ("Do not turn on.", "Включите."),
            ("Never remove the cover.", "Снимите крышку."),
            ("The device must not be used.", "Используйте устройство."),
            ("You mustn’t unplug the device.", "Отключите устройство."),
            ("Do not use.", "Do not use."),
            ("Connect the cable.", "Connect the cable."),
            ("Turn off.", "Disconnect."),
        ):
            with self.subTest(source=source, target=target):
                self.assertFalse(valid(source, target))
        self.assertTrue(valid("Do not turn on.", "Не включайте."))
        self.assertTrue(valid("Never open the cover.", "Запрещено открывать крышку."))
        self.assertTrue(valid("Connect the cable.", "Подключите кабель."))
        self.assertTrue(valid("LINE IN 2", "LINE IN 2"))
        self.assertTrue(valid("Factory Reset", "Factory Reset"))

    def test_protects_explicit_switch_labels_without_requiring_power_on_heading(self):
        self.assertTrue(valid("Power on", "Включение питания"))
        self.assertTrue(valid("POWER ON", "Включение питания"))
        self.assertTrue(valid('Press "ON" and check the LED.', 'Нажмите «ON» и проверьте индикатор.'))
        self.assertFalse(valid('Press "ON" and check the LED.', 'Нажмите «OFF» и проверьте индикатор.'))
        self.assertFalse(valid("Set the selector to OFF.", "Переведите селектор в ON."))
        self.assertFalse(valid("Use the ON/OFF selector.", "Используйте переключатель OFF/ON."))

    def test_recovery_retries_units_and_commits_only_matching_value(self):
        write(self.p, {"source": {"0": "Set to 5 mA."}, "ru": {},
                       "scan": False, "done": False})
        replies = iter([({"0": "Установите 5 А."}, {}), ({"0": "Установите 5 мА."}, {})])
        observed = []

        def gateway(*_):
            observed.append(self.read().get("translation_checks"))
            return next(replies)

        with patch("manualbot.archive_packets.ask", side_effect=gateway) as ask:
            self.assertEqual(recover(None, [self.p], lambda *_: None), "")
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(observed, [None, {"0": "technical-values"}])
        self.assertEqual(self.read()["ru"], {"0": "Установите 5 мА."})
        self.assertNotIn("translation_checks", self.read())

    def test_request_limit_stops_recovery_cleanly(self):
        reason, calls = self.run_gateway([
            RequestLimitReached(),
        ])
        self.assertEqual(reason, "request-limit")
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.read()["done"])

    def test_optional_editor_cannot_change_measurement_units(self):
        src = ("Use 5 mA for the first input. "
               "When the unit is not in use, disconnect both power supplies safely before transport.")
        original = "Первый вход: 5 мА."
        write(self.p, {"source": {"0": src}, "ru": {"0": original},
                       "scan": False, "done": True})
        revision = ("Для первого входа используйте 5 А. Если устройство не используется, "
                    "безопасно отключите оба источника питания.")
        with patch("manualbot.archive_review.ask", return_value=({"0": revision}, {})) as editor:
            self.run_gateway([])
        editor.assert_called_once()
        self.assertEqual(self.read()["ru"]["0"], original)
        self.assertNotIn("translation_checks", self.read())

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
        self.assertNotIn("translation_checks", self.read())


    def test_compaction_must_preserve_source_prohibitions(self):
        write(self.p, {"source": {"0": "Do not exceed 5 mA."},
                       "ru": {"0": "Ни при каких обстоятельствах не превышайте 5 мА."}})
        with patch("manualbot.archive_packets.ask", return_value=({"0": "Превышайте 5 мА."}, {})):
            self.assertFalse(shorten(None, [self.p], [{"ocr": False, "miss": [(0, "")]}]))
        self.assertNotIn("revised", self.read())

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
                page.insert_text((50, 80), "Use a 5 mA current limit.")
                page.insert_text((50, 200), "Connect the instrument.")
                doc.save(src)
            job, = prepare_upload(src, cache, root)
            data = json.loads(job.read_text(encoding="utf8"))
            unsafe = next(k for k, v in data["source"].items() if "5 mA" in v)
            safe = next(k for k, v in data["source"].items() if "Connect" in v)
            data.update(ru={unsafe: "Используйте 5 А.", safe: "Подключите инструмент."},
                        revised={unsafe: "Подайте 5 А.", safe: "Подключите 99 приборов."},
                        reviewed={unsafe: "Старый вариант"}, done=True)
            write(job, data)

            async def local(fn, *args):
                return fn(*args)

            m = SimpleNamespace(document=SimpleNamespace(file_name="manual.pdf"),
                                answer_document=AsyncMock())
            progress = Progress("manual.pdf", "numeric")
            with (patch("manualbot.auto_bot.httpx.Client"),
                  patch("manualbot.archive_packets.ask", return_value=({"0": "Подайте 5 А."}, {})),
                  patch("manualbot.recovery.review", side_effect=httpx.ConnectError("offline"))):
                retry = await deliver_auto(m, progress, local, src, out, cache, "fake")
            self.assertTrue(retry)
            self.assertEqual(progress.outcome, "partial")
            m.answer_document.assert_awaited_once()
            self.assertIn("стр. 1", m.answer_document.await_args.kwargs["caption"])
            with pdf.open(out) as rendered:
                text = rendered[0].get_text()
                self.assertIn("5 mA", text)
                self.assertIn("Подключите инструмент.", text)
                self.assertNotIn("5 А", text)
                self.assertNotIn("99", text)
            saved = json.loads(job.read_text(encoding="utf8"))
            self.assertEqual(saved["ru"], {safe: "Подключите инструмент."})
            self.assertFalse(saved["done"])
            self.assertFalse(saved["revised"])
            self.assertNotIn(unsafe, saved["reviewed"])
            self.assertEqual(saved["translation_checks"], {unsafe: "technical-values"})

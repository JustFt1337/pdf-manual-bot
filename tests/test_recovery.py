import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from manualbot.archive import write
from manualbot.recovery import delay, recover, shorten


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

    def test_compact(self):
        write(self.p, {"ru": {"0": "Проверка 4"}})
        with patch("manualbot.archive_packets.ask", return_value=({"0": "Тест 4"}, {})):
            self.assertTrue(
                shorten(None, [self.p], [{"ocr": False, "miss": [[0, "Проверка 4"]]}])
            )
        self.assertEqual(self.read()["revised"]["0"], "Тест 4")

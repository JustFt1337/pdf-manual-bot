"""Automatic Telegram job budgets, cache continuation, and transfer lifecycle."""
import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pymupdf as pdf

from manualbot import auto_bot
from manualbot.auto_budget import RequestBudget, RequestLimitReached, optional_limit
from manualbot.progress import Progress
from manualbot.transfers import Transfers


class LimitsTests(unittest.IsolatedAsyncioTestCase):
    def test_limit_applies_before_transport_for_concurrent_workers(self):
        budget = RequestBudget(7)
        calls = []

        def post(_):
            try:
                client.post("https://fixture.invalid/")
            except RequestLimitReached:
                return False
            return True

        transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200))
        with httpx.Client(transport=transport, event_hooks={"request": [budget.before_request]}) as client:
            with ThreadPoolExecutor(5) as pool:
                self.assertEqual(sum(pool.map(post, range(40))), 7)
        self.assertEqual(len(calls), 7)
        self.assertEqual(budget.attempts, 7)
        self.assertTrue(budget.exhausted)

    def test_invalid_limits_fail_closed(self):
        for value in ("0", "-2", "200000", "five", "٢", "1.5"):
            with self.subTest(value=value), patch.dict(os.environ, {"LIMIT": value}):
                with self.assertRaisesRegex(ValueError, "LIMIT"):
                    optional_limit("LIMIT")
        with patch.dict(os.environ, {"LIMIT": " 12 "}):
            self.assertEqual(optional_limit("LIMIT"), 12)

    def test_page_limit_rejects_before_extraction(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "manual.pdf"
            with pdf.open() as document:
                document.new_page()
                document.new_page()
                document.save(source)
            with patch.object(auto_bot, "prepare_auto") as extract:
                with self.assertRaisesRegex(auto_bot.UploadRejected, "допустимо до 1"):
                    auto_bot.prepare_upload(source, root / "cache", root, max_pages=1)
            extract.assert_not_called()
            self.assertFalse((root / "cache").exists())

    def test_corrupt_checkpoint_rebuilds_only_that_page(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, cache = root / "manual.pdf", root / "cache"
            with pdf.open() as document:
                for text in ("Connect the instrument.", "Adjust the monitor.", "Check the audio output."):
                    document.new_page().insert_text((50, 80), text)
                document.save(source)
            first, second, third = auto_bot.prepare_upload(source, cache, root)
            good = json.loads(first.read_text(encoding="utf8"))
            good.update(ru={"0": "Подключите инструмент."}, done=True)
            first.write_text(json.dumps(good), encoding="utf8")
            untouched = first.read_bytes()
            second.write_bytes(b"\xff")
            third.write_text("[]", encoding="utf8")
            self.assertEqual(auto_bot.prepare_upload(source, cache, root), [first, second, third])
            self.assertEqual(first.read_bytes(), untouched)
            self.assertEqual(json.loads(second.read_text())["source"], {"0": "Adjust the monitor."})
            self.assertEqual(json.loads(third.read_text())["source"], {"0": "Check the audio output."})

    async def test_budget_partial_delivery_and_continue_with_cached_fragment(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, cache, out = root / "input.pdf", root / "cache", root / "out.pdf"
            with pdf.open() as document:
                document.new_page().insert_text((50, 80), "Connect the instrument.")
                document.new_page().insert_text((50, 80), "Adjust the volume.")
                document.save(source)
            bodies = []

            def gateway(request):
                messages = json.loads(request.content)["messages"]
                body = json.loads(messages[-1]["content"])
                bodies.append(body)
                options = {"Connect the instrument.": "Подключите инструмент.",
                           "Adjust the volume.": "Настройте громкость."}
                # First request receives just one fragment. The second must be
                # blocked before the transport; the next job gets a new budget.
                key, value = next(iter(body.items()))
                return httpx.Response(200, json={
                    "choices": [{"finish_reason": "stop",
                                 "message": {"content": json.dumps({key: options[value]})}}],
                })

            async def local(function, *args):
                return function(*args)

            client_class = httpx.Client
            with patch.object(auto_bot.httpx, "Client", side_effect=lambda **opts: client_class(
                    transport=httpx.MockTransport(gateway), **opts)):
                m = SimpleNamespace(document=SimpleNamespace(file_name="manual.pdf"),
                                    answer_document=AsyncMock())
                progress = Progress("manual", "partial", simple=True)
                self.assertTrue(await auto_bot.deliver_auto(
                    m, progress, local, source, out, cache, "fake", max_requests=1))
                self.assertEqual(progress.outcome, "partial")
                self.assertIn(auto_bot.LIMIT_NOTE, m.answer_document.await_args.kwargs["caption"])
                self.assertEqual(len(bodies), 1)
                with pdf.open(out) as rendered:
                    self.assertIn("Подключите инструмент.", rendered[0].get_text())
                    self.assertIn("Adjust the volume.", rendered[1].get_text())

                progress = Progress("manual", "resumed", simple=True)
                self.assertFalse(await auto_bot.deliver_auto(
                    m, progress, local, source, out, cache, "fake", max_requests=1))
                self.assertEqual(progress.outcome, "success")
                self.assertEqual(bodies[-1], {"0": "Adjust the volume."})
                self.assertEqual(len(bodies), 2)
                with pdf.open(out) as rendered:
                    self.assertIn("Подключите инструмент.", rendered[0].get_text())
                    self.assertIn("Настройте громкость.", rendered[1].get_text())

    async def test_mtproto_cancelled_start_disconnects_partial_session(self):
        began = asyncio.Event()
        client = SimpleNamespace(is_initialized=False, is_connected=True,
                                 disconnect=AsyncMock())

        async def start():
            began.set()
            await asyncio.Future()

        client.start = start
        with (patch.dict(os.environ, {"TELEGRAM_API_ID": "42", "TELEGRAM_API_HASH": "fake"}, clear=True),
              patch("pyrogram.Client", return_value=client) as factory):
            transfer = Transfers("fake")
            task = asyncio.create_task(transfer.open())
            await asyncio.wait_for(began.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNone(transfer.client)
            client.disconnect.assert_awaited_once()
            self.assertTrue(factory.call_args.kwargs["no_updates"])

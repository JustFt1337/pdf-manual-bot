import asyncio
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pymupdf as pdf
from PIL import Image, ImageDraw

from manualbot import bot
from manualbot.auto_bot import prepare_upload
from manualbot.auto_layout import contrast_risk, translations


class AutoBotTests(unittest.IsolatedAsyncioTestCase):
    def test_production_token(self):
        with patch.dict(os.environ, {"BOT_TOKEN": " host "}, clear=True):
            self.assertEqual(bot.production_bot_token(), "host")
            os.environ["TELEGRAM_BOT_TOKEN"] = "  "
            self.assertEqual(bot.production_bot_token(), "host")
            os.environ["TELEGRAM_BOT_TOKEN"] = "explicit"
            self.assertEqual(bot.production_bot_token(), "explicit")
            del os.environ["BOT_TOKEN"]
            self.assertEqual(bot.production_bot_token(), "explicit")

    def test_artwork_vs_background(self):
        image = Image.new("L", (90, 90), 180)
        line = pdf.Rect(15, 15, 75, 27)
        images = [pdf.Rect(10, 10, 80, 40)]
        self.assertFalse(contrast_risk(image, line, images))
        ImageDraw.Draw(image).line((50, 10, 50, 45), fill=15, width=2)
        self.assertTrue(contrast_risk(image, line, images))

    def test_short_label(self):
        labels = {"0": "A. Input Gain", "1": "MIDI"}
        self.assertEqual(
            translations({"source": labels, "ru": labels}), {0: "A. Усиление входа"}
        )

    def test_invalid_upload(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "bad.pdf"
            src.write_bytes(b"not pdf")
            with self.assertRaises(ValueError):
                prepare_upload(src, Path(tmp), Path(tmp))

    async def test_dispatcher_auto_upload_and_cache(self):
        with pdf.open() as doc:
            doc.new_page().insert_text((50, 80), "Connect the instrument.")
            raw = doc.tobytes()
        outputs = []
        finished = asyncio.Event()
        downloads = 0

        async def send(file, **kwargs):
            with pdf.open(file.path) as result:
                outputs.append((file.filename, result[0].get_text().strip()))

        async def download(_, destination, **kwargs):
            nonlocal downloads
            downloads += 1
            self.assertFalse(destination.exists())
            destination.write_bytes(raw[:-1] if downloads == 1 else raw)

        telegram = SimpleNamespace(
            get_file=AsyncMock(return_value=SimpleNamespace(file_path="test")),
            download_file=download,
            session=SimpleNamespace(close=AsyncMock()),
        )
        m = SimpleNamespace(
            document=SimpleNamespace(
                file_id="1",
                file_name="test.pdf",
                file_size=len(raw),
                mime_type="application/pdf",
            ),
            from_user=SimpleNamespace(id=101),
            answer=AsyncMock(),
            answer_document=send,
        )

        async def publish(progress, status):
            while not progress.final:
                progress.changed.clear()
                await progress.changed.wait()
            finished.set()

        async def poll(dp, *args, **kwargs):
            start = next(h.callback for h in dp.message.handlers if h.callback.__name__ == "start")
            await start(m)
            self.assertIn("AI FunPay", m.answer.await_args.args[0])
            self.assertIn("списывать средства", m.answer.await_args.args[0])
            receive = next(
                h.callback
                for h in dp.message.handlers
                if h.callback.__name__ == "receive"
            )
            for _ in range(2):
                finished.clear()
                await receive(m)
                await asyncio.wait_for(finished.wait(), 10)

        with (
            TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "MANUALBOT_AUTO": "1",
                    "FUNPAY_API_KEY": "fake",
                    "TELEGRAM_BOT_TOKEN": "",
                    "BOT_TOKEN": "fake",
                    "TELEGRAM_ALLOWED_IDS": "101",
                    "MANUALBOT_DATA_DIR": tmp,
                    "TELEGRAM_PROXY_URL": "",
                    "TELEGRAM_LOCAL_API_URL": "",
                },
                clear=True,
            ),
            patch.object(bot, "load_dotenv"),
            patch.object(bot, "_create_bot", return_value=telegram),
            patch.object(bot.Progress, "publish", publish),
            patch.object(bot.Dispatcher, "start_polling", poll),
            patch.object(
                bot,
                "ProcessPoolExecutor",
                side_effect=lambda **_: ThreadPoolExecutor(max_workers=1),
            ),
            patch(
                "manualbot.archive_packets.ask",
                return_value=({"0": "Подключите инструмент."}, {}),
            ) as gateway,
        ):
            await bot.run()
            self.assertEqual(outputs, [("test_RU.pdf", "Подключите инструмент.")] * 2)
            self.assertEqual(downloads, 3)
            gateway.assert_called_once()
            self.assertTrue(
                all("reply_markup" in a.kwargs for a in m.answer.await_args_list)
            )

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock

import pymupdf as pdf

from manualbot.archive import write
from manualbot.auto_bot import assemble_upload, prepare_upload
from manualbot.progress import Progress
from manualbot.transfers import Transfers
from manualbot.typography import table_items, table_plans


class ReleaseTests(unittest.IsolatedAsyncioTestCase):
    def test_cells(self):
        with pdf.open() as doc:
            p = doc.new_page(width=400, height=500)
            for y in (20, 60, 100):
                p.draw_line((20, y), (380, y))
            items = [
                {
                    "text": t,
                    "box": [x - 30, y, x + 30, y + 10],
                    "size": 10,
                    "bold": False,
                    "horizontal": True,
                }
                for x, y, t in [
                    (110, 25, "Input"),
                    (290, 25, "Hold the"),
                    (290, 38, "button"),
                    (110, 66, "Gain"),
                    (290, 66, "Adjust level"),
                ]
            ]
            cells = table_items(p, items)
            self.assertEqual(len(cells), 4)
            self.assertEqual(cells[1]["text"], "Hold the button")
            plans = table_plans(cells, {1: "Удерживайте кнопку"})
            self.assertEqual({s for s, _ in plans.values()}, {10})
            for i, (_, lines) in plans.items():
                self.assertTrue(
                    all(pdf.Rect(cells[i]["cell"]).contains(line) for line, _ in lines)
                )

    def test_incomplete(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "input.pdf"
            with pdf.open() as doc:
                for t in ("Connect the instrument.", "Adjust the volume."):
                    doc.new_page().insert_text((60, 75), t)
                doc.save(src)
            jobs = prepare_upload(src, root, root)
            first = json.loads(jobs[0].read_text())
            first.update(ru={"0": "Подключите инструмент."}, done=True)
            write(jobs[0], first)
            out = root / "out.pdf"
            self.assertIn("стр. 2", assemble_upload(src, root, out, 50000000))
            with pdf.open(out) as result:
                self.assertIn("Подключите", result[0].get_text())
                self.assertIn("Adjust", result[1].get_text())
            self.assertFalse(json.loads(jobs[1].read_text())["done"])

    async def test_big_transfer(self):
        progress = Progress("manual.pdf", "private", simple=True)
        client = Transfers("fake")
        client.client = AsyncMock()

        async def download(media, file_name, progress):
            self.assertEqual((media.file_id, media.file_size), ("test", 25000000))
            with open(file_name, "wb") as stream:  # noqa: ASYNC230 - sparse local test fixture
                stream.truncate(25000000)
            await progress(25000000, 25000000)
            return file_name

        client.client.download_media.side_effect = download
        with TemporaryDirectory() as tmp:
            await client.download("test", Path(tmp) / "big.pdf", 25000000, progress)
            self.assertEqual(progress.percent, 9)
            self.assertNotIn("private", progress.render())
            self.assertIn("reply_markup", progress.markup())

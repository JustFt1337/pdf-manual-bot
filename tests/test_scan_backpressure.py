import json
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf as pdf

from manualbot.archive import directory
from manualbot.auto_scan import segments


class ScanBackpressureTests(unittest.TestCase):
    def test_consumes_results_before_buffering_the_rest_of_a_scan(self):
        # Resolve synchronously; result() records when the producer actually
        # consumes it. This exercises the real wait() with no timing assumptions.
        outstanding = 0
        high_water = 0
        processed = []

        class TrackedFuture(Future):
            def result(self, *args, **kwargs):
                nonlocal outstanding
                outstanding -= 1
                return super().result(*args, **kwargs)

        def submit(fn, client, job):
            nonlocal outstanding, high_water
            self.assertTrue(job[1].startswith(b"\x89PNG"))
            processed.append(job[0].name)
            outstanding += 1
            high_water = max(high_water, outstanding)
            future = TrackedFuture()
            future.set_result(None)
            return future

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "scan.pdf"
            with pdf.open() as doc:
                for _ in range(7):
                    doc.new_page(width=64, height=64)
                doc.save(src)
            cache = root / "cache"
            folder = directory(src, cache)
            folder.mkdir(parents=True)
            for n in range(1, 8):
                (folder / f"{n:04}.json").write_text(
                    json.dumps({"ocr": True, "source": {"0": "Title"}}), encoding="utf8"
                )
            (folder / "0004.regions").write_text("{}", encoding="utf8")
            with (patch("manualbot.auto_scan.ThreadPoolExecutor") as pool,
                  patch("manualbot.auto_scan.detect", return_value=[[0, 0, 30, 30, 1]])):
                pool.return_value.__enter__.return_value.submit.side_effect = submit
                segments(None, [src], cache, workers=2)

        self.assertEqual(processed, [f"{i:04}.regions" for i in (1, 2, 3, 5, 6, 7)])
        self.assertLessEqual(high_water, 2)
        self.assertEqual(outstanding, 0)

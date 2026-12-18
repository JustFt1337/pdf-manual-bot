"""Read-time validation works on legacy caches as well as fresh model replies."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pymupdf as pdf

from manualbot.auto_scan import read_scan_regions, segment_translate


class VisionIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "0001.regions"
        self.doc = pdf.open()
        self.addCleanup(self.doc.close)
        self.page = self.doc.new_page(width=250, height=180)
        self.boxes = [[10, 10, 120, 25, 1], [10, 45, 80, 60, 1]]
        # An OCR group can span two visual regions. Trust the individually
        # positioned words, never the source of the neighbouring region.
        self.words = [
            [12, 12, 32, 23, "Use", 0, 0, 0],
            [36, 12, 42, 23, "5", 0, 0, 1],
            [48, 12, 70, 23, "mA", 0, 0, 2],
            [12, 47, 49, 58, "Volume", 0, 1, 0],
        ]
        self.path.with_suffix(".words").write_text(json.dumps(self.words))
        self.data = {"source": {"0": "Use 5 mA Volume"}, "items": [
            {"text": "Use 5 mA Volume", "box": [12, 12, 70, 58]}]}

    def read(self, record):
        self.path.write_text(json.dumps(record))
        return read_scan_regions(self.path, self.page, self.data)

    def test_bad_rating_does_not_hide_good_region(self):
        result = self.read({"boxes": self.boxes, "values": {"0": "Ток 5 А", "1": "Громкость"}})
        self.assertTrue(result["rejected"])
        self.assertEqual(list(result["values"].values()), ["Громкость"])
        self.assertEqual(result["boxes"][0][:4], self.boxes[1][:4])
        good = self.read({"boxes": self.boxes, "values": {"0": "Ток 5 мА", "1": "Громкость"}})
        self.assertFalse(good["rejected"])
        self.assertEqual(len(good["values"]), 2)

    def test_empty_geometry_bisected_word_and_overlapping_regions_abstain(self):
        examples = (
            [[155, 90, 190, 100, 1]],                   # no source words
            [[12, 10, 22, 25, 1]],                     # cuts "Use" in half
            [[10, 45, 80, 60, 1], [11, 45, 81, 60, 1]], # both cover "Volume"
        )
        for boxes in examples:
            with self.subTest(boxes=boxes):
                result = self.read({"boxes": boxes, "values": {str(i): "Громкость" for i in range(len(boxes))}})
                self.assertTrue(result["rejected"])
                self.assertFalse(result["values"])

    def test_old_item_only_cache_works_when_it_has_one_complete_anchor(self):
        self.path.with_suffix(".words").unlink()
        self.data["items"] = [{"text": "Use 5 mA", "box": [12, 12, 70, 23]}]
        result = self.read({"boxes": self.boxes, "values": {"0": "Ток 5 мА"}})
        self.assertFalse(result["rejected"])
        self.assertEqual(result["values"], {"0": "Ток 5 мА"})

    def test_malformed_cache_can_never_be_used_as_an_index_or_size(self):
        for record in ([], {}, {"boxes": [self.boxes[0]], "values": {"-1": "Ток 5 мА"}},
                       {"boxes": [[10, 10, 110, 30, 0]], "values": {"0": "Ток 5 мА"}},
                       {"boxes": [[10, 10, float("nan"), 30, 1]], "values": {"0": "Ток 5 мА"}},
                       {"boxes": self.boxes, "values": {"0": "Ток 5 мА\u202e"}}):
            with self.subTest(record=record):
                result = self.read(record)
                self.assertTrue(result["rejected"])
                self.assertFalse(result["values"])
        self.path.write_bytes(b"{")
        self.assertTrue(read_scan_regions(self.path, self.page, self.data)["rejected"])

    def test_invalid_paid_response_is_checkpointed_for_ocr_fallback(self):
        job = (self.path, b"synthetic raster", self.boxes, 250, 180)
        with patch("manualbot.auto_scan.ask", side_effect=ValueError("incomplete")) as ask:
            segment_translate(None, job)
            ask.assert_called_once()
        result = read_scan_regions(self.path, self.page, self.data)
        self.assertTrue(result["rejected"])
        self.assertFalse(result["values"])

    def test_gateway_errors_still_follow_top_level_transport_policy(self):
        response = httpx.Response(402, request=httpx.Request("POST", "https://example.invalid"))
        with patch("manualbot.auto_scan.ask", side_effect=httpx.HTTPStatusError(
                "payment required", response=response, request=response.request)):
            with self.assertRaises(httpx.HTTPStatusError):
                segment_translate(None, (self.path, b"synthetic raster", self.boxes, 250, 180))
        self.assertFalse(self.path.exists())

    def test_only_local_anchors_for_safe_text_and_prohibitions(self):
        self.words[0][4] = "Never"
        self.path.with_suffix(".words").write_text(json.dumps(self.words))
        bad = self.read({"boxes": self.boxes, "values": {"0": "Используйте 5 мА", "1": "Громкость"}})
        self.assertTrue(bad["rejected"])
        self.assertEqual(bad["anchors"], {"0": [self.words[-1][:4]]})
        good = self.read({"boxes": self.boxes, "values": {"0": "Никогда не используйте 5 мА"}})
        self.assertFalse(good["rejected"])
        self.assertEqual(good["anchors"]["0"], [word[:4] for word in self.words[:3]])

    def test_cached_corrupt_rating_is_not_published_in_composed_pdf(self):
        from manualbot.archive import directory
        from manualbot.auto_layout import compose_one

        root = Path(self.temp.name)
        src, cache, out = root / "manual.pdf", root / "cache", root / "out.pdf"
        with pdf.open() as native, pdf.open() as raster:
            original = native.new_page(width=250, height=180)
            original.insert_text((20, 35), "Use 5 mA", fontsize=14)
            original.insert_text((20, 85), "Volume", fontsize=14)
            words = original.get_text("words")
            page = raster.new_page(width=250, height=180)
            page.insert_image(page.rect, pixmap=original.get_pixmap(matrix=pdf.Matrix(3, 3)))
            raster.save(src)
        folder = directory(src, cache)
        folder.mkdir(parents=True)
        items = []
        for line in (words[:3], words[3:]):
            box = pdf.Rect(line[0][:4])
            for w in line[1:]:
                box |= pdf.Rect(w[:4])
            items.append({"box": list(box), "words": [w[:4] for w in line],
                          "text": " ".join(w[4] for w in line), "size": 14, "bold": False})
        data = {"source": {"0": "Use 5 mA", "1": "Volume"},
                "ru": {"0": "Используйте 5 мА", "1": "Громкость"}, "items": items,
                "done": True, "ocr": True}
        (folder / "0001.json").write_text(json.dumps(data))
        (folder / "0001.words").write_text(json.dumps(words))
        (folder / "0001.regions").write_text(json.dumps({
            "boxes": [[*it["box"], 1] for it in items], "values": {"0": "Ток 5 А", "1": "Громкость"}
        }))
        row, = compose_one((src, cache, out), partial=True)
        self.assertIn("scan-region-review", row["issues"])
        with pdf.open(out) as final:
            self.assertNotIn("Ток 5 А", final[0].get_text())
            self.assertIn("Громкость", final[0].get_text())

    def test_numeric_only_cell_cannot_become_an_instruction(self):
        for label, invented in (("5", "Нажмите 5"), ("5 mA", "Установите 5 мА")):
            with self.subTest(label=label):
                self.path.with_suffix(".words").write_text(json.dumps([[12, 12, 58, 23, label]]))
                result = self.read({"boxes": self.boxes[:1], "values": {"0": invented}})
                self.assertTrue(result["rejected"])
                self.assertFalse(result["values"])

    def test_old_ocr_group_never_masks_gaps_between_known_words(self):
        self.path.with_suffix(".words").unlink()
        parts = [w[:4] for w in self.words[:3]]
        self.data["items"] = [{"text": "Use 5 mA", "box": [12, 12, 70, 23], "words": parts}]
        result = self.read({"boxes": self.boxes[:1], "values": {"0": "Используйте 5 мА"}})
        self.assertFalse(result["rejected"])
        self.assertEqual(result["anchors"], {"0": parts})

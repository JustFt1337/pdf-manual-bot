import unittest

import pymupdf as pdf

from manualbot.auto import groups, read_native
from manualbot.auto_layout import cell_bounds, plan_page, scan_layout, shared_lines, validate
from manualbot.auto_scan import detect, runs


class AutomaticLayoutTests(unittest.TestCase):
    def test_runs_touch_page_edges(self):
        self.assertEqual(runs([True, True, False, True]), [(0, 2), (3, 4)])

    def test_one_cell_cannot_claim_two_columns(self):
        with pdf.open() as doc:
            p = doc.new_page(width=200, height=220)
            for y in [20, 32, 44]:
                p.draw_line((10, y), (150, y))
            boxes = [
                pdf.Rect(15, 20, 50, 32),
                pdf.Rect(85, 20, 110, 32),
                pdf.Rect(15, 32, 45, 44),
            ]
            self.assertEqual(list(cell_bounds(p, boxes)), [2])
            self.assertFalse(cell_bounds(p, [pdf.Rect(15, 26, 50, 38)]))

    def test_remove_overprint(self):
        items = [{"text": "Repeat", "color": c} for c in [0xFFFFFF, 0]]
        boxes = [pdf.Rect(10, 20, 55, 33) for _ in items]
        changes = {0: "Повтор", 1: "Повтор"}
        shared_lines(items, changes, boxes)
        self.assertEqual(changes, {0: "Повтор"})
        self.assertEqual(items[0]["color"], 0)

    def test_unknown_page_preserves_figure(self):
        with pdf.open() as doc:
            p = doc.new_page(width=300, height=200)
            p.insert_text((25, 45), "Audio output")
            p.draw_rect((105, 18, 240, 90), fill=(0, 0, 0))
            items = groups(read_native(p))
            data = {
                "items": items,
                "ocr": False,
                "source": {"0": "Audio output"},
                "ru": {"0": "Аудиовыход инструмента"},
            }
            with pdf.open(stream=doc.tobytes(), filetype="pdf") as scratch:
                rec, miss = plan_page(p, scratch[0], data)
            self.assertFalse(miss)
            self.assertTrue(rec)
            self.assertNotIn("Audio output", p.get_text())
            self.assertTrue(all(r[2] <= 105 for r in rec[0][2]))
            self.assertFalse(validate(p, p, rec))

    def test_detect_excludes_large_art(self):
        with pdf.open() as doc:
            p = doc.new_page()
            p.insert_text((23, 50), "Volume control")
            p.draw_rect((20, 90, 220, 210), fill=(0, 0, 0))
            areas = detect(p)
            self.assertEqual(len(areas), 1)
            self.assertLess(areas[0][3], 90)

    def test_partial_scan_region_response_reports_uncovered_ocr_text(self):
        with pdf.open() as doc:
            page = doc.new_page(width=250, height=200)
            first, second = [15, 20, 75, 35], [15, 75, 110, 90]
            data = {
                "source": {"0": "Volume", "1": "Disconnect power"},
                "ru": {"0": "Громкость", "1": "Отключите питание"},
                "items": [{"box": b, "words": [b]} for b in (first, second)],
            }
            records, miss, uncovered = scan_layout(
                page, data, {"boxes": [[*first, 1], [*second, 1]], "values": {"0": "Громкость"}}
            )
            self.assertEqual(len(records), 1)
            self.assertFalse(miss)
            self.assertEqual(uncovered, [1])

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf as pdf

from manualbot.auto import groups, read_native
from manualbot.auto_bot import assemble_upload, prepare_upload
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
            page.draw_line((5, 83), (125, 83))  # Graphic crosses the candidate.
            before = bytes(page.get_pixmap(clip=pdf.Rect(0, 65, 135, 95)).samples)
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
            self.assertEqual(before, bytes(page.get_pixmap(clip=pdf.Rect(0, 65, 135, 95)).samples))

    def test_partial_scan_restores_an_isolated_cached_translation(self):
        with pdf.open() as native, pdf.open() as raster:
            p = native.new_page(width=250, height=200)
            p.insert_text((20, 30), "Volume", fontsize=12)
            p.insert_text((20, 85), "Disconnect power", fontsize=12)
            words = [w[:4] for w in p.get_text("words")]
            first = pdf.Rect(words[0])
            second = pdf.Rect(words[1]) | pdf.Rect(words[2])
            page = raster.new_page(width=250, height=200)
            page.insert_image(page.rect, pixmap=p.get_pixmap(matrix=pdf.Matrix(2, 2)))
            data = {
                "source": {"0": "Volume", "1": "Disconnect power"},
                "ru": {"0": "Громкость", "1": "Отключите питание"},
                "items": [
                    {"box": list(first), "words": words[:1]},
                    {"box": list(second), "words": words[1:]},
                ],
            }
            records, miss, uncovered = scan_layout(
                page, data, {"boxes": [[*first, 1], [*second, 1]], "values": {"0": "Громкость"}}
            )
            self.assertEqual([r[0] for r in records], [0, 3])
            self.assertFalse(miss or uncovered)
            self.assertIn("Отключите питание", page.get_text())

    def test_partial_scan_does_not_restore_partly_covered_ocr_line(self):
        with pdf.open() as doc:
            page = doc.new_page(width=250, height=200)
            left, right = [15, 20, 70, 35], [75, 20, 130, 35]
            data = {
                "source": {"0": "Volume control"}, "ru": {"0": "Регулятор громкости"},
                "items": [{"box": [15, 20, 130, 35], "words": [left, right]}],
            }
            records, miss, uncovered = scan_layout(
                page, data, {"boxes": [[*left, 1]], "values": {"0": "Громкость"}}
            )
            self.assertEqual(len(records), 1)
            self.assertFalse(miss)
            self.assertEqual(uncovered, [0])
            self.assertNotIn("Регулятор", page.get_text())

    def test_anchored_scan_overlay_preserves_graphic_inside_vision_band(self):
        with pdf.open() as doc:
            page = doc.new_page(width=250, height=200)
            word = [14, 23, 71, 37]
            page.insert_text((16, 33), "Volume", fontsize=12)
            art = pdf.Rect(145, 22, 174, 38)
            page.draw_rect(art, fill=(0, 0, 0))
            before = bytes(page.get_pixmap(clip=art).samples)
            data = {
                "source": {"0": "Volume"}, "ru": {"0": "Громкость"},
                "items": [{"box": word, "words": [word]}],
            }
            records, miss, uncovered = scan_layout(page, data, {
                "boxes": [[10, 20, 190, 41, 1]], "anchors": {"0": [word]},
                "values": {"0": "Громкость"},
            })
            self.assertEqual(len(records), 1)
            self.assertFalse(miss or uncovered)
            self.assertEqual(before, bytes(page.get_pixmap(clip=art).samples))
            self.assertIn("Громкость", page.get_text())

    def test_scanned_upload_delivers_omitted_line_using_real_ocr(self):
        with TemporaryDirectory() as work, pdf.open() as native, pdf.open() as raster:
            root = Path(work)
            source, output = root / "scan.pdf", root / "edition.pdf"
            p = native.new_page(width=250, height=200)
            p.insert_text((20, 35), "Volume", fontsize=14)
            p.insert_text((20, 85), "Disconnect power", fontsize=14)
            page = raster.new_page(width=250, height=200)
            page.insert_image(page.rect, pixmap=p.get_pixmap(matrix=pdf.Matrix(3, 3)))
            raster.save(source)

            ocr = Path(__file__).resolve().parents[1] / "assets" / "ocr"
            job, = prepare_upload(source, root / "cache", ocr)
            data = json.loads(job.read_text(encoding="utf8"))
            translations = {"Volume": "Громкость", "Disconnect power": "Отключите питание"}
            data["ru"] = {key: translations[text] for key, text in data["source"].items()}
            data["done"] = True
            job.write_text(json.dumps(data), encoding="utf8")
            first = next(data["items"][int(k)]["box"] for k, v in data["source"].items() if v == "Volume")
            job.with_suffix(".regions").write_text(json.dumps({
                "boxes": [[*first, 1]], "values": {"0": "Громкость"},
            }), encoding="utf8")

            detail = assemble_upload(source, root / "cache", output, 1_000_000)
            self.assertEqual(detail, "Страниц — 1.")
            with pdf.open(output) as final:
                self.assertIn("Отключите питание", final[0].get_text())

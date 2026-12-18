import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf as pdf

from manualbot.archive import write
from manualbot.archive_layout import draw
from manualbot.auto import needs_scan_ocr, prepare_auto
from manualbot.auto_bot import UploadRejected, prepare_upload
from manualbot.auto_layout import compose_one, scan_layout, split_labels, validate


class PageDiagnosticsTests(unittest.TestCase):
    def test_short_native_heading_does_not_require_ocr_but_raster_still_does(self):
        with TemporaryDirectory() as work, pdf.open() as doc, pdf.open() as scan:
            root = Path(work)
            page = doc.new_page(width=200, height=150)
            page.insert_text((25, 50), "Volume", fontsize=12)
            self.assertFalse(needs_scan_ocr(page))
            source = root / "heading.pdf"
            doc.save(source)
            job, = prepare_upload(source, root / "cache", root)
            data = json.loads(job.read_text(encoding="utf8"))
            self.assertFalse(data["ocr"])
            self.assertEqual(data["source"], {"0": "Volume"})
            write(job, {**data, "ocr": True})  # Old cache misclassified it.
            prepare_upload(source, root / "cache", root)
            self.assertFalse(json.loads(job.read_text(encoding="utf8"))["ocr"])

            image = scan.new_page(width=200, height=150)
            image.insert_image(image.rect, pixmap=page.get_pixmap())
            image.insert_text((26, 78), "Page 1", fontsize=8)
            self.assertTrue(needs_scan_ocr(image))

    def test_published_report_distinguishes_effective_reasons(self):
        with TemporaryDirectory() as work, pdf.open() as doc:
            root = Path(work)
            source, out = root / "source.pdf", root / "translated.pdf"
            inputs = (
                ("Connect the instrument.", "Подключите инструмент.", 0),
                ("Use 5 mA only.", "Используйте только 5 А.", 0),
                ("Never remove the cover.", None, 0),
                ("Level adjustment.", "Настройка уровня.", 90),
                ("Input connection.", None, 0),
            )
            for text, _, angle in inputs:
                page = doc.new_page(width=200, height=240)
                page.insert_text((32, 155), text, fontsize=5 if angle else 14, rotate=angle)
            doc.save(source)

            jobs = prepare_auto(source, root / "cache", root)
            for i, (job, (_, translation, _)) in enumerate(zip(jobs, inputs, strict=True)):
                data = json.loads(job.read_text(encoding="utf8"))
                if translation:
                    data["ru"]["0"] = translation
                if i == 2:
                    data["translation_checks"] = {"0": "critical-wording"}
                elif i == 0:
                    data["translation_checks"] = {"0": "technical-values"}  # Stale.
                elif i == 4:
                    data["translation_checks"] = {"0": "untrusted-private-text"}
                write(job, data)

            rows = compose_one((source, root / "cache", out), partial=True)
            self.assertEqual([r["diagnostics"] for r in rows], [
                {}, {"technical-values": 1}, {"critical-wording": 1},
                {"layout-fit": 1}, {"translation-missing": 1},
            ])
            self.assertEqual([r["incomplete"] for r in rows], [False, True, True, True, True])
            report = json.loads((jobs[0].parent / "result.layout").read_text(encoding="utf8"))
            self.assertEqual(report[1]["diagnostics"], {"technical-values": 1})
            with pdf.open(out) as rendered:
                self.assertIn("Подключите инструмент", rendered[0].get_text())
                self.assertIn("Use 5 mA only", rendered[1].get_text())
                self.assertNotIn("5 А", rendered[1].get_text())

    def test_ocr_no_text_is_an_advisory_for_visible_raster_not_blank_pages(self):
        with TemporaryDirectory() as work, pdf.open() as doc, pdf.open() as original:
            root = Path(work)
            source, out = root / "scans.pdf", root / "translated.pdf"
            drawing = original.new_page(width=200, height=150)
            drawing.draw_rect((60, 35, 140, 110), color=None, fill=(0, 0, 0))
            image = doc.new_page(width=200, height=150)
            image.insert_image(image.rect, pixmap=drawing.get_pixmap())
            doc.new_page(width=200, height=150)
            doc.save(source)

            from manualbot.archive import directory

            cache = root / "cache"
            folder = directory(source, cache)
            folder.mkdir(parents=True)
            for i in (1, 2):
                write(folder / f"{i:04}.json", {"source": {}, "ru": {}, "items": [], "ocr": True, "done": True})
            rows = compose_one((source, cache, out), partial=True)
            self.assertEqual(rows[0]["diagnostics"], {"ocr-no-text": 1})
            self.assertFalse(rows[0]["incomplete"])
            self.assertEqual(rows[1]["diagnostics"], {})

    def test_scanned_upload_with_no_recognizable_text_names_affected_page(self):
        with TemporaryDirectory() as work, pdf.open() as doc, pdf.open() as original:
            root = Path(work)
            source = root / "image.pdf"
            drawing = original.new_page(width=200, height=150)
            drawing.draw_rect((60, 35, 140, 110), color=None, fill=(0, 0, 0))
            image = doc.new_page(width=200, height=150)
            image.insert_image(image.rect, pixmap=drawing.get_pixmap())
            doc.save(source)

            ocr = Path(__file__).resolve().parents[1] / "assets" / "ocr"
            with self.assertRaisesRegex(UploadRejected, r"OCR не нашёл текст: стр\. 1"):
                prepare_upload(source, root / "cache", ocr)

    def test_yo_is_counted_as_russian(self):
        with pdf.open() as doc:
            page = doc.new_page()
            draw(page, 25, 50, "Ёё", 12)
            self.assertNotIn("no-cyrillic", validate(page, page, []))

    def test_vision_coverage_does_not_count_bystander_words_in_band(self):
        with pdf.open() as doc:
            page = doc.new_page(width=250, height=200)
            first, bystander = [14, 23, 71, 37], [145, 22, 185, 37]
            data = {
                "source": {"0": "Volume", "1": "Keep dry"},
                "ru": {"0": "Volume", "1": "Храните в сухом месте"},
                "items": [{"box": rect, "words": [rect]} for rect in (first, bystander)],
            }
            covered, checks = set(), Counter()
            records, miss, uncovered = scan_layout(page, data, {
                "boxes": [[10, 20, 190, 41, 1]], "anchors": {"0": [first]},
                "values": {"0": "Громкость"},
            }, checks=checks, covered_keys=covered)
            self.assertEqual(len(records), 1)
            self.assertFalse(miss)
            self.assertEqual(covered, {0})
            self.assertEqual(uncovered, [1])
            self.assertEqual(checks, {"layout-fit": 1})

    def test_split_label_never_guesses_away_only_clause(self):
        items = [{"text": "Use only 5 V Input", "color": 0, "size": 12},
                 {"text": "Input", "color": 0, "size": 12}]
        boxes = [pdf.Rect(15, 20, 94, 37), pdf.Rect(65, 20, 94, 37)]
        changes = {0: "Используйте только 5 В на входе", 1: "Вход"}
        split_labels(items, boxes, changes)
        self.assertEqual(changes[0], "Используйте только 5 В на входе")
        self.assertEqual(boxes[0].x1, 94)
        changes[0] = "Используйте только 5 В Вход"
        split_labels(items, boxes, changes)
        self.assertEqual(changes[0], "Используйте только 5 В")
        self.assertEqual(boxes[0].x1, 61)

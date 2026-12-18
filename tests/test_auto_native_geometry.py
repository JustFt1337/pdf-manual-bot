import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf as pdf

from manualbot.auto import groups, prepare_auto, read_native
from manualbot.auto_layout import compose_one, destinations, plan_page, validate


class NativeGeometryTests(unittest.TestCase):
    def place_label(self, angle, *, artwork=False):
        with pdf.open() as doc:
            page = doc.new_page(width=220, height=240)
            baseline = {90: (90, 150), 270: (90, 75)}[angle]
            page.insert_text(baseline, "Volume level", fontsize=14, rotate=angle)
            items = groups(read_native(page))
            if artwork:
                box = pdf.Rect(items[0]["box"])
                y = (box.y0 + box.y1) / 2
                page.draw_line((box.x0 - 4, y), (box.x1 + 4, y))
            before = bytes(page.get_pixmap().samples)
            data = {
                "items": items, "ocr": False,
                "source": {"0": "Volume level"}, "ru": {"0": "Громкость"},
            }
            with pdf.open(stream=doc.tobytes(), filetype="pdf") as original, pdf.open(
                stream=doc.tobytes(), filetype="pdf"
            ) as scratch:
                records, miss = plan_page(page, scratch[0], data)
                if artwork:
                    self.assertFalse(records)
                    self.assertEqual(miss, [(0, "Громкость")])
                    self.assertEqual(before, bytes(page.get_pixmap().samples))
                else:
                    self.assertFalse(miss)
                    self.assertEqual(len(records), 1)
                    self.assertEqual(page.get_text().strip(), "Громкость")
                    self.assertEqual(groups(read_native(page))[0]["direction"], items[0]["direction"])
                    self.assertFalse(validate(page, original[0], records))

    def test_isolated_labels_rotate_in_both_directions(self):
        for angle in (90, 270):
            with self.subTest(angle=angle):
                self.place_label(angle)

    def test_vertical_label_over_a_rule_is_not_overlaid(self):
        self.place_label(90, artwork=True)

    def test_link_comparison_catches_moved_hotspot_and_same_page_wrong_target(self):
        def linked_pdf(hotspot, target):
            with pdf.open() as doc:
                page = doc.new_page()
                page.insert_link({"kind": pdf.LINK_GOTO, "from": pdf.Rect(hotspot),
                                  "page": 0, "to": pdf.Point(target)})
                return doc.tobytes()

        good = linked_pdf((20, 20, 70, 32), (40, 100))
        moved = linked_pdf((24, 20, 74, 32), (40, 100))
        wrong = linked_pdf((20, 20, 70, 32), (40, 150))
        with pdf.open(stream=good, filetype="pdf") as src:
            self.assertNotIn("links", validate(src[0], src[0], []))
            for candidate in (moved, wrong):
                with pdf.open(stream=candidate, filetype="pdf") as changed:
                    self.assertIn("links", validate(changed[0], src[0], []))

    def test_auto_composition_keeps_internal_and_external_links_over_translated_text(self):
        with TemporaryDirectory() as work, pdf.open() as doc:
            root = Path(work)
            source, output = root / "manual.pdf", root / "translated.pdf"
            doc.new_page(width=250, height=230)
            doc.new_page(width=250, height=230)
            first = doc[0]
            first.insert_text((25, 50), "Volume settings", fontsize=12)
            first.insert_text((25, 92), "Sound options", fontsize=12)
            first.insert_link({"kind": pdf.LINK_GOTO, "from": pdf.Rect(22, 38, 130, 53),
                               "page": 1, "to": pdf.Point(35, 115)})
            first.insert_link({"kind": pdf.LINK_URI, "from": pdf.Rect(22, 80, 120, 94),
                               "uri": "https://example.org/manual"})
            doc[1].insert_text((25, 50), "Connect the instrument.", fontsize=12)
            doc.save(source)

            jobs = prepare_auto(source, root / "cache", root)
            translations = {"Volume settings": "Настройки звука", "Sound options": "Параметры звука",
                            "Connect the instrument.": "Подключите инструмент."}
            for job in jobs:
                data = json.loads(job.read_text(encoding="utf8"))
                data["layout_version"] = 2
                for item in data["items"]:
                    item.pop("direction")
                data["ru"] = {key: translations[value] for key, value in data["source"].items()}
                data["done"] = True
                data["usage"] = [["offline-fixture", 0]]
                job.write_text(json.dumps(data), encoding="utf8")
            prepare_auto(source, root / "cache", root)
            migrated = json.loads(jobs[0].read_text(encoding="utf8"))
            self.assertEqual(migrated["layout_version"], 4)
            self.assertIn("direction", migrated["items"][0])
            self.assertEqual(migrated["usage"], [["offline-fixture", 0]])
            self.assertTrue(migrated["done"])

            rows = compose_one((source, root / "cache", output))
            self.assertEqual(len(rows[0]["blocks"]), 2)
            with pdf.open(source) as original, pdf.open(output) as final:
                self.assertEqual(destinations(original[0]), destinations(final[0]))
                self.assertEqual(sum(destinations(final[0]).values()), 2)

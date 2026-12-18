import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf as pdf

from manualbot.archive import write
from manualbot.archive_layout import FONTS
from manualbot.auto import clean, prepare_auto
from manualbot.recovery import recover, valid
from manualbot.scan_regions import clean_value
from manualbot.technical_values import preserves_technical_values


class TechnicalNotationTests(unittest.TestCase):
    def test_accepts_fraction_glyphs_and_explicit_thousands_spaces(self):
        for source, target in (
            ("¼ inch jack", "Разъём 1/4 дюйма"),
            ("Use 1½ inches", "Используйте 1 1/2 дюйма"),
            ("Span −½ inch", "Интервал −1/2 дюйма"),
            ("Set 1\u202f000 Hz", "Установите 1000 Гц"),
            ("Set 1\u00a0000 Hz", "Установите 1000 Гц"),
            ("Sampling at 48000 Hz", "Частота дискретизации 48\u2009000 Гц"),
            ("1000 mA", "1\u202f000 мА"),
            ("1\u202f000\u202f001 Hz", "1000001 Гц"),
        ):
            with self.subTest(source=source, target=target):
                self.assertTrue(valid(source, target))

    def test_does_not_infer_punctuation_units_or_dimensions(self):
        for source, target in (
            ("Use ¼ inch", "Используйте 1/2 дюйма"),
            ("Use ½ inch", "Используйте 1/2 см"),
            ("Use −½ inch", "Используйте 1/2 дюйма"),
            ("Use 1½ inches", "Используйте 11/2 дюйма"),
            ("Use 1,000 Hz", "Используйте 1000 Гц"),
            ("Use 1.000 Hz", "Используйте 1000 Гц"),
            ("Use 1 000 Hz", "Используйте 1000 Гц"),
            ("Use 1\u202f00 Hz", "Используйте 100 Гц"),
            ("Use 1\u202f000\u202f50 Hz", "Используйте 100050 Гц"),
            ("Use 1\u202f000 mA", "Используйте 1000 А"),
        ):
            with self.subTest(source=source, target=target):
                self.assertFalse(preserves_technical_values(source, target))

    def test_ingress_does_not_discard_grouping_evidence(self):
        self.assertEqual(clean("Clock   48\u202f000 Hz"), "Clock 48000 Hz")
        self.assertEqual(clean_value("Частота\n48\u202f000 Гц"), "Частота 48000 Гц")
        self.assertEqual(clean("Columns 1 000 Hz"), "Columns 1 000 Hz")

    def test_equivalent_notation_is_not_sent_for_unnecessary_review(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "0001.json"
            source = {"0": "Use a ¼ inch connector at 48\u202f000 Hz."}
            value = "Используйте разъём 1/4 дюйма на частоте 48000 Гц."
            write(path, {"source": source, "ru": {}, "scan": False, "done": False})
            with (
                patch("manualbot.archive_packets.ask", return_value=({"0": value}, {})) as translate,
                patch("manualbot.archive_review.ask") as editor,
            ):
                for _ in range(2):
                    self.assertEqual(recover(None, [path], lambda *_: None), "")
            translate.assert_called_once()
            editor.assert_not_called()
            state = json.loads(path.read_text(encoding="utf8"))
            self.assertTrue(state["done"])
            self.assertEqual(state["ru"]["0"], value)

    def test_selective_cache_refresh_recovers_grouping_from_real_pdf_text(self):
        with TemporaryDirectory() as work, pdf.open() as doc:
            root = Path(work)
            source = root / "layout.pdf"
            for text in ("Sample rate 48\u00a0000 Hz", "Connect the instrument."):
                page = doc.new_page()
                page.insert_font(fontname="Probe", fontbuffer=FONTS[False].buffer)
                page.insert_text((25, 50), text, fontname="Probe")
            doc.save(source)

            jobs = prepare_auto(source, root / "cache", root)
            first, second = [json.loads(p.read_text(encoding="utf8")) for p in jobs]
            first.update(layout_version=3, source={"0": "Sample rate 48 000 Hz"})
            second.update(layout_version=3, ru={"0": "Подключите инструмент."}, done=True)
            write(jobs[0], first)
            write(jobs[1], second)
            untouched = jobs[1].read_bytes()

            prepare_auto(source, root / "cache", root)
            migrated = json.loads(jobs[0].read_text(encoding="utf8"))
            self.assertEqual(migrated["source"], {"0": "Sample rate 48000 Hz"})
            self.assertEqual(migrated["layout_version"], 4)
            self.assertEqual(jobs[1].read_bytes(), untouched)

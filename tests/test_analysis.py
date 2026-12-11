from pathlib import Path
import unittest
import pymupdf as fitz

from manualbot.analysis import profile_page, strategy_for


class AnalysisTest(unittest.TestCase):
    def test_simple_page_defaults_to_exact_overlay(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=300)
            page.insert_text((40, 70), 'A short instruction paragraph.', fontsize=11)
            profile = profile_page(page)
        self.assertEqual(profile.columns, 1)
        self.assertEqual(strategy_for(profile), 'exact_overlay')
        self.assertLess(profile.complexity, .35)

    def test_table_gets_specialized_strategy(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=300)
            for x in (30, 160, 280, 370):
                page.draw_line((x, 40), (x, 160))
            for y in (40, 70, 100, 130, 160):
                page.draw_line((30, y), (370, y))
            for y, row in ((60, ('Parameter', 'XR16', 'XR12')),
                           (90, ('Inputs', '16 XLR', '12 XLR')),
                           (120, ('Weight', '3 kg', '2 kg'))):
                for x, text in zip((35, 165, 285), row):
                    page.insert_text((x, y), text, fontsize=9)
            profile = profile_page(page)
        table = next(r for r in profile.regions if r.kind == 'table')
        self.assertEqual(strategy_for(profile, table), 'table_cells')

    def test_profile_document_uses_real_fixture_when_available(self):
        source = Path('local/candidates/XR16-XR12_layout-test.pdf')
        if not source.exists():
            self.skipTest('local pilot PDF is not present')
        from manualbot.analysis import profile_document
        profiles = profile_document(source)
        self.assertEqual(len(profiles), 12)
        self.assertTrue(any(p.tables for p in profiles))

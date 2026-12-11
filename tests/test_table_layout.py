from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf as f

from manualbot.table_layout import cells_on, compose_table_proof
from manualbot.pdf import compose, inspect
from manualbot.preflight import source_issues
from manualbot.publishing import PublicationFailure, require_finished


class TableProofTest(unittest.TestCase):
    def test_merged_table_uses_cells_only_when_grid_is_complete(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            output = Path(directory) / 'translated.pdf'
            with f.open() as doc:
                page = doc.new_page(width=480, height=320)
                for x in (30, 150, 390):
                    page.draw_line((x, 40), (x, 128))
                page.draw_line((270, 62), (270, 128))
                for y in (40, 62, 84, 106, 128):
                    page.draw_line((30, y), (390, y))
                for y, row in ((54, ('Parameter', 'Device family')),
                               (76, ('Model', 'XR16', 'XR12')),
                               (98, ('Weight', '3.0 kg', '2.4 kg')),
                               (120, ('Size', '12 mm', '10 mm'))):
                    for x, text in zip((35, 155, 275), row):
                        page.insert_text((x, y), text, fontsize=9)
                doc.save(source)

            plans = inspect(source)
            header = next(block for block in plans[0].blocks if block.source == 'Device family')
            self.assertEqual(header.mode, 'inline')
            self.assertIn('-t01-r01-c02', header.id)
            self.assertAlmostEqual(header.box[2], 390, places=1)
            report = compose(source, output, plans, {header.id: 'Семейство устройств'})
            self.assertEqual(report.inline, 1)
            with f.open(output) as result:
                self.assertIn('Семейство устройств', result[0].get_text(clip=f.Rect(header.box)))
                self.assertIn('3.0 kg', result[0].get_text())

            grid = [SimpleNamespace(cells=[(30,40,150,62),(150,40,390,62),None])]
            grid.extend(SimpleNamespace(cells=[(30,y,150,y+22),None,(270,y,390,y+22)])
                        for y in (62,84,106))
            detection = SimpleNamespace(tables=[SimpleNamespace(
                bbox=(30,40,390,128), rows=grid, row_count=4, col_count=3)])
            with patch.object(f.Page, 'find_tables', return_value=detection):
                plans = inspect(source)
                self.assertTrue(plans[0].merged_tables)
                self.assertTrue(any('объединёнными ячейками' in issue.reason for issue in source_issues(plans[0])))
                blocks = [block for block in plans[0].blocks if block.mode != 'keep']
                self.assertTrue(blocks)
                self.assertTrue(all(block.mode == 'appendix' for block in blocks))
                report = compose(source, output, plans, {block.id: 'Параметры' for block in blocks})
            with self.assertRaises(PublicationFailure):
                require_finished(report, len(blocks))
            with f.open(source) as original, f.open(output) as result:
                self.assertEqual(original[0].get_text(), result[0].get_text())

    def test_replacement_preserves_model_values_and_original(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td)/n for n in ('source.pdf','proof.pdf'))
            with f.open() as doc:
                p = doc.new_page()
                for x in (30,150,270,390):
                    p.draw_line((x,40),(x,106))
                for y in (40,62,84,106):
                    p.draw_line((30,y),(390,y))
                for y,texts in [(54,('Parameter','XR16','XR12')),(76,('Aux outputs','4 XLR','2 TRS')),(98,('Weight','3.0 kg','2.4 kg'))]:
                    for x,text in zip((35,155,275),texts):
                        p.insert_text((x,y),text,fontsize=9)
                doc.save(src)
            grid = [SimpleNamespace(cells=[(x,y,x+120,y+22) for x in (30,150,270)]) for y in (40,62,84)]
            detection = SimpleNamespace(tables=[SimpleNamespace(bbox=(30,40,390,106), rows=grid, col_count=3)])
            with patch.object(f.Page,'find_tables',return_value=detection):
                self.check_layout(src,out)

    def check_layout(self,src,out):
        original = src.read_bytes()
        with f.open(src) as doc:
            p = doc[0]
            by_text = {c.source:c for c in cells_on(p)}
        label = by_text['Aux outputs']
        left = by_text['4 XLR']
        self.assertTrue(label.id.endswith('-c01'))
        self.assertTrue(left.id.endswith('-c02'))
        report = compose_table_proof(src,out,1,{
            label.id:{'source':label.source,'translation':'Выходы AUX'},
            left.id:{'source':'2 TRS','translation':'Выход 2 TRS'},
        })
        self.assertEqual(report['placed'], [label.id])
        self.assertIn(left.id,report['skipped'])
        self.assertEqual(src.read_bytes(),original)
        with f.open(out) as doc:
            p = doc[0]
            self.assertIn('Выходы AUX',p.get_text(clip=f.Rect(label.box)))
            for text in ('XR16','XR12','4 XLR','2 TRS','3.0 kg','2.4 kg'):
                self.assertIn(text,p.get_text(clip=f.Rect(by_text[text].box)))

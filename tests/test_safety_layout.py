import unittest
import pymupdf as f
from manualbot.safety_layout import build_safety_placements
from manualbot.types import Block

class SafetyLayoutTest(unittest.TestCase):
    def test_region_reflows_complete_blocks_without_overflow(self):
        blocks=[Block('p002-b001',2,'Warning one.',(30,100,180,120),((30,100,180,120),),9,0,'Regular',True,()),Block('p002-b002',2,'Warning two.',(430,100,580,120),((430,100,580,120),),9,0,'Regular',True,())]
        with f.open() as doc:
            result=build_safety_placements(doc.new_page(width=805,height=595),blocks,{'p002-b001':'Первое предупреждение: внимательно прочитайте инструкцию.','p002-b002':'Второе предупреждение: используйте устройство только по назначению.'})
        self.assertEqual(result.skipped,{})
        self.assertEqual({x[0].id for x in result.placements},{'p002-b001','p002-b002'})
        self.assertTrue(all(row[2].y1<577 for _,_,rows in result.placements for row in rows))

    def test_group_failure_is_all_or_nothing(self):
        blocks=[Block('p002-b001',2,'Warning one.',(30,100,180,120),((30,100,180,120),),9,0,'Regular',True,()),Block('p002-b002',2,'Warning two.',(30,120,180,140),((30,120,180,140),),9,0,'Regular',True,())]
        with f.open() as doc:
            result=build_safety_placements(doc.new_page(width=200,height=170),blocks,{'p002-b001':'Первое предупреждение '*800,'p002-b002':'Второе предупреждение '*800})
        self.assertFalse(result.placements)
        self.assertEqual(set(result.skipped),{'p002-b001','p002-b002'})

    def test_missing_block_is_reported(self):
        block=Block('p002-b001',2,'Warning.',(30,100,180,120),((30,100,180,120),),9,0,'Regular',True,())
        with f.open() as doc:
            result=build_safety_placements(doc.new_page(width=805,height=595),[block],{})
        self.assertEqual(result.skipped,{'p002-b001':'нет подтверждённого перевода'})

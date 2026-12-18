import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as pdf

from manualbot.archive import prepare, directory, translate, write
from manualbot.archive_layout import build, numbers


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/'manual.pdf'
        self.out = self.root/'out.pdf'
        with pdf.open() as doc:
            p = doc.new_page()
            for y in range(60, 300, 30):
                p.insert_text((50,y), 'Set the volume to 10 before playing.')
            doc.new_page()
            doc[0].insert_link(dict(kind=pdf.LINK_GOTO, page=1, to=pdf.Point(0,0),
                                    **{'from':pdf.Rect(50,45,200,65)}))
            doc.set_toc([[1,'Chapter',1]])
            doc.save(self.source)
        self.folder = directory(self.source, self.root)
        prepare(self.source, self.folder)
        self.paths = sorted(self.folder.glob('*.json'))

    def test_partial_retry_resume_and_links(self):
        path = self.paths[0]
        data = json.loads(path.read_text(encoding='utf8'))
        self.assertFalse(data['scan'])
        answers = {k:'Громкость 10' for k in data['source']}
        first = next(iter(answers))
        with patch('manualbot.archive.ask',side_effect=[({first:answers[first]},{}),(answers,{})]) as ask, patch('manualbot.archive.time.sleep'):
            translate(None, path)
            translate(None, path)
            self.assertEqual(ask.call_count,2)
            self.assertNotIn(first,json.loads(ask.call_args.args[2]))
        with self.assertRaises(ValueError):
            build(self.source,self.root,self.out)
        with patch('manualbot.archive.ask',return_value=({'ru':['Проверка скана']},{})):
            translate(None,self.paths[1])
        report = build(self.source,self.root,self.out)
        self.assertEqual(report[0]['inline'],8)
        with pdf.open(self.out) as doc:
            self.assertEqual(doc[0].get_links()[0]['page'],1)
            self.assertEqual(len(doc.get_toc()),1)
            self.assertIn('Громкость',doc[0].get_text())
            self.assertIn('Проверка скана',doc[1].get_text())

    def test_overflow_and_numbers(self):
        data = json.loads(self.paths[0].read_text(encoding='utf8'))
        data['ru'] = {k:'Очень длинная строка ' * 24 + '12' for k in data['source']}
        data['done'] = True
        write(self.paths[0],data)
        rows = build(self.source,self.root,self.out,draft=True)
        self.assertTrue(rows[0]['notes'])
        self.assertIn('числа',rows[0]['issues'][0])
        self.assertFalse(rows[1]['done'])
        self.assertEqual(numbers('5,2 В'),numbers('5.2 V'))
        with pdf.open(self.out) as doc:
            self.assertIn('длинная',doc[0].get_text())
            self.assertIn('Set the volume',doc[0].get_text())


    def test_numeric_review_keeps_previous_text_and_rejects_dropped_values(self):
        from manualbot.archive_review import review
        path = self.paths[0]
        d = json.loads(path.read_text(encoding="utf8"))
        d.update(done=True, ru={'0':'Громкость 20','1':'Громкость 20'})
        write(path,d)
        with patch('manualbot.archive_review.ask',return_value=({'0':'Громкость 10','1':'Громкость 9'},{})):
            review(None,[path])
        d = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(d['ru'],{'0':'Громкость 10','1':'Громкость 20'})
        self.assertEqual(d['reviewed'],{'0':'Громкость 20'})

    def test_packets_do_not_confuse_same_id_across_pages(self):
        from manualbot.archive_packets import packets, process
        for path in self.paths:
            write(path,dict(scan=False,source={'0':'Level'}))
        groups = list(packets(self.paths))
        self.assertEqual(len(groups),1)
        with patch('manualbot.archive_packets.ask',return_value=({'0':'Уровень','1':'Громкость'},{})):
            process(None,groups[0])
        self.assertEqual([json.loads(p.read_text(encoding='utf8'))['ru']['0'] for p in self.paths],
                         ['Уровень','Громкость'])
        self.assertEqual(list(packets(self.paths)),[])

    def test_outlined_lines_with_native_text_trigger_vision(self):
        from manualbot.archive import outlined_text
        from unittest.mock import Mock
        page = Mock()
        rect = (0,0,120,10)
        page.get_bboxlog.return_value = [('fill-path',rect)]*20
        page.get_cdrawings.return_value = [dict(type='f',rect=rect,items=[0]*250)]*20
        self.assertTrue(outlined_text(page))
        page.get_cdrawings.return_value = [dict(type='f',rect=rect,items=[0]*4)]*20
        self.assertFalse(outlined_text(page))

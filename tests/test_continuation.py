import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx
import pymupdf as f

from manualbot.pdf import append_review_copy, compose, inspect
from manualbot.settings import ApiSettings
from manualbot.translation import REPAIR, REVIEW, Translator
from manualbot.types import Block, PagePlan


class ContinuationTest(TestCase):
    def test_review_copy_keeps_unconfirmed_source_and_appends_verified_text(self):
        with TemporaryDirectory() as directory:
            source, draft, output = (Path(directory) / name for name in ('source.pdf', 'draft.pdf', 'review.pdf'))
            with f.open() as doc:
                page = doc.new_page()
                page.insert_text((55, 80), 'Notes')
                page.insert_text((55, 150), 'Disconnect before service.')
                doc.save(source)
            plans = inspect(source)
            block = plans[0].blocks[0]
            translation = 'Подтверждённый перевод. ' * 25
            report = compose(source, draft, plans, {block.id: translation})
            preview = append_review_copy(draft, output, plans, report)
            self.assertEqual(preview.supplement_locations, {block.id: 2})
            self.assertEqual(preview.missing_blocks, 1)
            with f.open(output) as doc:
                self.assertEqual(len(doc), 3)
                self.assertIn('Disconnect before service.', doc[0].get_text())
                self.assertIn('Подтверждённый перевод.', doc[1].get_text())
                self.assertEqual(doc[1].get_links()[0]['page'], 0)
                self.assertIn('Перевод для просмотра', doc[2].get_text())
                self.assertIn('Без подтверждённого перевода: 1', doc[2].get_text())
            preview = append_review_copy(draft, output, plans, report, include_translations=False)
            self.assertEqual(preview.supplement_locations, {})
            with f.open(output) as doc:
                self.assertEqual(len(doc), 2)
                self.assertIn('Notes', doc[0].get_text())
                self.assertIn('Перевод для просмотра', doc[1].get_text())
                self.assertIn('Перевод не удалось разместить: 1', doc[1].get_text())
                self.assertNotIn('Подтверждённый перевод.', doc[1].get_text())

    def test_appendix_is_paginated_and_links_to_source(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td)/filename for filename in ('source.pdf','result.pdf'))
            with f.open() as pdf:
                pdf.new_page().insert_text((55, 80), 'Read the manual.')
                pdf.set_toc([[1, 'Original', 1]])
                pdf.save(src)
            plan = inspect(src)
            block = plan[0].blocks[0]
            phrase = 'Прочитайте руководство.'
            report = compose(src, out, plan, {block.id: (phrase+' ')*350}, include_appendix=True)
            self.assertEqual(report.supplement_locations, {block.id: 2})
            self.assertGreater(report.supplement_pages, 1)
            with f.open(out) as pdf:
                self.assertEqual(pdf.get_toc()[0], [1, 'Original', 1])
                self.assertEqual(len(pdf), 1+report.supplement_pages)
                self.assertIn('Read the manual.', pdf[0].get_text())
                text = ' '.join(' '.join(p.get_text() for p in list(pdf)[1:]).split())
                for word in phrase.split():
                    self.assertEqual(text.split().count(word),350)
                for n in range(1,len(pdf)):
                    self.assertEqual(pdf[n].get_links()[0]['page'],0)


class RepairTest(IsolatedAsyncioTestCase):
    async def test_api_failure_keeps_usable_drafts_and_leaves_unreviewed_warnings_original(self):
        box = (0, 0, 100, 20)
        blocks = [Block('plain', 1, 'Overview', box, (box,), 12, 0, 'Regular', False, ()),
                  Block('warning', 1, 'Do not open.', box, (box,), 12, 0, 'Regular', True, ())]
        calls = []

        def respond(request):
            calls.append(request)
            if len(calls) > 1:
                return httpx.Response(401)
            rows = [{'id': 'plain', 'translation': 'Обзор'},
                    {'id': 'warning', 'translation': 'Не открывайте.'}]
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps({'blocks': rows})}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            translator = Translator(ApiSettings('https://example.org', 't', 'r', 'dummy'), client)
            texts, issues = await translator.translate([PagePlan(1, blocks, [], [])])
        self.assertEqual(texts, {'plain': 'Обзор'})
        self.assertTrue(any(issue.block == 'warning' and issue.level == 'review' for issue in issues))
        self.assertEqual(len(calls), 2)

    async def test_editor_can_keep_a_name_but_cannot_clear_an_unchanged_warning(self):
        box = (0, 0, 100, 20)
        blocks = [Block('name', 1, 'Example Audio', box, (box,), 12, 0, 'Regular', False, ()),
                  Block('warning', 1, 'Do Not Open', box, (box,), 12, 0, 'Regular', True, ())]

        def respond(request):
            messages = json.loads(request.content)['messages']
            supplied = json.loads(messages[1]['content'])['blocks']
            rows = [{'id': row['id'], **({'status': 'keep'} if messages[0]['content'] in (REVIEW, REPAIR)
                                         else {'translation': row['source']})} for row in supplied]
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps({'blocks': rows})}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            translator = Translator(ApiSettings('https://example.org', 't', 'r', 'dummy'), client)
            texts, issues = await translator.translate([PagePlan(1, blocks, [], [])])
        self.assertEqual(texts, {})
        self.assertEqual({issue.block: issue.level for issue in issues}, {'name': 'retained', 'warning': 'review'})

    async def test_uncertain_block_is_retranslated(self):
        box=(0,0,100,20)
        block=Block('p001-b001',1,'Do not block vents.',box,(box,),10,0,'Regular',True,())
        seen=[]
        def respond(request):
            prompt=json.loads(request.content)['messages'][0]['content']
            seen.append(prompt)
            row={'id':block.id}
            if prompt==REVIEW:
                row.update(status='review')
            elif prompt==REPAIR:
                row.update(status='fix',translation='Не перекрывайте вентиляционные отверстия.')
            else:
                row.update(translation='Перекройте вентиляционные отверстия.')
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps({'blocks':[row]})}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result, issues = await Translator(ApiSettings('https://example.org','t','r','dummy'),client).translate([PagePlan(1,[block],[],[])])
        self.assertEqual(seen[1:], [REVIEW, REPAIR])
        self.assertEqual(result[block.id], 'Не перекрывайте вентиляционные отверстия.')
        self.assertFalse(issues)

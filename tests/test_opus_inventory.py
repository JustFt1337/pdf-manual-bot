import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

import httpx
import pymupdf as fitz

from manualbot import full_edition as full
from manualbot.full_api import FullAPI, VisionProfile


class OpusInventoryTest(IsolatedAsyncioTestCase):
    async def replay(self, outcome):
        calls = []
        original = {'page': 1, 'note': 'Page inventory.', 'blockers': [], 'extra': []}
        figure = {'kind': 'figure', 'box_fraction': [.2, .3, .7, .8], 'text': 'Room diagram',
                  'labels': ['p001-v001']}
        label = {'kind': 'text', 'box_fraction': [.3, .4, .4, .5], 'text': 'Right'}

        def response(request):
            body = json.loads(request.content)
            self.assertEqual(body['model'], 'claude-opus-5-5')
            self.assertNotIn('tools', body)
            task = body['messages'][0]['content']
            payload = json.loads(body['messages'][1]['content'][0]['text'])
            calls.append(task)
            result, finish = original, 'stop'
            if outcome.startswith('tools'):
                if len(calls) == 2:
                    self.assertIn(full.OPUS_JSON_RETRY, task)
                    self.assertNotIn(full.VISUAL_CLARIFICATION, task)
                if len(calls) == 1 or outcome == 'tools_twice':
                    finish, result = 'tool_calls', {'unused': True}
            elif len(calls) == 1:
                result = {**original, 'extra': [figure, label]}
            else:
                self.assertIn('Repair exactly input.target', task)
                self.assertEqual(payload['invalid_figure_labels']['returned_labels'], ['p001-v001'])
                self.assertIn('p001-v002', payload['invalid_figure_labels']['allowed_label_ids'])
                self.assertNotIn('p001-v001', payload['invalid_figure_labels']['allowed_label_ids'])
                self.assertEqual(payload['previous_extra_index'][1]['text'], 'Right')
                result = {'blockers': [], 'append': [],
                          'edits': [{'id': 'p001-v001', 'patch': {'labels': ['p001-v002']}}],
                          'checks': [{'item': 1, 'status': 'resolved', 'observation': 'Right is p001-v002.'}]}
            return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': finish,
                'message': {'content': json.dumps(result)}}], 'usage': {'prompt_tokens': 40, 'completion_tokens': 20}})

        async def run_pdf(fn, *args):
            return fn(*args)

        with TemporaryDirectory() as tmp, fitz.open() as doc:
            directory = Path(tmp)
            source = directory / 'in.pdf'
            doc.new_page(width=100, height=100).insert_text((10, 15), 'Source')
            doc.save(source)
            inventory, _ = full.prepare_source(source, directory)
            async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
                api = FullAPI(VisionProfile.experimental_opus(), 'fake', client, directory)
                args = (source, inventory, directory, run_pdf, lambda _: None)
                if outcome == 'tools_twice':
                    with self.assertRaisesRegex(full.ReplyError, 'tool_calls'):
                        await full.inventory_pages(api, *args)
                else:
                    pages = await full.inventory_pages(api, *args)
                    if outcome == 'labels':
                        self.assertEqual(pages[1]['fragments'][-2]['labels'], ['p001-v002'])
                    resumed = FullAPI(api.profile, 'fake', client, directory)
                    self.assertEqual(await full.inventory_pages(resumed, *args), pages)
                self.assertEqual(len(calls), 2)
                report = json.loads((directory / 'inventory-review.json').read_text(encoding='utf-8'))
                if outcome == 'tools_twice':
                    self.assertEqual(report['review']['1']['final']['code'], 'api_tool_calls')

    async def test_gateway_recovers_and_reuses_valid_reply(self):
        await self.replay('tools_once')

    async def test_repeated_tool_call_stops_without_trying_another_model(self):
        await self.replay('tools_twice')

    async def test_repair_pass_gets_exact_label_candidates_and_keeps_text(self):
        await self.replay('labels')

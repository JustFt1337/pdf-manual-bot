import asyncio
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock

import httpx
import pymupdf as fitz
from PIL import Image

from manualbot.document_plan import collect
from manualbot.full_edition import execute
from manualbot.full_api import FullAPI, ReplyError, SourceFirstPaused, SourceFirstTransport, VisionProfile
from manualbot.native_edition import render_native_edition
from manualbot.native_inventory import (
    panel_markings, paragraph_columns, raster_batches, review_artwork, source_objects, validate_review_batch,
)
from manualbot.scoped_translation import validate_translation
from manualbot.source_duplicates import duplicate_candidates, review_automatic_duplicates
from manualbot.trial_plan import Trial


class RasterGroupsTest(TestCase):
    def test_batch_keeps_exact_ids_and_does_not_merge_table_with_diagram(self):
        boxes = [{'id': 'r1', 'box': [0, 0, 120, 80], 'native_ids': []},
                 {'id': 'r2', 'box': [150, 0, 270, 80], 'native_ids': []}]
        batch = [(box, 'image', box['id'] + '-crop') for box in boxes]
        result = [
            {'id': 'r1', 'image': 1, 'crop_ref': 'r1-crop',
             'kind': 'embedded_text', 'observation': 'Two values in different cells.',
             'regions': [{'role': 'table', 'text': '48 V', 'box': [.1, .1, .4, .3]},
                         {'role': 'table', 'text': '80 Hz', 'box': [.55, .1, .9, .3]}]},
            {'id': 'r2', 'image': 2, 'crop_ref': 'r2-crop',
             'kind': 'embedded_text', 'observation': 'Connector and its instruction.',
             'regions': [{'role': 'marking', 'text': 'USB', 'box': [.05, .1, .3, .3]},
                         {'role': 'diagram', 'text': 'Connect the device.', 'box': [.35, .1, .9, .4]}]},
        ]
        accepted = validate_review_batch({'reviews': list(reversed(result))}, batch, {})
        self.assertEqual(len(accepted), 2)
        one = accepted['r1'][0]['regions']
        two = accepted['r2'][0]['regions']
        self.assertEqual([x['text'] for x in one], ['48 V', '80 Hz'])
        self.assertEqual([x['role'] for x in two], ['marking', 'diagram'])
        self.assertGreater(two[0]['box'][0], 150)
        for reply in ({'reviews': result[:1]}, {'reviews': [result[0]] * 2},
                      {'reviews': [result[0], {**result[1], 'id': 'unknown'}]},
                      {'reviews': [{**result[0], 'image': 2, 'crop_ref': 'r2-crop'}, result[1]]}):
            with self.subTest(reply=reply), self.assertRaises(ReplyError):
                validate_review_batch(reply, batch, {})
        with self.assertRaises(ReplyError):
            review_artwork({**result[0], 'regions': [*result[0]['regions'], result[0]['regions'][0]]},
                           'r1', artwork=boxes[0], fragments={})
        block = {'id': 'cell-1', 'source': 'Set the filter to 80 Hz.'}
        with self.assertRaises(ValueError):
            validate_translation({'blocks': [{'id': 'cell-1', 'status': 'translated',
                                              'translation': 'Установите фильтр на 80 кГц.'}]}, [block])

    def test_alchemix_sized_batch_budget_preserves_per_image_reply_allowance(self):
        profile = VisionProfile.experimental_v2()['vision']
        pending = [({'id': str(n)}, 'image', str(n)) for n in range(32)]
        result = list(raster_batches(pending, profile))
        self.assertEqual([len(batch) for batch in result], [2] * 16)

    def test_three_line_reflow_reopens_without_losing_text_or_moving_neighbor(self):
        final = 'Установите усиление на самое низкое из доступных значений.'
        with TemporaryDirectory() as work:
            path = Path(work)
            source, output = path / 'source.pdf', path / 'edition.pdf'
            with fitz.open() as pdf:
                page = pdf.new_page(width=132, height=350)
                page.insert_text((12, 73), 'Set gain to minimum.', fontsize=10)
                page.insert_text((26, 174), '48 V', fontsize=13)
                pdf.save(source)
            inventory, _ = collect(source, 'all', trial=True, structured=True)
            _, fragments, groups, decisions = source_objects(source, inventory)
            key = next(key for key, row in decisions.items() if row['action'] == 'translate')
            trial = Trial('test', 'all', groups, [], [], fragments, [[{'fragment_id': key}]])
            regions = render_native_edition(source, output, trial, {key: final}, decisions)
            selected = next(row for row in regions if row['id'] == key)
            self.assertTrue(selected.get('local_reflow'))
            with fitz.open(source) as before, fitz.open(output) as after:
                baseline = before[0].search_for('48 V')
                self.assertEqual(baseline, after[0].search_for('48 V'))
                actual = after[0].get_textbox(fitz.Rect(selected['box']) + (-1, -1, 1, 1))
                self.assertEqual(' '.join(actual.split()), final)
                self.assertGreaterEqual(len(actual.splitlines()), 3)


class SourceGeometryTest(TestCase):
    def test_graphic_label_inheritance_is_local_and_style_sensitive(self):
        native = {}
        decisions = {}
        styles = {}

        def fragment(key, text, box, font='panel', size=3, marking=False):
            native[key] = {'text': text, 'box': box}
            decisions[key] = {'action': 'preserve' if marking else 'translate',
                              'reason': 'marking' if marking else 'text'}
            styles[key] = (size, (font,))

        for n in range(12):
            x = 10 + 7 * n
            fragment(f's{n}', ('SIG', 'PEAK', 'CLIP', 'MUTE')[n % 4],
                     [x, 30, x + 5, 33], marking=True)
        fragment('one', 'Gain trim', [12, 38, 21, 41])
        fragment('two', 'GAIN TRIM', [52, 38, 62, 41])
        fragment('elsewhere', 'Gain trim', [112, 38, 127, 41])
        fragment('other_style', 'Gain trim', [50, 45, 70, 53], font='caption', size=8)
        fragment('instruction', 'Use gain trim', [30, 60, 55, 63])
        fragment('unrelated', 'Gain trim', [190, 330, 208, 333])
        fragment('wide', 'Use this control to reduce noise.', [120, 45, 240, 56], size=10)
        artwork = [{'id': 'panel_1', 'kind': 'vector', 'box': [0, 0, 220, 350],
                    'native_ids': [key for key in native if key not in ('elsewhere', 'wide')]}]
        panel_markings(artwork, native, styles, decisions)
        self.assertEqual(decisions['one']['reason'], 'panel_context')
        self.assertEqual(decisions['two']['reason'], 'panel_repeat')
        self.assertEqual(native['two']['marking_evidence']['representative'], 'one')
        self.assertEqual(native['two']['marking_evidence']['graphic_id'], 'panel_1')
        for key in ('elsewhere', 'other_style', 'instruction', 'unrelated', 'wide'):
            self.assertEqual(decisions[key]['action'], 'translate')

    def test_multiline_source_columns_follow_the_original_left_alignment(self):
        lines = [{'box': [36, 20, 386, 30]}, {'box': [36.8, 31, 310, 41]}]
        self.assertEqual(paragraph_columns({'source_lines': lines}), [36, 386])
        lines[1]['box'][0] = 52
        self.assertIsNone(paragraph_columns({'source_lines': lines}))


class IndependentReviewTest(IsolatedAsyncioTestCase):
    async def test_parallel_cover_title_requires_review_and_keeps_distinct_follow_up(self):
        fragments = {
            'en': {'page': 1, 'box': [40, 350, 260, 380], 'text': 'USER MANUAL'},
            'it': {'page': 1, 'box': [35, 375, 265, 405], 'text': 'MANUALE UTENTE'},
            'unique': {'page': 1, 'box': [36, 406, 264, 424], 'text': 'Conservatelo per future consultazioni'},
            'different': {'page': 1, 'box': [35, 378, 265, 408], 'text': 'MANUALE UTENTE E GARANZIA'},
        }
        inventory = {'pages': [{'page': 1, 'size': [300, 450]}]}
        decisions = {key: {'action': 'translate'} for key in fragments}
        candidates = duplicate_candidates(fragments, decisions, inventory)
        self.assertEqual([(row['id'], row['reference']) for row in candidates], [('it', 'en')])
        self.assertEqual(decisions['it']['action'], 'translate')

        async def predict(stage, task, packet, validate, *, role, **kwargs):
            self.assertEqual(role, 'translation')
            self.assertEqual(packet['candidates'], candidates)
            return validate({'reviews': [{'id': 'it', 'reference': 'en', 'coverage': 'complete',
                                          'evidence': 'Both lines are generic titles for the same manual.'}]})

        with TemporaryDirectory() as work:
            roles = VisionProfile.experimental_v2()
            api = FullAPI(roles['vision'], '', None, Path(work), role_profiles=roles, source_first=True)
            api.ask = predict
            await review_automatic_duplicates(api, fragments, decisions, inventory)
        self.assertEqual(decisions['it']['action'], 'duplicate')
        self.assertTrue(all(decisions[key]['action'] == 'translate' for key in ('en', 'unique', 'different')))

    async def test_partial_and_changed_values_remain_and_only_complete_is_excluded(self):
        fragments = {
            'en': {'page': 1, 'box': [20, 40, 390, 85],
                   'text': 'Use the device with the cable and connect the controller to the 48 V input.'},
            'fr': {'page': 2, 'box': [20, 40, 390, 85],
                   'text': 'Utilisez cet appareil avec le câble et connectez le contrôleur sur une entrée de 48 V.'},
            'fr2': {'page': 3, 'box': [20, 40, 390, 85],
                    'text': 'Utilisez cet appareil avec le câble, puis connectez le contrôleur sur une entrée de 48 V et activez le relais.'},
            'fr3': {'page': 4, 'box': [20, 40, 390, 85],
                    'text': 'Utilisez cet appareil avec le câble et connectez le contrôleur sur une entrée de 80 V.'},
        }
        inventory = {'pages': [{'page': n, 'size': [400, 600]} for n in range(1, 5)]}
        decisions = {key: {'action': 'translate'} for key in fragments}
        self.assertEqual([item['id'] for item in duplicate_candidates(fragments, decisions, inventory)], ['fr', 'fr2'])

        async def predict(stage, task, packet, validate, *, role, **kwargs):
            self.assertEqual(role, 'translation')
            for key, fragment in fragments.items():
                self.assertTrue(fragment['text'])
                self.assertEqual(decisions[key]['action'], 'translate')
            return validate({'reviews': [{'id': 'fr', 'reference': 'en', 'coverage': 'complete',
                                          'evidence': 'Both instructions bind the controller to the same 48 V input.'},
                                         {'id': 'fr2', 'reference': 'en', 'coverage': 'partial',
                                          'evidence': 'The French paragraph adds activation of the relay.'}]})

        with TemporaryDirectory() as work:
            role = VisionProfile.experimental_v2()
            api = FullAPI(role['vision'], '', None, Path(work), role_profiles=role, source_first=True)
            api.ask = predict
            links = await review_automatic_duplicates(api, fragments, decisions, inventory)
            self.assertEqual([link['id'] for link in links], ['fr'])
            self.assertEqual(decisions['fr2']['action'], 'translate')
            self.assertEqual(decisions['fr3']['action'], 'translate')
            self.assertEqual(decisions['en']['action'], 'translate')


class InterruptedPackageTest(IsolatedAsyncioTestCase):
    async def test_interrupted_attempt_remains_reserved_and_no_usage_is_needed_to_pause(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'state.json'
            path.write_text(json.dumps({'reserved_units': 50, 'open_until': 0, 'failures': {},
                                        'in_flight': {'model': 'glm', 'reserved_at': 1}}), encoding='utf-8')
            http = AsyncMock()
            guard = SourceFirstTransport(path, budget=100, maximum_charge=50)
            with self.assertRaises(SourceFirstPaused):
                await guard.post(http, 'https://test', headers={}, json_body={'model': 'terra'}, on_send=self.fail)
            http.post.assert_not_awaited()
            state = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(state['reserved_units'], 50)
            self.assertEqual(state['interrupted_attempts'], 1)
            self.assertGreater(state['open_until'], 0)

    async def test_rate_limit_pauses_all_roles_without_additional_reservation(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            guard = SourceFirstTransport(path / 'package.json', budget=200, maximum_charge=50)
            roles = VisionProfile.experimental_v2()
            http = AsyncMock()
            http.post.return_value = httpx.Response(429, headers={'Retry-After': '120'})
            api = FullAPI(roles['vision'], '', http, path / 'job', role_profiles=roles, source_first=True, transport=guard)
            with self.assertRaises(SourceFirstPaused):
                await api.ask('analysis', 'test', {'sample': 1}, bool, role='vision')
            with self.assertRaises(SourceFirstPaused):
                await api.ask('translation', 'test', {'sample': 2}, bool, role='translation')
            http.post.assert_awaited_once()
            self.assertEqual(api.stats['analysis']['by_role']['vision'], {'requests': 1, 'retries': 0})
            state = json.loads(guard.path.read_text(encoding='utf-8'))
            self.assertEqual(state['reserved_units'], 50)


    async def test_source_first_job_preserves_documents_and_records_pause_when_budget_exhausted(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            source, output = folder / 'source.pdf', folder / 'result.pdf'
            with fitz.open() as pdf, BytesIO() as data:
                p = pdf.new_page()
                p.insert_text((32, 54), 'Read the instructions.', fontsize=12)
                Image.new('RGB', (32, 32), 'white').save(data, format='PNG')
                p.insert_image(fitz.Rect(20, 100, 120, 200), stream=data.getvalue())
                pdf.save(source)
            inventory, _ = collect(source, 'all', trial=True, structured=True)
            bank = folder / 'package.json'
            bank.write_text(json.dumps({'reserved_units': 50, 'open_until': 0, 'failures': {}}), encoding='utf-8')
            http = AsyncMock()
            roles = VisionProfile.experimental_v2()
            api = FullAPI(roles['vision'], '', http, folder / 'job', role_profiles=roles, source_first=True,
                          transport=SourceFirstTransport(bank, budget=50, maximum_charge=50))
            with self.assertRaisesRegex(SourceFirstPaused, 'единицах пакета'):
                await execute(api, source, output, folder, inventory, asyncio.to_thread, lambda *_: None)
            self.assertFalse(output.exists())
            self.assertTrue((api.checkpoints / 'source-manifest.json').is_file())
            self.assertTrue((api.checkpoints / 'native-analysis.json').is_file())
            report = json.loads((api.checkpoints / 'last-run.json').read_text(encoding='utf-8'))
            self.assertTrue(report['failure']['paused'])
            self.assertEqual(api.ledger['requests'], 0)
            http.post.assert_not_awaited()

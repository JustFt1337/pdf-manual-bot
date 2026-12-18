import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import httpx
import pymupdf as fitz

from manualbot import bot, full_edition as full
from manualbot.full_api import FullAPI, VisionProfile, digest
from manualbot.settings import ApiSettings
from manualbot.trial_pdf import render_trial
from manualbot.vision_png import png_dimensions

BASE = 'https://api.deepseek.com'
OFFICIAL = ApiSettings(BASE, 'deepseek-flash', '', 'fake')


class VisionTest(TestCase):
    def test_official_flash_and_alias_use_built_in_profile(self):
        with patch.dict(os.environ, MANUALBOT_VISION_PROFILE=''):
            for model in ('deepseek-flash', 'deepseek-v4-flash-vision-exp'):
                profile = VisionProfile.load(ApiSettings(BASE, model, '', 'fake'))
                self.assertTrue(profile.official_flash)
                self.assertEqual(profile.context, 1_000_000)
                self.assertEqual(profile.image_tokens, 1024)
                self.assertGreaterEqual(profile.images, 2)

    def test_official_context_change_keeps_paid_checkpoints_and_budget(self):
        with patch.dict(os.environ, MANUALBOT_VISION_PROFILE=''), TemporaryDirectory() as directory:
            profile = VisionProfile.load(OFFICIAL)
            parent = Path(directory)
            fields = asdict(profile)
            del fields['output_parameter']
            self.assertEqual(profile.checkpoint_directory(parent), parent / digest(fields))
            old = parent / digest({**fields, 'context': 128_000})
            old.mkdir()
            (old / 'budget.json').write_text('{"requests": 5, "reserved": 5000}', encoding='utf-8')
            self.assertEqual(profile.checkpoint_directory(parent), old)
            self.assertGreater(profile.reservation('task', {'source': 'a' * 130000}, 1, 2048), 128_000)

    def test_unknown_override_or_custom_url_has_no_implicit_profile(self):
        with patch.dict(os.environ, MANUALBOT_VISION_PROFILE=''):
            for api in (ApiSettings(BASE, 'deepseek-flash', '', 'fake', 'other-model'),
                        ApiSettings('https://vision.example/v1', 'deepseek-flash', '', 'fake')):
                with self.assertRaisesRegex(ValueError, 'MANUALBOT_VISION_PROFILE'):
                    VisionProfile.load(api)

    def test_custom_endpoint_requires_exact_explicit_profile(self):
        custom = dict(base_url='https://vision.example/v1', model='DeepSeek-VL2',
                      context=64_000, output=8_000, images=4, image_tokens=3_000)
        with patch.dict(os.environ, MANUALBOT_VISION_PROFILE=json.dumps(custom)):
            self.assertEqual(VisionProfile.load(ApiSettings(custom['base_url'], 'DeepSeek-VL2', '', 'fake')),
                             VisionProfile(**custom))
            with self.assertRaisesRegex(ValueError, 'MANUALBOT_VISION_PROFILE'):
                VisionProfile.load(OFFICIAL)


class InventorySplitsTest(TestCase):
    def setUp(self):
        self.page = {'page': 1, 'size': [100, 100], 'fragments': [
            {'id': 'p001-f002', 'text': 'Title', 'box': [0, 0, 40, 10]},
            {'id': 'p001-f007', 'text': 'First\nSecond\nThird', 'box': [0, 20, 40, 50],
             'source_lines': [{'text': text, 'box': [0, i, 40, i + 10]}
                              for i, text in zip((20, 30, 40), ('First', 'Second', 'Third'))]},
        ]}
        self.inventory = {'page_count': 92, 'pages': [self.page]}

    def inventory_reply(self, splits):
        return full.inventory_reply({'page': 1, 'splits': splits, 'extra': [],
                                     'note': 'First page.', 'blockers': []}, self.page, self.inventory)

    def test_payload_exposes_only_eligible_slot_and_numbers_the_lines(self):
        title, body = full.analysis_payload(self.page, self.inventory)['fragments']
        self.assertNotIn('split_slot', title)
        self.assertEqual((body['id'], body['split_slot'], body['line_count']), ('p001-f007', 1, 3))
        self.assertEqual(body['source_lines'], [[1, 'First'], [2, 'Second'], [3, 'Third']])
        self.assertEqual(self.page['fragments'][1]['source_lines'][1]['text'], 'Second')

    def test_identical_repeats_keep_every_line_exactly_once(self):
        proposal = {'slot': 1, 'ends': [1, 3]}
        fragments = self.inventory_reply([proposal, dict(proposal)])['fragments']
        self.assertEqual([(f['id'], f['text']) for f in fragments], [
            ('p001-f002', 'Title'), ('p001-f007.s1', 'First'), ('p001-f007.s2', 'Second\nThird')])

    def test_internal_cuts_include_the_last_line_and_keep_child_ids(self):
        fragments = self.inventory_reply([{'slot': 1, 'cut_after': [2, 1]}])['fragments']
        self.assertEqual([(f['id'], f['text']) for f in fragments[1:]], [
            ('p001-f007.s1', 'First'), ('p001-f007.s2', 'Second'), ('p001-f007.s3', 'Third')])

    def test_bad_internal_cuts_report_the_source_id_and_range(self):
        for cuts in ([0], [4], [True]):
            with self.subTest(cuts=cuts), self.assertRaisesRegex(ValueError, 'p001-f007.*1–2'):
                self.inventory_reply([{'slot': 1, 'cut_after': cuts}])

    def test_redundant_cuts_do_not_create_or_drop_children(self):
        self.assertEqual(self.inventory_reply([{'slot': 1, 'cut_after': [1, 1, 3]}])['fragments'],
                         self.inventory_reply([{'slot': 1, 'cut_after': [1]}])['fragments'])
        for cuts in ([], [3, 3]):
            self.assertEqual(self.inventory_reply([{'slot': 1, 'cut_after': cuts}])['fragments'],
                             self.inventory_reply([])['fragments'])

    def test_figure_accepts_native_parent_id_and_keeps_nearby_text_as_text(self):
        result = full.inventory_reply({'page': 1, 'splits': [{'slot': 1, 'cut_after': [1]}], 'blockers': [],
            'note': 'Figure.', 'extra': [{'kind': 'figure', 'text': 'Front panel', 'labels': ['p001-f007'],
                                         'box_fraction': [0, .2, .5, .3]}]}, self.page, self.inventory)
        figure = result['fragments'][-1]
        self.assertEqual(figure['labels'], ['p001-f007.s1'])
        self.assertEqual(figure['related_ids'], ['p001-f007.s2'])
        self.assertIn('p001-f007.s2', {row['id'] for row in result['fragments']})

    def test_number_of_split_item_stays_linked_to_continuation(self):
        marker, english, foreign = 'p001-f007.s1', 'p001-f007.s2', 'p002-f001'
        idx = {
            marker: {'id': marker, 'text': '(1)', 'parent_id': 'p001-f007', 'source_line_range': [1, 1]},
            english: {'id': english, 'text': 'Read instructions.', 'parent_id': 'p001-f007',
                      'source_line_range': [2, 2]},
            foreign: {'id': foreign, 'text': '(1) Lire les instructions.'},
        }
        packet = {'pages': [{'page': 1, 'fragments': [idx[marker], idx[english]], 'has_text': True, 'image_count': 0},
                            {'page': 2, 'fragments': [idx[foreign]], 'has_text': True, 'image_count': 0}]}
        reply = {'decisions': [{'id': foreign, 'action': 'duplicate', 'reason': 'Same instruction',
                                'equivalent_ids': [english]}],
                 'duplicate_links': [{'id': foreign, 'evidence': 'Read instructions.',
                                      'items': [{'number': 1, 'english_id': english}]}]}
        numbering = full.inherited_item_numbers(idx)
        self.assertEqual(numbering, {english: [1]})
        decisions, links = full.scope_reply(reply, packet, {foreign}, idx, numbering=numbering)
        self.assertEqual(decisions[0]['action'], 'duplicate')
        self.assertEqual(links[0]['items'], [{'number': 1, 'english_id': english}])

    def test_figure_recovery_selects_two_separate_artwork_objects(self):
        ident, caption = 'p001-v001', 'p001-v002'
        figure = {'id': ident, 'page': 1, 'box': [0, 0, 90, 98], 'text': 'Front panels', 'kind': 'figure'}
        text = {caption: {'id': caption, 'page': 1, 'box': [5, 10, 20, 40],
                          'text': 'Safety note', 'visual': True}}
        artwork = {'a1': {'box': [10, 20, 30, 40]}, 'a2': {'box': [45, 20, 70, 40]}}
        proposal = {'parts': [{'artwork_ids': ['a1'], 'labels': []}, {'artwork_ids': ['a2'], 'labels': []}],
                    'text_boxes': [{'id': caption, 'box': [5, 70, 35, 90]}]}
        parts, moved, corrected = full.figure_parts(proposal, figure, fitz.Rect(0, 0, 100, 100), artwork,
                                                     {1: self.page}, text, {caption: 'translate'})
        self.assertEqual(set(parts), {ident, ident + '.part2'})
        self.assertEqual(parts[ident + '.part2']['source_parent'], ident)
        self.assertEqual(moved[caption], [5, 70, 35, 90])
        self.assertEqual(corrected[caption]['text'], 'Safety note')

    def test_verified_visual_text_clearance_and_literal_markings_are_retained(self):
        ident, caption, numeral = 'p001-v001', 'p001-v002', 'p001-f003'
        figure = {'id': ident, 'page': 1, 'box': [0, 0, 90, 98], 'text': 'Front panel', 'kind': 'figure'}
        text = {caption: {'id': caption, 'page': 1, 'box': [5, 10, 20, 40],
                          'text': 'Safety note', 'visual': True},
                numeral: {'id': numeral, 'page': 1, 'box': [12, 24, 16, 31], 'text': '(12)'}}
        artwork = {'a1': {'box': [10, 20, 30, 40]}}
        proposal = {'status': 'confirmed', 'parts': [
            {'artwork_ids': ['a1'], 'labels': ['12', 'REMOTE'],
             'clear_of_text': [{'id': caption, 'observation': 'The note is above the panel.'}]}]}
        parts, _, _ = full.figure_parts(proposal, figure, fitz.Rect(0, 0, 100, 100), artwork,
                                        {1: self.page}, text, {caption: 'translate', numeral: 'preserve'})
        self.assertEqual(parts[ident]['labels'], [numeral])
        self.assertEqual(parts[ident]['artwork_markings'], ['REMOTE'])
        self.assertIn(caption, parts[ident]['clear_of_text'])

        del proposal['status']
        proposal['parts'][0]['clear_of_text'] = [
            {'id': caption, 'reason': 'The note is above the panel.'},
            {'id': numeral, 'observation': 'Native callout.'},
            {'id': 'p999-v999', 'observation': 'Unbound remark.'}]
        compatible, _, _ = full.figure_parts(proposal, figure, fitz.Rect(0, 0, 100, 100), artwork,
                                               {1: self.page}, text, {caption: 'translate', numeral: 'preserve'})
        self.assertEqual(compatible[ident]['clear_of_text'], {caption: 'The note is above the panel.'})
        text[caption] = {**text[caption], 'box': [5, 70, 20, 80]}
        outside, _, _ = full.figure_parts(proposal, figure, fitz.Rect(0, 0, 100, 100), artwork,
                                            {1: self.page}, text, {caption: 'translate', numeral: 'preserve'})
        self.assertFalse(outside[ident]['clear_of_text'])
        text[caption] = {**text[caption], 'box': [5, 10, 20, 40]}
        proposal['parts'][0]['clear_of_text'] = [{'id': caption}]
        with self.assertRaisesRegex(ValueError, 'захватывает текст'):
            full.figure_parts(proposal, figure, fitz.Rect(0, 0, 100, 100), artwork, {1: self.page},
                              text, {caption: 'translate', numeral: 'preserve'})

    def test_unknown_slots_conflicts_and_incomplete_splits_are_not_ignored(self):
        valid = {'slot': 1, 'ends': [1, 3]}
        for rows, hint in [
            ([{'id': 'p001-f999', 'ends': [1, 3]}], 'split_slot 1'),
            ([{'slot': True, 'ends': [1, 3]}], 'split_slot 1'),
            ([{'slot': 7, 'ends': [1, 3]}], 'split_slot 1'),
            ([{'slot': 1, 'ends': [1, 2]}], 'line_count=3'),
            ([valid, {'slot': 1, 'ends': [2, 3]}], 'два разных разбиения'),
        ]:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, hint):
                self.inventory_reply(rows)


class TelegramEditionTest(IsolatedAsyncioTestCase):
    async def test_scope_searches_all_candidate_windows_when_context_is_small(self):
        profile = VisionProfile(BASE, 'deepseek-flash', 11000, 4500, 8, 1024)
        pages = {}
        for page in range(1, 4):
            pages[page] = {'page': page, 'note': f'Page {page}', 'has_text': True, 'image_count': 0,
                           'fragments': [{'id': f'p{page:03}-f{n:03}', 'text': 'a' * 850,
                                          'box': [0, 0, 50, 30]} for n in range(1, 6)]}
        scanned = {}

        async def ask(_stage, task, packet, validate, *, output=None, **_kwargs):
            profile.reservation(task, packet, 0, output or profile.reply_limit)
            if task == full.ROUTE:
                return validate({'units': [{'pages': [n], 'compare': [p for p in pages if p != n],
                                           'note': 'Equivalent sections'} for n in pages]})
            if task == full.LANGUAGE_MAP:
                return validate({'families': []})
            if task == full.DUPLICATE_CANDIDATES:
                for row in packet['targets']:
                    scanned.setdefault(row['id'], set()).update(candidate['id'] for candidate in packet['candidates'])
                return validate({'matches': []})
            self.assertIn(full.SCOPE, task)
            targets = packet.get('target_ids', [row['id'] for row in packet.get('targets', [])])
            return validate({'decisions': [{'id': key, 'action': 'translate', 'reason': 'Needed'}
                                          for key in targets], 'duplicate_links': []})

        with TemporaryDirectory() as directory:
            root = Path(directory)
            api = SimpleNamespace(profile=profile, ask=ask, checkpoints=root)
            with patch.object(full, 'inventory_pages', AsyncMock(return_value=pages)):
                _, idx, _, decisions, _ = await full.analyze(api, None, {'page_count': 3}, root, None, lambda _: None)
        self.assertEqual(decisions.keys(), idx.keys())
        self.assertEqual(scanned.keys(), idx.keys())
        for keys in scanned.values():
            self.assertEqual(keys, set(idx))

    async def test_figure_crop_is_repaired_without_embedding_duplicate_text(self):
        ident, caption = 'p001-v001', 'p001-f001'
        pages = {1: {'size': [100, 100]}}
        idx = {
            ident: {'id': ident, 'page': 1, 'kind': 'figure', 'text': 'Front panel',
                    'box': [0, 0, 90, 90], 'labels': [caption]},
            caption: {'id': caption, 'page': 1, 'text': 'Duplicate caption', 'box': [0, 70, 80, 80], 'visual': True},
        }

        async def answer(_stage, task, packet, validate, **kwargs):
            self.assertEqual(task, full.FIGURE_CROPS)
            self.assertEqual(packet['text'][0]['action'], 'duplicate')
            self.assertEqual(kwargs['images'], ('original',))
            return await validate({'figures': [{'id': ident, 'box_fraction': [0, 0, .9, .6], 'labels': []}]})

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'page-1.b64').write_text('original', encoding='ascii')
            api = SimpleNamespace(profile=VisionProfile.load(OFFICIAL), ask=answer)
            await full.check_figure_crops(api, pages, idx, {ident: 'preserve', caption: 'duplicate'}, root,
                                          lambda _: None)
        self.assertEqual(idx[ident]['labels'], [])
        self.assertAlmostEqual(idx[ident]['box'][3], 60, places=4)
        self.assertEqual(idx[caption]['text'], 'Duplicate caption')

    async def test_successful_clarification_is_reused_under_original_request(self):
        replies = iter(({'value': 0}, {'value': 1}))

        def respond(_request):
            return httpx.Response(200, json={
                'model': json.loads(_request.content)['model'],
                'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(next(replies))}}],
                'usage': {'prompt_tokens': 50, 'completion_tokens': 20},
            })

        def validate(reply):
            if reply['value'] != 1:
                raise ValueError('Wrong value')
            return reply

        with TemporaryDirectory() as directory:
            profile = VisionProfile.load(OFFICIAL)
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                checkpoints = Path(directory)
                api = FullAPI(profile, 'fake', client, checkpoints)
                await full.clarified(api, 'analysis', 'task', {}, validate, lambda _: None)
                resumed = FullAPI(profile, 'fake', client, checkpoints)
                result = await full.clarified(resumed, 'analysis', 'task', {}, validate, lambda _: None)
                self.assertEqual(result, {'value': 1})
                self.assertEqual(resumed.ledger['requests'], 2)
                self.assertEqual(resumed.stats['analysis']['cached'], 1)

    async def run_fixture(self, outcome, *, shared_gateway=False, enable_footer=False):
        calls, sent, stages = [], [], []
        use_sol = outcome in ('sol_success', 'sol_http_error')
        use_opus = outcome in ('opus_success', 'opus_http_error')
        offer_opus = shared_gateway or use_opus or outcome in ('dual_deepseek', 'cancel')
        offer_sol = use_sol or offer_opus
        sol = VisionProfile.experimental_sol()
        inventory_pngs = {}
        review_caps, scope_caps = [], []
        approved = asyncio.Event()
        finished = asyncio.Event()
        release_status = asyncio.Event()
        source_id, duplicate = 'p001-f001', 'p002-f001'
        with fitz.open() as pdf:
            pdf.new_page().insert_text((55, 65), 'Do not exceed 5 V.')
            pdf.new_page().insert_text((55, 65), '5 V nicht ueberschreiten.')
            original = pdf.tobytes()

        def respond(request):
            body = json.loads(request.content)
            if use_sol:
                self.assertEqual(str(request.url), 'https://www.ai-funpay.ru/v1/chat/completions')
                self.assertEqual(request.headers['Authorization'], 'Bearer fake-shared' if shared_gateway else 'Bearer fake-sol')
                self.assertEqual(body['model'], 'gpt-6-2-sol')
                self.assertGreater(body['max_completion_tokens'], 0)
                self.assertNotIn('max_tokens', body)
                self.assertNotIn('thinking', body)
            elif use_opus:
                self.assertEqual(str(request.url), 'https://www.ai-funpay.ru/v1/chat/completions')
                self.assertEqual(request.headers['Authorization'], 'Bearer fake-shared' if shared_gateway else 'Bearer fake-opus')
                self.assertEqual(body['model'], 'claude-opus-5-5')
                self.assertGreater(body['max_tokens'], 0)
                self.assertNotIn('max_completion_tokens', body)
                self.assertNotIn('thinking', body)
            else:
                self.assertEqual(str(request.url), BASE + '/chat/completions')
                self.assertEqual(request.headers['Authorization'], 'Bearer fake')
                self.assertEqual(body['model'], 'deepseek-flash')
                self.assertEqual(body['thinking'], {'type': 'disabled'})
            self.assertEqual(body['response_format'], {'type': 'json_object'})
            system, user = body['messages']
            task = system['content']
            content = user['content']
            if isinstance(content, list):
                payload = json.loads(content[0]['text'])
                images = content[1:]
                for row in images:
                    self.assertEqual(row['type'], 'image_url')
                    if use_sol or use_opus:
                        self.assertNotIn('detail', row['image_url'])
                    else:
                        self.assertEqual(row['image_url']['detail'], 'original')
                    prefix, encoded = row['image_url']['url'].split(',', 1)
                    self.assertEqual(prefix, 'data:image/png;base64')
                    png_dimensions(encoded)
                images = [row['image_url']['url'].split(',', 1)[1] for row in images]
            else:
                payload, images = json.loads(content), []
            calls.append(task)
            blocker = {'page': 1, 'box': [55, 65, 134, 64], 'nearby_ids': [source_id],
                       'reason': 'Маркировка не читается.'}
            if 'Repair exactly input.target' in task:
                self.assertEqual(outcome, 'geometry')
                self.assertEqual(set(inventory_pngs), {1, 2})
                self.assertEqual(len(images), 5)
                self.assertEqual(payload['target'], 'p001-v001')
                self.assertEqual(payload['invalid_region']['box'], [-500, 5, 40, 20])
                result = {'checks': [{'item': 1, 'status': 'resolved', 'observation': 'Warning in crop.'}],
                          'blockers': [], 'append': [],
                          'edits': [{'id': 'p001-v001', 'patch': {'box_fraction': [-.1, 0, .2, .2]}}]}
            elif full.VISUAL_CLARIFICATION in task:
                review_caps.append(body['max_tokens'])
                self.assertEqual(set(inventory_pngs), {1, 2})
                self.assertEqual([row['page'] for row in payload['document_catalog']], [1, 2])
                tiled = outcome in ('zoom_legacy', 'zoom_missing', 'geometry')
                self.assertEqual(len(images), 5 if tiled else 2)
                self.assertEqual(images[0], inventory_pngs[1])
                self.assertNotEqual(images[1], images[0])
                self.assertEqual(payload['issues'][0]['images'], [2, 3, 4, 5] if tiled else [2])
                if not tiled:
                    self.assertEqual(payload['enlarged_regions'][0]['clip'], [33, 42, 156, 87])
                self.assertIn('Do not exceed 5 V.', str(payload['fragments']))
                result = {'page': 1, 'splits': [], 'extra': [], 'note': 'Warning.',
                          'checks': [{'item': 1, 'status': 'unresolved' if outcome == 'zoom_bad' else 'resolved',
                                      'observation': (blocker['reason'] if outcome == 'zoom_bad'
                                                      else f'В области виден текст {source_id}.')}]}
                if outcome != 'zoom_missing':
                    result['blockers'] = [blocker] if outcome == 'zoom_bad' else []
                if outcome in ('review_length', 'review_filtered') and len(review_caps) == 1:
                    reason = 'length' if outcome == 'review_length' else 'content_filter'
                    return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': reason}],
                        'usage': {'prompt_tokens': 150, 'completion_tokens': 50}})
                if outcome == 'review_length':
                    self.assertEqual(review_caps, [4096, 8192])
                if outcome == 'review_checks':
                    if len(review_caps) == 1:
                        del result['checks']
                    else:
                        self.assertIn('checks', payload['validation_feedback'])
            elif full.REPAIR_SPLITS in task:
                self.assertEqual(set(inventory_pngs), {1, 2})
                self.assertEqual(images, [inventory_pngs[1]])
                self.assertEqual(payload['proposed_splits'], [{'id': 'p001-f999', 'ends': [1, 2]}])
                self.assertIn('ожидается splits: []', payload['validation_feedback'])
                result = {'splits': payload['proposed_splits'] if outcome == 'split_bad' else []}
            elif full.ANALYSIS in task:
                self.assertEqual(len(images), 1)
                inventory_pngs[payload['page']] = images[0]
                result = {'page': payload['page'], 'splits': [], 'extra': [], 'note': 'Warning.', 'blockers': []}
                if payload['page'] == 1 and outcome in (
                        'zoom', 'zoom_bad', 'review_length', 'review_filtered', 'review_checks'):
                    result['blockers'] = [blocker]
                if payload['page'] == 1 and outcome == 'zoom_legacy':
                    result['blockers'] = [blocker['reason']]
                if payload['page'] == 1 and outcome == 'zoom_missing':
                    del result['blockers']
                if payload['page'] == 1 and outcome == 'geometry':
                    result['extra'] = [{'kind': 'text', 'box': [-500, 5, 40, 20], 'text': 'Warning'}]
                if outcome == 'success':
                    del result['splits']
                if payload['page'] == 1 and outcome in ('split_fix', 'split_bad'):
                    self.assertNotIn('validation_feedback', payload)
                    result['splits'] = [{'id': 'p001-f999', 'ends': [1, 2]}]
            elif full.ROUTE in task:
                self.assertEqual([row['page'] for row in payload['pages']], [1, 2])
                result = {'units': ([{'pages': [1], 'compare': [], 'note': 'English warning.'},
                                     {'pages': [2], 'compare': [], 'note': 'Foreign warning.'}]
                                    if outcome == 'scope_anchor' else
                                    [{'pages': [1, 2], 'compare': [], 'note': 'Parallel warning.'}])}
            elif full.LANGUAGE_MAP in task:
                self.assertEqual([row['page'] for row in payload['pages']], [1, 2])
                result = {'families': ([{'topic': 'MIDI', 'english_pages': [1], 'versions': []},
                                       {'topic': 'Safety', 'english_pages': [1],
                                        'versions': [{'language': 'de', 'pages': [2]}]}]
                                       if outcome == 'scope_anchor' else [])}
            elif full.SCOPE in task:
                result = {'decisions': [{'id': source_id, 'action': 'translate', 'reason': 'English'},
                          {'id': duplicate, 'action': 'duplicate', 'reason': 'Same warning', 'equivalent_ids': [source_id]}],
                          'duplicate_links': [{'id': duplicate, 'evidence': 'Same prohibition at 5 V', 'items': []}]}
                if outcome == 'scope_anchor':
                    requested = {row['id'] for row in payload['targets']}
                    if duplicate in requested:
                        self.assertEqual([row['id'] for row in payload['candidates']], [source_id])
                        self.assertIn('English baseline', payload['note'])
                    result = {key: [row for row in records if row['id'] in requested]
                              for key, records in result.items()}
                if outcome == 'scope_length':
                    requested = {row['id'] for row in payload['targets']}
                    scope_caps.append(body['max_tokens'])
                    if len(requested) > 1:
                        return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': 'length'}],
                            'usage': {'prompt_tokens': 150, 'completion_tokens': 50}})
                    result = {key: [row for row in records if row['id'] in requested]
                              for key, records in result.items()}
                if outcome == 'scope_larger':
                    scope_caps.append(body['max_tokens'])
                    if len(scope_caps) == 1:
                        return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': 'length'}],
                            'usage': {'prompt_tokens': 150, 'completion_tokens': 50}})
                if outcome in ('scope_repair', 'scope_bad_ref'):
                    if 'validation_feedback' not in payload:
                        if outcome == 'scope_bad_ref':
                            result['decisions'][0]['equivalent_ids'] = ['unbound']
                            result['decisions'][1]['equivalent_ids'] = ['nonexistent-english']
                        else:
                            result = {'decisions': [result['decisions'][0], result['decisions'][0],
                                                    {'id': 'p999-f001', 'action': 'translate'}],
                                      'duplicate_links': []}
                    else:
                        self.assertEqual([row['id'] for row in payload['targets']], [duplicate])
                        self.assertEqual([row['id'] for row in payload['candidates']], [source_id])
                        result['decisions'] = result['decisions'][1:]
            elif full.PROOF in task:
                self.assertEqual(images, [inventory_pngs[2]])
                result = {'checks': [{'id': duplicate, 'equivalent': True, 'observation': 'Same prohibition at 5 V'}]}
            elif full.LAYOUT in task:
                self.assertEqual([row['id'] for row in payload['fragments']], [source_id])
                result = {'groups': [{'kind': 'warning', 'ids': [source_id], 'new_page': False}]}
            elif full.TRANSLATE in task:
                self.assertEqual([row['id'] for row in payload['blocks']], [source_id])
                self.assertNotIn('ueberschreiten', str(payload))
                result = {'blocks': [{'id': source_id, 'status': 'translated', 'translation': 'Не превышайте 5 В.'}]}
            elif full.COMPARE in task:
                self.assertEqual(len(images), 2)
                pair_data = payload['pair']
                self.assertEqual(images[pair_data['original_image'] - 1], inventory_pngs[1])
                self.assertNotEqual(images[pair_data['result_image'] - 1], images[0])
                if outcome in ('http_error', 'sol_http_error', 'opus_http_error'):
                    return httpx.Response(400, json={'error': 'internal error body'})
                pair = {'id': source_id, 'source_page': 1, 'output_page': 1}
                result = {'checks': [{**pair, 'observation': 'Сверено отрицание и напряжение.'}], 'findings': []}
                if outcome == 'critical':
                    result['findings'].append({**pair, 'severity': 'critical', 'repair': 'none', 'issue': 'Ошибка сверки.'})
            else:
                self.fail('Запущен неизвестный маршрут')
            return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(result)}}],
                                             'usage': {'prompt_tokens': 150, 'completion_tokens': 50}})

        class Upload:
            document = SimpleNamespace(file_id='source', file_name='manual.pdf', mime_type='application/pdf',
                                       file_size=len(original))
            from_user = SimpleNamespace(id=101)
            chat = SimpleNamespace(type='private', id=101)
            caption = 'Страницы: 1'  # The full route must ignore old page-selection captions.

            async def answer(self, text, **kwargs):
                if outcome == 'status_blocked' and kwargs.get('parse_mode') == 'HTML':
                    await release_status.wait()
                if outcome == 'status_lost' and kwargs.get('parse_mode') == 'HTML':
                    raise TimeoutError
                if text.startswith('Файл уже принят.'):
                    self.busy_message = text
                if 'reply_markup' in kwargs:
                    self.keyboard = [row[0].callback_data for row in kwargs['reply_markup'].inline_keyboard]
                    self.callback = self.keyboard[0]
                    self.assertion_text = text
                    self.confirmation_card = SimpleNamespace(edit_reply_markup=AsyncMock())
                    approved.set()
                    return self.confirmation_card
                return SimpleNamespace(edit_reply_markup=AsyncMock())

            async def answer_document(self, file, **kwargs):
                self.output_name = file.filename
                with fitz.open(file.path) as output:
                    sent.append(''.join(page.get_text() for page in output))
                    if enable_footer:
                        links = [link.get('uri') for page in output for link in page.get_links()]
                        self_assert.assertIn('https://example.org/help/', links)
                        self_assert.assertIn('Футер:', kwargs['caption'])

        self_assert = self
        upload = Upload()
        download_attempts = 0

        async def download(_, destination, **_kwargs):
            nonlocal download_attempts
            download_attempts += 1
            if outcome == 'download_retry' and download_attempts == 1:
                destination.write_bytes(original[:16])
                raise TimeoutError
            self.assertFalse(destination.exists())
            destination.write_bytes(original)

        telegram = SimpleNamespace(get_file=AsyncMock(return_value=SimpleNamespace(file_path='stub')),
                                   download_file=AsyncMock(side_effect=download), session=SimpleNamespace(close=AsyncMock()))

        async def publish(progress, status):
            if outcome == 'status_lost':
                self.assertIs(status, upload.confirmation_card)
            while not progress.final:
                progress.changed.clear()
                await progress.changed.wait()
            stages.append((progress.stage, progress.detail))
            finished.set()

        async def poll(dispatcher, *_args, **_kwargs):
            receive = next(handler.callback for handler in dispatcher.message.handlers if handler.callback.__name__ == 'receive')
            approve = dispatcher.callback_query.handlers[0].callback
            if enable_footer:
                handler = next(h.callback for h in dispatcher.message.handlers if h.callback.__name__ == 'set_footer')
                await handler(upload, SimpleNamespace(args='https://example.org/help/ Справка'))
            await receive(upload)
            await asyncio.wait_for(approved.wait(), timeout=5)
            self.assertIn('весь PDF (2 стр.)', upload.assertion_text)
            self.assertEqual(calls, [])
            self.assertEqual(download_attempts, 2 if outcome == 'download_retry' else 1)
            if outcome == 'status_blocked':
                self.assertFalse(release_status.is_set())
                await receive(upload)
                self.assertIn('Жду подтверждения', upload.busy_message)
                release_status.set()
            intruder = SimpleNamespace(data=upload.callback, message=upload, from_user=SimpleNamespace(id=102), answer=AsyncMock())
            await approve(intruder)
            self.assertTrue(intruder.answer.await_args.kwargs['show_alert'])
            actions = ['edition'] + ['sol'] * offer_sol + ['opus'] * offer_opus + ['close']
            self.assertEqual([data.split(':')[1] for data in upload.keyboard], actions)
            self.assertEqual(sol.base_url in upload.assertion_text, offer_sol or offer_opus)
            self.assertEqual('claude-opus-5-5' in upload.assertion_text, offer_opus)
            for unoffered in {'sol', 'opus'} - set(actions):
                forged = SimpleNamespace(data=upload.callback.replace(':edition:', f':{unoffered}:'), message=upload,
                                         from_user=upload.from_user, answer=AsyncMock())
                await approve(forged)
                self.assertTrue(forged.answer.await_args.kwargs['show_alert'])
            action = ('close' if outcome == 'cancel' else 'opus' if use_opus else 'sol' if use_sol else 'edition')
            data = upload.keyboard[actions.index(action)]
            callback = SimpleNamespace(data=data, message=upload, from_user=upload.from_user, answer=AsyncMock())
            await approve(callback)
            await approve(callback)
            self.assertTrue(callback.answer.await_args.kwargs['show_alert'])
            await asyncio.wait_for(finished.wait(), timeout=10)

        with (TemporaryDirectory() as data, patch.dict(os.environ, TELEGRAM_BOT_TOKEN='fake',
                TELEGRAM_ALLOWED_IDS='101,102', TELEGRAM_PROXY_URL='', MANUALBOT_DATA_DIR=data,
                MANUALBOT_VISION_PROFILE='', FUNPAY_API_KEY='fake-shared' if shared_gateway else '',
                SOL_API_KEY='fake-sol' if offer_sol and not shared_gateway else '',
                CLAUDE_OPUS_API_KEY='fake-opus' if offer_opus and not shared_gateway else ''),
              patch.object(bot, 'load_dotenv'), patch.object(bot.ApiSettings, 'load',
                  return_value=OFFICIAL),
              patch.object(bot, 'Bot', return_value=telegram), patch.object(bot, 'Message', Upload),
              patch.object(bot.Progress, 'publish', publish),
              patch.object(bot, 'ProcessPoolExecutor', side_effect=lambda **_: ThreadPoolExecutor(max_workers=1)),
              patch.object(bot.Dispatcher, 'start_polling', poll),
              patch.object(bot.httpx, 'AsyncClient', return_value=httpx.AsyncClient(transport=httpx.MockTransport(respond)))):
            await bot.run()
            reports = list((Path(data) / 'full-editions').rglob('last-run.json'))
            self.assertEqual(len(list((Path(data) / 'full-editions').rglob('budget.json'))), int(outcome != 'cancel'))
            if outcome == 'cancel':
                self.assertEqual(calls, [])
                self.assertFalse(reports)
            else:
                self.assertEqual(len(calls), {'split_fix': 10, 'split_bad': 3,
                                              'zoom': 10, 'zoom_bad': 3, 'zoom_legacy': 10,
                                              'zoom_missing': 10, 'geometry': 4, 'review_length': 11,
                                              'review_filtered': 3, 'review_checks': 11,
                                              'scope_repair': 10, 'scope_bad_ref': 10,
                                              'scope_anchor': 10, 'scope_length': 12,
                                              'scope_larger': 10}.get(outcome, 9), stages)
                self.assertEqual(len(reports), 1)
                self.assertEqual('experimental-sol' in reports[0].parts, use_sol)
                self.assertEqual('experimental-opus' in reports[0].parts, use_opus)
                report = json.loads(reports[0].read_text(encoding='utf-8'))
                if outcome in ('split_bad', 'zoom_bad', 'review_filtered', 'geometry'):
                    self.assertEqual(set(report['by_stage']), {'1. Анализ'})
                    self.assertIn('стр. 1 из 2', report['failure']['message'])
                else:
                    self.assertIn('5. Визуальная проверка', report['by_stage'])
        if outcome in ('success', 'sol_success', 'opus_success', 'dual_deepseek', 'split_fix', 'zoom', 'zoom_legacy', 'zoom_missing',
                        'review_length', 'review_checks', 'scope_repair', 'scope_bad_ref',
                       'scope_anchor', 'scope_length', 'scope_larger', 'status_blocked', 'status_lost', 'download_retry'):
            self.assertEqual(len(sent), 1)
            expected = 'manual_RU_OPUS.pdf' if use_opus else 'manual_RU_SOL.pdf' if use_sol else 'manual_RU.pdf'
            self.assertEqual(upload.output_name, expected)
            self.assertIn('Не превышайте 5 В.', sent[0])
            if outcome == 'scope_length':
                self.assertEqual(scope_caps, [2048, 4096, 2048, 2048])
            if outcome == 'scope_larger':
                self.assertEqual(scope_caps, [2048, 4096])
        else:
            self.assertEqual(sent, [])
            if outcome == 'critical':
                self.assertIn('Ошибка сверки', stages[0][1])
            if outcome in ('http_error', 'sol_http_error', 'opus_http_error'):
                self.assertIn('HTTP 400', stages[0][1])
                self.assertNotIn('internal error body', stages[0][1])
            if outcome == 'zoom_bad':
                self.assertIn('Маркировка не читается', stages[0][1])
            if outcome == 'review_filtered':
                self.assertIn('content_filter', stages[0][1])

    async def test_one_confirmation_runs_all_five_stages(self):
        await self.run_fixture('success')

    async def test_confirmed_edition_adds_configured_footer_after_checks(self):
        await self.run_fixture('success', enable_footer=True)

    async def test_sol_runs_all_five_stages_with_its_own_endpoint_key_and_cache(self):
        await self.run_fixture('sol_success')

    async def test_opus_runs_all_five_stages_with_its_own_key_and_cache(self):
        await self.run_fixture('opus_success')

    async def test_gateway_models_share_one_key(self):
        await self.run_fixture('sol_success', shared_gateway=True)
        await self.run_fixture('opus_success', shared_gateway=True)

    async def test_opus_http_error_does_not_fall_back(self):
        await self.run_fixture('opus_http_error')

    async def test_deepseek_still_works_when_experiments_are_available(self):
        await self.run_fixture('dual_deepseek')

    async def test_sol_http_error_does_not_fall_back_to_deepseek(self):
        await self.run_fixture('sol_http_error')

    async def test_interrupted_download_restarts_before_confirmation(self):
        await self.run_fixture('download_retry')

    async def test_confirmation_card_shows_progress_when_initial_status_is_lost(self):
        await self.run_fixture('status_lost')

    async def test_critical_issue_withholds_pdf(self):
        await self.run_fixture('critical')

    async def test_http_error_in_comparison_never_falls_back_or_retries(self):
        await self.run_fixture('http_error')

    async def test_one_split_clarification_then_all_five_stages(self):
        await self.run_fixture('split_fix')

    async def test_second_bad_split_stops_and_identifies_page(self):
        await self.run_fixture('split_bad')

    async def test_visual_blocker_uses_zoom_and_continues_when_resolved(self):
        await self.run_fixture('zoom')

    async def test_confirmed_visual_blocker_stops_without_sending_a_pdf(self):
        await self.run_fixture('zoom_bad')

    async def test_legacy_visual_blocker_gets_overlapping_page_crops(self):
        await self.run_fixture('zoom_legacy')

    async def test_missing_blockers_require_explicit_visual_confirmation(self):
        await self.run_fixture('zoom_missing')

    async def test_invalid_visual_region_is_deferred_until_all_pages_were_seen(self):
        await self.run_fixture('geometry')

    async def test_visual_reply_cut_off_by_length_retries_with_larger_output(self):
        await self.run_fixture('review_length')

    async def test_missing_visual_checks_get_a_focused_clarification(self):
        await self.run_fixture('review_checks')

    async def test_visual_content_filter_does_not_repeat_the_request(self):
        await self.run_fixture('review_filtered')

    async def test_scope_reasks_only_missing_ids_and_ignores_unbound_proposals(self):
        await self.run_fixture('scope_repair')

    async def test_scope_repairs_only_the_duplicate_with_an_invalid_english_reference(self):
        await self.run_fixture('scope_bad_ref')

    async def test_language_map_links_to_english_even_without_a_routing_lead(self):
        await self.run_fixture('scope_anchor')

    async def test_truncated_scope_reply_splits_targets_and_preserves_candidates(self):
        await self.run_fixture('scope_length')

    async def test_scope_retries_with_larger_cap_before_splitting_targets(self):
        await self.run_fixture('scope_larger')

    async def test_parallel_review_nominates_heading_and_repairs_only_unbound_list_item(self):
        texts = {'en': '(EN) Step 1: Hook-Up', 'en-warning': '(EN) Safety\n1. Disconnect power.',
                 'es': '(ES) Paso 1: Conexión',
                 'fr': '(FR) Sécurité\n1. Débrancher le secteur.'}
        idx = {key: {'id': key, 'page': 1, 'text': text, 'box': [1, 1, 5, 5]} for key, text in texts.items()}
        replies = [
            {'decisions': [{'id': key, 'action': 'duplicate', 'equivalent_ids': [reference],
                            'reason': 'Same meaning'} for key, reference in [('es', 'en'), ('fr', 'en-warning')]]},
            {'decisions': [{'id': 'fr', 'action': 'duplicate', 'equivalent_ids': ['missing'],
                            'items': [{'number': 1, 'english_id': 'en-warning'}]}]},
        ]
        requests = []

        def respond(request):
            body = json.loads(request.content)
            content = body['messages'][1]['content']
            self.assertEqual(content[1]['type'], 'image_url')
            requests.append(json.loads(content[0]['text']))
            return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': 'stop',
                'message': {'content': json.dumps(replies[len(requests) - 1])}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 100}})

        with TemporaryDirectory() as directory, fitz.open() as pdf:
            directory = Path(directory)
            page = pdf.new_page(width=32, height=32)
            (directory / 'page-1.b64').write_text(full.page_image(page), encoding='ascii')
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                for _ in range(2):
                    decisions = {key: {'id': key, 'action': 'translate'} for key in idx}
                    api = FullAPI(VisionProfile.load(OFFICIAL), 'fake', http, directory)
                    links = await full.review_parallel_text(
                        api, '1. Анализ', idx, decisions, {}, directory, lambda _: None, set())
                    self.assertEqual([(row['id'], row['english_ids']) for row in links], [('es', ['en'])])
                    self.assertEqual(decisions['fr']['action'], 'translate')
                    report = json.loads((directory / 'parallel-unresolved.json').read_text(encoding='utf-8'))
                    self.assertEqual(set(report), {'fr'})
            self.assertEqual([row['target_ids'] for row in requests], [['es', 'fr'], ['fr']])

    async def test_delayed_status_does_not_block_confirmation_or_hide_active_stage(self):
        await self.run_fixture('status_blocked')

    async def test_cancel_sends_no_requests(self):
        await self.run_fixture('cancel')

    async def test_visual_comparison_reuses_raw_error_and_repairs_only_its_pair(self):
        check = {'id': 'a', 'source_page': 8, 'output_page': 15, 'observation': 'Compared the cell.'}
        finding = {'id': 'a', 'source_page': 8, 'output_page': 15, 'severity': 'critical',
                   'repair': 'none', 'issue': 'The link points at the wrong line.'}
        responses = [
            {'checks': [check], 'findings': [finding, {**finding, 'repair': 'layout'}]},
            {'checks': [check], 'findings': []},
        ]
        requests = []

        def respond(request):
            body = json.loads(request.content)
            payload = json.loads(body['messages'][-1]['content'][0]['text'])
            requests.append(payload)
            reply = responses[len(requests) - 1]
            return httpx.Response(200, json={'model': body['model'], 'choices': [{'finish_reason': 'stop',
                'message': {'content': json.dumps(reply)}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 100}})

        with TemporaryDirectory() as path, fitz.open() as pdf:
            page = pdf.new_page(width=32, height=32)
            image = full.page_image(page)
            region = {'id': 'a', 'source_page': 8, 'output_page': 15}

            async def render(*_):
                return [{'regions': [{'id': 'a'}]}], (image, image)

            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                for _ in range(2):
                    api = FullAPI(VisionProfile.load(OFFICIAL), 'fake', client, Path(path))
                    findings = await full.compare(api, None, None, [region], None, render, lambda _: None,
                                                  round_number=1)
                    self.assertEqual(findings, [finding])
            self.assertEqual(len(requests), 2)
            self.assertIn('repair', requests[1]['validation_feedback'][0])
            self.assertEqual(requests[1]['previous_reply'], responses[0])


class RenderFullTest(TestCase):
    def test_internal_cross_reference_prints_verified_output_page_number(self):
        with TemporaryDirectory() as directory, fitz.open() as original:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            original.new_page()
            original.new_page()
            original[0].insert_link({'kind': fitz.LINK_GOTO, 'from': fitz.Rect(30, 40, 150, 55),
                                     'page': 1, 'to': fitz.Point(30, 45)})
            original.save(source)
            fragments = {'ref': {'page': 1, 'box': [30, 40, 150, 55], 'text': 'See Setup (p. 2).'},
                         'middle': {'page': 1, 'box': [30, 90, 150, 110], 'text': 'Overview'},
                         'setup': {'page': 2, 'box': [30, 45, 145, 68], 'text': 'Setup'}}
            groups = [{'id': 'start', 'kind': 'body', 'ids': ['ref']},
                      {'id': 'middle', 'kind': 'body', 'ids': ['middle']},
                      {'id': 'target', 'kind': 'heading', 'ids': ['setup']}]
            trial = full.Trial('Manual', 'Setup', groups, [], [], fragments,
                               [[{'fragment_id': key} for key in fragments]])
            regions = render_trial(source, output, trial,
                {'ref': 'См. раздел «Настройка» (стр. 2 оригинала).', 'setup': 'Настройка', 'middle': 'Обзор'},
                {'middle', 'target'}, full=True)
            ref = regions[0]
            self.assertEqual(ref['text'], 'См. раздел «Настройка» (стр. 3).')
            self.assertEqual(ref['internal_link']['output_target']['id'], 'setup')
            with fitz.open(output) as result:
                self.assertEqual(result[0].get_links()[0]['page'], 2)

    def test_display_symbols_survive_translation_validation_and_saved_pdf(self):
        source_text = 'The display shows ♪: 〇.'
        translated = 'На дисплее отображается ♪: 〇.'
        block = {'id': 'a', 'source': source_text}
        with self.assertRaisesRegex(ValueError, 'обозначение дисплея'):
            full.validate_translation({'blocks': [{'id': 'a', 'status': 'translated',
                                                   'translation': translated.replace('〇', '')}]}, [block])
        with TemporaryDirectory() as directory, fitz.open() as original:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            original.new_page()
            original.save(source)
            trial = full.Trial('Manual', 'Display', [{'id': 'g', 'kind': 'body', 'ids': ['a']}], [], [],
                               {'a': {'id': 'a', 'page': 1, 'box': [40, 40, 300, 60], 'text': source_text}},
                               [[{'fragment_id': 'a'}]])
            render_trial(source, output, trial, {'a': translated}, set(), full=True)
            with fitz.open(output) as result:
                self.assertIn(translated, result[0].get_text())

    def test_panel_marking_can_remain_visible_and_get_a_caption(self):
        source = {'id': 'figure', 'page': 1, 'kind': 'figure', 'box': [10, 10, 95, 95], 'labels': []}
        label = {'id': 'label', 'page': 1, 'kind': 'text', 'visual': True,
                 'box': [15, 15, 35, 28], 'text': 'ON'}
        pages = {1: {'size': [120, 120]}}
        actions = {'figure': 'preserve', 'label': 'translate'}
        draft = {'parts': [{'box': [10, 10, 75, 70], 'artwork_ids': ['wide'], 'labels': ['label']}]}
        parts, _, _ = full.figure_parts(draft, source, fitz.Rect(0, 0, 120, 120),
                                       {'wide': {'box': [0, 4, 120, 120]}}, pages, {'label': label}, actions)
        self.assertEqual(parts['figure']['box'], [10, 10, 75, 70])
        groups, _ = full.layout_reply({'groups': [{'kind': 'figure', 'figure_id': 'figure'}]},
                                     {'figure', 'label'}, {**parts, 'label': label}, pages, actions, 1)
        self.assertEqual(groups[0]['figure']['labels'], [])
        self.assertEqual(groups[0]['figure']['translated_labels'], ['label'])
        self.assertEqual(groups[0]['ids'], ['label'])

    def test_literal_symbol_in_translated_labels_keeps_its_scope_decision(self):
        source = {'id': 'figure', 'page': 1, 'kind': 'figure', 'box': [10, 10, 95, 95], 'labels': []}
        text = {
            'power': {'id': 'power', 'page': 1, 'visual': True, 'box': [15, 15, 35, 28], 'text': 'ON'},
            'plus': {'id': 'plus', 'page': 1, 'visual': True, 'box': [45, 15, 53, 23], 'text': '+'},
        }
        draft = {'parts': [{'box': [10, 10, 75, 70], 'translated_labels': ['power', 'plus']}]}
        actions = {'figure': 'preserve', 'power': 'translate', 'plus': 'preserve'}
        parts, _, _ = full.figure_parts(draft, source, fitz.Rect(0, 0, 120, 120), {},
                                       {1: {'size': [120, 120]}}, text, actions)
        self.assertEqual(parts['figure']['labels'], ['plus'])
        self.assertEqual(parts['figure']['translated_labels'], ['power'])

    def test_native_caption_outside_an_explicit_crop_stays_in_its_own_layout_group(self):
        figure = {'id': 'diagram', 'page': 1, 'kind': 'figure', 'box': [10, 10, 60, 55], 'labels': []}
        caption = {'id': 'caption', 'page': 1, 'kind': 'text', 'box': [12, 63, 54, 75], 'text': 'Input connector'}
        pages = {1: {'size': [120, 120]}}
        actions = {'diagram': 'preserve', 'caption': 'preserve'}
        draft = {'parts': [{'box': figure['box'], 'labels': ['caption']}]}
        parts, _, _ = full.figure_parts(draft, figure, fitz.Rect(0, 0, 120, 120), {}, pages,
                                       {'caption': caption}, actions)
        self.assertEqual(parts['diagram']['related_ids'], ['caption'])
        self.assertEqual(parts['diagram']['box'], figure['box'])
        groups, _ = full.layout_reply({'groups': [{'kind': 'figure', 'figure_id': 'diagram'},
                                                  {'kind': 'body', 'ids': ['caption']}]},
                                      set(actions), {**parts, 'caption': caption}, pages, actions, 1)
        self.assertEqual(groups[1]['ids'], ['caption'])
        with self.assertRaisesRegex(ValueError, 'выходят за границы'):
            full.figure_parts(draft, figure, fitz.Rect(0, 0, 120, 120), {}, pages,
                              {'caption': {**caption, 'visual': True}}, actions)

    def test_exact_visual_alias_uses_the_existing_native_translation(self):
        idx = {
            'left': {'page': 1, 'text': '23.3 cm', 'box': [20, 60, 40, 72]},
            'right': {'page': 1, 'text': '9.17"', 'box': [45, 60, 65, 72]},
            'alias': {'page': 1, 'text': '23.3 cm\n9.17"', 'box': [18, 48, 70, 65], 'visual': True},
            'different': {'page': 1, 'text': '23.4 cm 9.17"', 'box': [18, 48, 70, 65], 'visual': True},
            'distant': {'page': 1, 'text': '23.3 cm 9.17"', 'box': [200, 220, 245, 260], 'visual': True},
            'figure': {'page': 1, 'kind': 'figure', 'box': [15, 40, 75, 75],
                       'translated_labels': ['alias', 'different']},
        }
        actions = dict.fromkeys(idx, 'translate')
        self.assertEqual(full.remove_repeated_visual_text(idx, actions), {'alias'})
        self.assertEqual(idx['figure']['translated_labels'], ['different'])
        self.assertTrue({'left', 'right', 'different', 'distant'} <= idx.keys())

    def test_raster_transcription_accepts_typography_but_preserves_words_and_values(self):
        self.assertEqual(full.raster_transcription("RISQUE D'ELECTROCUTION!"),
                         full.raster_transcription('Risque d’électrocution !'))
        self.assertNotEqual(full.raster_transcription('DO NOT OPEN!'), full.raster_transcription('DO OPEN!'))
        self.assertNotEqual(full.raster_transcription('1.0 A'), full.raster_transcription('10 A'))

    def test_source_layout_keeps_verified_labels_and_accounts_for_omitted_blocks(self):
        idx = {
            'chart': {'kind': 'figure', 'page': 1, 'box': [10, 10, 90, 50], 'labels': ['axis']},
            'axis': {'page': 1, 'box': [20, 30, 30, 35], 'text': 'Hz'},
            'note': {'page': 1, 'box': [10, 65, 90, 75], 'text': 'Warning'},
            'omitted': {'page': 1, 'box': [10, 80, 90, 90], 'text': 'Required text'},
        }
        actions = {'chart': 'preserve', 'axis': 'preserve', 'note': 'translate', 'omitted': 'translate'}
        proposal = full.source_layout_groups(set(idx), idx, [{'kind': 'warning', 'ids': ['note', 'unknown']}])
        groups, _ = full.layout_reply({'groups': proposal}, set(idx), idx, {1: {'size': [100, 100]}}, actions, 1)
        self.assertEqual([group['kind'] for group in groups], ['figure', 'warning', 'body'])
        self.assertEqual(groups[0]['figure']['labels'], ['axis'])
        self.assertEqual(groups[2]['ids'], ['omitted'])

    def test_named_link_rectangles_to_the_same_destination_are_joined(self):
        from manualbot.trial_pdf import source_links

        target = SimpleNamespace(transformation_matrix=fitz.Matrix(1, 0, 0, -1, 0, 120))
        links = [{'kind': fitz.LINK_NAMED, 'nameddest': 'details', 'from': fitz.Rect(x, 5, x + 10, 13)}
                 for x in (1, 11)]
        origin = SimpleNamespace(rotation=0, get_links=lambda: links)

        class Document(tuple):
            def resolve_names(self):
                return {'details': {'page': 1, 'to': (20, 100)}}

        trial = SimpleNamespace(pages=[1], groups=[{'ids': ['ref']}],
                                fragments={'ref': {'page': 1, 'box': [0, 0, 30, 20]}})
        internal = {}
        source_links(Document((origin, target)), trial, internal=internal)
        self.assertEqual(internal, {'ref': (2, fitz.Point(20, 20))})

    def test_repaginated_link_exposes_both_destinations_to_visual_review(self):
        from manualbot.trial_pdf import connect_internal, visual_pairs

        with TemporaryDirectory() as directory, fitz.open() as src, fitz.open() as target:
            source_file, output_file = (Path(directory) / name for name in ('src.pdf', 'out.pdf'))
            for _ in range(2):
                src.new_page()
            for _ in range(3):
                target.new_page()
            src.save(source_file)
            fragments = {'ref': {'page': 1, 'box': [30, 40, 150, 55], 'text': 'See Setup'},
                         'destination': {'page': 2, 'box': [30, 45, 145, 68], 'text': 'Setup'}}
            trial = SimpleNamespace(fragments=fragments, duplicates=[])
            origin = {'id': 'ref', 'kind': 'body', 'source_page': 1, 'output_page': 1, 'box': [45, 60, 210, 76]}
            dest = {'id': 'destination', 'kind': 'heading', 'source_page': 2, 'output_page': 3,
                    'box': [45, 75, 200, 91], 'text': 'Настройка'}
            connect_internal(target, trial, [origin, dest], {'ref': (2, fitz.Point(30, 45))})
            target.save(output_file)
            manifest, _ = visual_pairs(source_file, output_file, [origin], trial, crop=True)
            evidence = manifest[0]['regions'][0]['internal_link']
            self.assertEqual(evidence['source_destination']['page'], 2)
            self.assertEqual(evidence['verified_destination']['page'], 3)
            self.assertEqual(evidence['verified_destination']['text'], 'Настройка')
            self.assertEqual(manifest[0]['original_image_clip'], [20, 30, 160, 65])
            with fitz.open(output_file) as reopened:
                self.assertEqual(reopened[0].get_links()[0]['page'], 2)

    def test_single_graphic_review_does_not_require_an_echoed_id(self):
        target = {'id': 'p010-v001', 'page': 10, 'kind': 'text', 'visual': True,
                  'box': [2, 8, 100, 80], 'text': 'Diagram: input to output'}
        page = {'size': [180, 140]}
        idx = {target['id']: target}
        decisions = {target['id']: {'action': 'translate'}}
        answer = {'kind': 'new_figure', 'observation': 'The diagram is visible in this crop.',
                  'description': 'Input to output wiring', 'box': [3, 10, 115, 90]}
        entries, _ = full.graphic_review_reply(answer, target, page, idx, decisions)
        self.assertEqual(entries[target['id']]['kind'], 'figure')
        with self.assertRaisesRegex(ValueError, 'чужого ID p010-v002'):
            full.graphic_review_reply({**answer, 'id': 'p010-v002'}, target, page, idx, decisions)

    def test_missing_figure_reference_requires_a_crop_or_a_real_candidate(self):
        target = {'id': 'target', 'page': 1, 'kind': 'text', 'visual': True,
                  'box': [20, 20, 90, 80], 'text': 'Diagram: power'}
        regions = {'r1': [10, 10, 110, 95]}
        page = {'size': [140, 110]}
        idx = {'target': target}
        decisions = {'target': {'action': 'translate'}}
        invalid = {'kind': 'existing_figure', 'figure_id': 'target', 'observation': 'The wiring diagram is visible.'}
        with self.assertRaisesRegex(ValueError, 'На этой странице нет учтённых схем'):
            full.graphic_review_reply(invalid, target, page, idx, decisions, source_regions=regions)
        answer = {**invalid, 'source_region': 'r1', 'description': 'The full wiring diagram'}
        entries, _ = full.graphic_review_reply(answer, target, page, idx, decisions, source_regions=regions)
        self.assertEqual(entries['target']['box'], regions['r1'])
        self.assertEqual(entries['target']['kind'], 'figure')
        idx['other'] = {**entries['target'], 'id': 'other'}
        decisions['other'] = {'action': 'preserve'}
        retained, _ = full.graphic_review_reply({**invalid, 'figure_id': 'other'}, target, page, idx, decisions,
                                               existing_figures={'other': regions['r1']})
        self.assertEqual(retained, {})
        idx['other']['page'] = 2
        with self.assertRaisesRegex(ValueError, 'нельзя использовать схему other'):
            full.graphic_review_reply({**invalid, 'figure_id': 'other'}, target, page, idx, decisions,
                                      existing_figures={'other': regions['r1']})

    def test_diagram_allows_a_separate_callout_and_explicit_clearance_of_an_overlapping_text_box(self):
        target = {'id': 'target', 'page': 1, 'kind': 'text', 'visual': True,
                  'box': [20, 20, 90, 80], 'text': 'Diagram: power'}
        tabs = {'id': 'tabs', 'page': 1, 'kind': 'text', 'visual': True,
                'box': [95, 20, 135, 70], 'text': 'EN FR'}
        page = {'size': [140, 110]}
        idx = {'target': target, 'tabs': tabs}
        decisions = {'target': {'action': 'translate'}, 'tabs': {'action': 'preserve'}}
        answer = {'kind': 'new_figure', 'description': 'Power diagram', 'observation': 'The artwork is visible.',
                  'source_region': 'r1', 'clear_of_text': [{'id': 'tabs', 'observation': 'All tabs are outside the crop.'}],
                  'overlay_labels': [{'box': [97, 30, 104, 35], 'marker_box': [97, 38, 119, 51],
                                      'text': 'On', 'background': 'white'}]}
        entries, _ = full.graphic_review_reply(answer, target, page, idx, decisions,
                                              source_regions={'r1': [10, 10, 120, 95]})
        figure = entries['target']
        self.assertEqual(figure['overlays'][0]['marker_box'], [97, 38, 119, 51])
        self.assertEqual(set(figure['clear_of_text']), {'tabs'})
        with fitz.open() as doc:
            page = doc.new_page(width=140, height=110)
            page.draw_rect((20, 20, 42, 50), fill=(0, 0, 0))
            preview = full.figure_pixmap(doc, 1, fitz.Rect(figure['box']), [], overlays=figure['overlays'], scale=1)
            self.assertFalse(preview.is_unicolor)

    def test_diagram_ignores_surrounding_native_text_and_maps_crop_local_labels(self):
        target = {'id': 'target', 'page': 1, 'kind': 'text', 'visual': True,
                  'box': [30, 30, 100, 80], 'text': 'Diagram: power'}
        header = {'id': 'header', 'page': 1, 'box': [5, 4, 80, 12], 'text': 'Page 10'}
        page = {'size': [150, 130]}
        idx = {'target': target, 'header': header}
        decisions = {'target': {'action': 'translate'}, 'header': {'action': 'preserve'}}
        answer = {'kind': 'new_figure', 'description': 'Power diagram', 'observation': 'The artwork is visible.',
                  'source_region': 'r1', 'labels': ['header'],
                  'clear_of_text': [{'id': 'header', 'observation': 'The running header is above.'}],
                  'overlay_labels': [{'crop_fraction': [.25, .25, .55, .5], 'text': 'On', 'background': 'white'}]}
        entries, _ = full.graphic_review_reply(answer, target, page, idx, decisions,
                                              source_regions={'r1': [20, 20, 120, 100]},
                                              reference_box=fitz.Rect(20, 20, 120, 100))
        self.assertEqual(entries['target']['labels'], [])
        self.assertNotIn('clear_of_text', entries['target'])
        self.assertNotIn('header', entries)
        self.assertEqual(entries['target.label1']['box'], [45.0, 40.0, 75.0, 60.0])

    def test_visual_check_bindings_reject_repeated_and_unknown_ids(self):
        check = {'id': 'a', 'equivalent': True, 'observation': 'Same numbered instruction.'}
        self.assertEqual(full.proof_reply({'checks': [check]}, {'a'}), [check])
        with self.assertRaisesRegex(ValueError, 'чужие привязки'):
            full.proof_reply({'checks': [check, {**check, 'id': 'foreign'}]}, {'a'})
        with self.assertRaisesRegex(ValueError, 'Повторная привязка для a'):
            full.proof_reply({'checks': [check, check]}, {'a'})
        with self.assertRaisesRegex(ValueError, 'Повторная привязка для a'):
            full.proof_reply({'checks': [check, {**check, 'equivalent': False}]}, {'a'})
        finding = {'id': 'a', 'severity': 'critical', 'repair': 'translation', 'issue': 'Missing instruction.'}
        actual = full.comparison_reply({'checks': [check], 'findings': [finding]}, {('a', 10, 4)})
        self.assertEqual(actual, [{**finding, 'source_page': 10, 'output_page': 4}])
        with self.assertRaisesRegex(ValueError, 'обязательных привязок'):
            full.comparison_reply({'checks': [{**check, 'source_page': 4}], 'findings': []}, {('a', 10, 4)})

    def test_table_uses_cell_bindings_and_still_requires_all_source_ids(self):
        idx = {'a': {'page': 1}, 'b': {'page': 1}}
        row = {'kind': 'table', 'ids': ['b', 'a', 'unrelated-echo'], 'rows': [['a', 'b']]}
        groups, _ = full.layout_reply({'groups': [row, row]}, set(idx), idx, {}, {}, 1)
        self.assertEqual(groups[0]['ids'], ['a', 'b'])
        self.assertEqual(len(groups), 1)
        with self.assertRaisesRegex(ValueError, 'пропустил.*b'):
            full.layout_reply({'groups': [{**row, 'rows': [['a', None]]}]}, set(idx), idx, {}, {}, 1)

    def test_parallel_heading_review_only_nominates_retained_foreign_fragments(self):
        idx = {key: {'page': 1, 'text': text} for key, text in
               [('en', '(EN) Step 1: Power'), ('de', '(DE) Schritt 1: Strom'),
                ('fr', '[FR] Étape 1 : Alimentation'), ('ordinary', 'Step 2: Configure')]}
        decisions = {key: {'action': 'translate'} for key in idx}
        decisions['de']['action'] = 'duplicate'
        self.assertEqual(list(full.parallel_text_candidates(idx, decisions)), [(1, {'fr'}, {'en'})])
        self.assertEqual(list(full.parallel_text_candidates(idx, decisions, {'fr'})), [])

    def test_bilingual_native_caption_stays_in_scope_until_duplicate_is_proved(self):
        english, italian = 'p001-f001.s2', 'p001-f001.s1'
        idx = {english: {'page': 1, 'kind': 'text', 'text': 'INPUT\nJack (balanced)'},
               italian: {'page': 1, 'kind': 'text', 'text': 'INPUT (ingresso)\nJack (bilanciato)'}}
        decisions = {english: {'action': 'preserve', 'reason': 'Already English text.'},
                     italian: {'action': 'translate', 'reason': 'Italian connector caption.'}}
        self.assertEqual(full.untagged_parallel_text(idx, decisions, set()), [(1, {italian}, {english})])
        self.assertEqual([decisions[key]['action'] for key in (english, italian)], ['translate', 'translate'])

    def test_recovered_figure_replaces_description_and_places_translated_legend(self):
        target = {'id': 'v', 'page': 1, 'kind': 'text', 'visual': True,
                  'box': [2, 8, 100, 80], 'text': 'Diagram: input to output'}
        pages = {1: {'size': [180, 140]}}
        plan = {'checks': [{'id': 'v', 'kind': 'new_figure', 'description': 'Input to output',
                           'observation': 'The source has a signal path and a baked-in label',
                           'box': [3, 10, 115, 80], 'labels': [], 'markings': [],
                           'overlay_labels': [{'box': [70, 25, 110, 42], 'text': 'Output',
                                               'background': 'white'}]}]}
        entries, _ = full.graphic_review_reply(plan, target, pages[1], {'v': target},
                                              {'v': {'action': 'translate'}})
        actions = {'v': 'preserve', 'v.label1': 'translate'}
        proposal = {'groups': [{'kind': 'body', 'ids': ['v.label1']}, {'kind': 'figure', 'figure_id': 'v'}]}
        groups, _ = full.layout_reply(proposal, set(entries), entries, pages, actions, 1)
        self.assertEqual(groups[0]['ids'], ['v.label1'])
        self.assertEqual(len(groups), 1)
        self.assertEqual(full.needed_blocks(groups, entries, {k: {'action': v} for k, v in actions.items()})[0]['source'],
                         'Output')
        with fitz.open() as doc:
            page = doc.new_page(width=180, height=140)
            page.draw_line((15, 60), (95, 60), color=(0, 0, 0), width=2)
            before = page.get_pixmap()
            prepared = full.figure_pixmap(doc, 1, fitz.Rect(entries['v']['box']), [],
                                          overlays=groups[0]['figure']['overlays'], scale=1)
            self.assertEqual(prepared.pixel(40, 50), before.pixel(43, 60))
            self.assertEqual(page.get_text(), '')
        plan['checks'][0]['overlay_labels'].append({'box': [80, 26, 101, 40], 'text': 'Duplicate mask',
                                                   'background': 'white'})
        with self.assertRaisesRegex(ValueError, 'отдельная область'):
            full.graphic_review_reply(plan, target, pages[1], {'v': target}, {'v': {'action': 'translate'}})

    def test_duplicate_table_ids_are_recovered_only_from_exact_native_cells(self):
        idx = {
            'a': {'id': 'a', 'page': 1, 'box': [2, 12, 16, 18]},
            'b': {'id': 'b', 'page': 1, 'box': [26, 12, 36, 18]},
        }
        grids = {1: [[[[0, 10, 20, 20], [20, 10, 40, 20]]]]}
        reply = {'groups': [{'kind': 'table', 'rows': [['a', 'b'], ['a', None]]}]}
        groups, _ = full.layout_reply(reply, set(idx), idx, {1: {'size': [100, 100]}}, {}, 1,
                                     native_grids=grids)
        self.assertEqual(groups[0]['rows'], [[['a'], ['b']]])
        idx['a']['box'] = [2, 12, 25, 18]
        with self.assertRaisesRegex(ValueError, 'с исходными ячейками'):
            full.layout_reply(reply, set(idx), idx, {1: {'size': [100, 100]}}, {}, 1, native_grids=grids)

    def test_warning_with_figure_keeps_their_order_and_style(self):
        idx = {'a': {'page': 1, 'box': [50, 10, 80, 20]}, 'b': {'page': 1, 'box': [45, 25, 85, 35]},
               'f': {'page': 1, 'box': [10, 10, 35, 35], 'kind': 'figure', 'labels': []}}
        reply = {'groups': [{'kind': 'warning', 'ids': ['a', 'f', 'b'], 'new_page': True}]}
        groups, breaks = full.layout_reply(reply, set(idx), idx, {1: {'size': [100, 100]}}, {}, 1)
        self.assertEqual([group['kind'] for group in groups], ['warning', 'figure', 'warning'])
        self.assertEqual([group['ids'] for group in groups], [['a'], [], ['b']])
        self.assertEqual(breaks, {groups[0]['id']})
    def test_table_line_ids_can_replace_only_the_entire_source_block(self):
        idx = {'a': {'id': 'a', 'page': 1, 'text': '1\nON', 'box': [2, 2, 40, 8]}}
        native = {'a': {'source_lines': [{'text': '1', 'box': [2, 2, 8, 8]},
                                          {'text': 'ON', 'box': [30, 2, 40, 8]}]}}
        grids = {1: [[[[0, 0, 20, 10], [20, 0, 50, 10]]]]}
        options = full.layout_line_fragments(set(idx), idx, native, grids)
        self.assertEqual([row['id'] for row in options['a']], ['a.l1', 'a.l2'])
        complete = {'groups': [{'kind': 'table', 'rows': [['a.l1', 'a.l2']]}]}
        self.assertEqual(full.chosen_layout_lines(complete, options), options)
        with self.assertRaisesRegex(ValueError, 'все исходные строки'):
            full.chosen_layout_lines({'groups': [{'kind': 'body', 'ids': ['a.l1']}]}, options)
        with self.assertRaisesRegex(ValueError, 'все исходные строки'):
            full.chosen_layout_lines({'groups': [*complete['groups'], {'kind': 'body', 'ids': ['a']}]}, options)

    def test_layout_normalizes_figure_ids_and_table_order_without_dropping_content(self):
        figure, label, caption, first, second = 'f', 'label', 'caption', 'a', 'b'
        idx = {
            figure: {'id': figure, 'page': 1, 'kind': 'figure', 'box': [10, 10, 35, 45], 'labels': [label]},
            label: {'page': 1, 'box': [12, 12, 16, 20], 'text': '(1)'},
            caption: {'page': 1, 'box': [40, 50, 90, 60], 'text': 'Panel'},
            first: {'page': 1, 'box': [0, 70, 45, 80], 'text': 'First'},
            second: {'page': 1, 'box': [50, 70, 90, 80], 'text': 'Second'},
        }
        actions = {key: 'preserve' if key in {figure, label} else 'translate' for key in idx}
        pages = {1: {'size': [100, 100]}}
        plan = {'groups': [{'kind': 'diagram', 'ids': [figure, caption, label]},
                           {'kind': 'table', 'rows': [[first, second]], 'new_page': True}]}
        groups, breaks = full.layout_reply(plan, set(idx), idx, pages, actions, 1)
        self.assertEqual(groups[0]['ids'], [caption])
        self.assertEqual(groups[0]['figure']['labels'], [label])
        self.assertEqual(groups[1]['ids'], [first, second])
        self.assertEqual(breaks, {groups[1]['id']})

        with self.assertRaisesRegex(ValueError, 'пропустил.*b'):
            full.layout_reply({'groups': plan['groups'][:1] + [{'kind': 'body', 'ids': [first]}]},
                              set(idx), idx, pages, actions, 1)

    def test_figure_separates_native_text_and_keeps_vector_art(self):
        from manualbot.trial_pdf import figure_pixmap

        with fitz.open() as doc:
            page = doc.new_page(width=140, height=100)
            page.draw_rect(fitz.Rect(2, 2, 135, 90), color=(1, 0, 0), width=2)
            page.insert_text((12, 24), 'KEEP')
            page.insert_text((12, 48), 'REMOVE')
            area = fitz.Rect(0, 0, 135, 92)
            pix = figure_pixmap(doc, 1, area, [page.search_for('KEEP')[0]], scale=1)
            self.assertEqual(pix.pixel(2, 60), (255, 0, 0))
            self.assertTrue(all(pix.pixel(x, y) == (255, 255, 255)
                                for x in range(10, 76) for y in range(36, 53)))
            self.assertTrue(any(pix.pixel(x, y) != (255, 255, 255)
                                for x in range(10, 52) for y in range(15, 26)))
            self.assertIn('REMOVE', page.get_text())

    def test_internal_link_follows_reordered_target(self):
        from manualbot.document_plan import collect
        from manualbot.trial_pdf import render_trial
        from manualbot.trial_plan import Trial, fragment_index

        with TemporaryDirectory() as data:
            source, output = Path(data) / 'source.pdf', Path(data) / 'out.pdf'
            with fitz.open() as doc:
                doc.new_page().insert_text((55, 65), 'Reference')
                doc.new_page().insert_text((55, 95), 'Target')
                rect = doc[0].search_for('Reference')[0]
                doc[0].insert_link({'kind': fitz.LINK_GOTO, 'from': rect, 'page': 1, 'to': fitz.Point(55, 95)})
                doc.save(source)
            packet, _ = collect(source, 'all', trial=True, structured=True)
            index = fragment_index(packet)
            keys = ['p002-f001', 'p001-f001']
            groups = [{'id': k, 'kind': 'body', 'ids': [k]} for k in keys]
            trial = Trial('Test', 'All', groups, [], [], index, [])
            render_trial(source, output, trial, {}, {keys[1]}, full=True)
            with fitz.open(output) as doc:
                self.assertEqual(doc[1].get_links()[0]['page'], 0)

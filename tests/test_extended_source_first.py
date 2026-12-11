import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import httpx
import pymupdf as fitz

from manualbot.bot import copy_local_download
from manualbot.document_plan import collect
from manualbot.full_api import FullAPI, SourceFirstTransport, VisionProfile, ReplyError
from manualbot.language import concerns
from manualbot.native_inventory import (cover_series_brand, effect_table_headers, manufacturer_credit,
                                        panel_model_names, review_artwork, source_objects, validate_review_batch)
from manualbot.source_duplicates import plan_duplicates


class AnalysisEvidenceTest(TestCase):
    def test_effect_table_headers_require_common_artwork_and_neighbors(self):
        fragments = {str(i): {'text': value, 'box': [40 + i * 22, 50, 59 + i * 22, 60],
                              'artwork_ids': ['table']} for i, value in enumerate(
                              ('N.', 'Effect', 'PROGRAM', 'Min.\nValue', 'Max.\nValue', 'TAP'))}
        decisions = {key: {'action': 'translate'} for key in fragments}
        effect_table_headers(fragments, decisions)
        self.assertEqual(fragments['0']['localized_table_symbol'], '№')
        self.assertEqual(decisions['5']['action'], 'preserve')
        fragments['5']['artwork_ids'] = ['unrelated']
        decisions['5']['action'] = 'translate'
        effect_table_headers(fragments, decisions)
        self.assertEqual(decisions['5']['action'], 'translate')

    def test_batch_keeps_only_valid_bound_rows_for_addressed_retry(self):
        parts = [({'id': name}, '', name * 32) for name in ('a', 'b')]
        records = [{'id': name, 'image': i, 'crop_ref': name * 20, 'kind': kind,
                    'regions': [], 'observation': 'Visible region checked.'}
                   for i, (name, kind) in enumerate((('a', 'image'), ('b', 'unknown kind')), 1)]
        valid, errors = validate_review_batch({'reviews': records}, parts, {}, partial=True)
        self.assertEqual(list(valid), ['a'])
        self.assertEqual(list(errors), ['b'])
        records[1]['image'] = 1
        valid, errors = validate_review_batch({'reviews': records}, parts, {}, partial=True)
        self.assertEqual(list(valid), ['a'])
        self.assertIn('другому изображению', errors['b'])
        with self.assertRaises(ReplyError):
            validate_review_batch({'reviews': records}, parts, {})

    def test_cover_brand_requires_matching_series_heading(self):
        page = fitz.Rect(0, 0, 420, 596)
        box = fitz.Rect(89, 101, 331, 157)
        rows = [{'text': 'Series', 'box': [154, 149, 266, 205]}]
        self.assertTrue(cover_series_brand('AlcheMix Pro', box, rows, page, 45))
        self.assertFalse(cover_series_brand('AlcheMix Pro', box, [], page, 45))

    def test_exact_model_names_are_bound_to_matching_panel_headings(self):
        front = {'text': 'DEBUT BASS 15 & 25 Front Panel'}
        rear = {'text': 'DEBUT BASS 15 & 25 Rear Panel'}
        self.assertEqual(panel_model_names([front, rear]), {'DEBUT BASS 15', 'DEBUT BASS 25'})
        self.assertEqual(panel_model_names([front]), set())
        self.assertEqual(panel_model_names([front, {'text': 'DEBUT BASS 15 & 30 Rear Panel'}]), set())

    def test_fraction_cannot_disappear_from_translated_safety_limit(self):
        self.assertTrue(concerns('¼ or less', 'Или менее', ()))
        self.assertTrue(concerns('1½ hours', '1 час', ()))
        self.assertEqual(concerns('¼ or less', '0,25 или менее', ()), [])
        self.assertEqual(concerns('1½ hours', '1,5 часа', ()), [])

    def test_warning_preposition_does_not_count_as_switch_marking(self):
        self.assertEqual(concerns('OBJECTS SHOULD NOT BE PLACED ON\nTHIS APPARATUS.',
                                  'НЕ СТАВЬТЕ ПРЕДМЕТЫ НА ЭТОТ АППАРАТ.', ()), [])
        self.assertTrue(concerns('Turn the unit OFF, then ON.', 'Переведите устройство в ON, затем в OFF.', ()))

    def test_company_credit_requires_aligned_intro_and_legal_name(self):
        credit = fitz.Rect(738, 581, 806, 587)
        intro = {'text': 'Designed and Engineered by', 'box': [732, 574, 806, 580]}
        legal = {'text': 'Blackstar Amplification Ltd, Beckett House', 'box': [28, 518, 392, 529]}
        self.assertTrue(manufacturer_credit('Blackstar Amplification UK', credit, [intro, legal]))
        self.assertFalse(manufacturer_credit('Blackstar Amplification UK', credit, [legal]))
        self.assertFalse(manufacturer_credit('Blackstar Amplification UK', credit, [intro]))
        self.assertFalse(manufacturer_credit('Blackstar Amplification UK', credit + (0, 15, 0, 15), [intro, legal]))

    def test_heading_inside_colored_frame_still_translates(self):
        with TemporaryDirectory() as work, fitz.open() as pdf:
            path = Path(work) / 'source.pdf'
            page = pdf.new_page()
            page.draw_rect((25, 30, 180, 90), fill=(.8, .8, .8))
            page.insert_text((32, 60), 'POWER', fontsize=13)
            page.insert_text((32, 115), 'Read the instructions.', fontsize=12)
            pdf.save(path)
            inventory, _ = collect(path, 'all', trial=True, structured=True)
            _, fragments, _, decisions = source_objects(path, inventory)
            self.assertEqual({row['text']: decisions[key]['action'] for key, row in fragments.items()},
                             {'POWER': 'translate', 'Read the instructions.': 'translate'})

    def test_raster_evidence_rejects_warning_disguise_and_overlaps(self):
        artwork = {'box': [10, 10, 110, 110], 'native_ids': []}
        base = {'id': 'r1', 'kind': 'embedded_text', 'observation': 'Visible screenshot.'}
        region = {'role': 'marking', 'text': 'Danger: 48 V', 'box': [.1, .1, .6, .3]}
        with self.assertRaises(ReplyError):
            review_artwork({**base, 'regions': [region]}, 'r1', artwork=artwork, fragments={})
        region = {**region, 'role': 'warning'}
        self.assertEqual(review_artwork({**base, 'regions': [region]}, 'r1',
                                        artwork=artwork, fragments={})['regions'][0]['box'], [20, 20, 70, 40])
        with self.assertRaisesRegex(ReplyError, 'накладывается'):
            review_artwork({**base, 'regions': [region, region]}, 'r1', artwork=artwork, fragments={})
        for role in ('interface', 'diagram', 'table', 'prose'):
            region = {**region, 'role': role, 'text': 'Choose channel 2.'}
            result = review_artwork({**base, 'regions': [region]}, 'r1', artwork=artwork, fragments={})
            self.assertEqual(result['regions'][0]['role'], role)

    def test_mismatched_unit_keeps_both_fragments_even_with_review(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'duplicates.json'
            inventory = {'pages': [{'page': 1}, {'page': 2}]}
            source = {'a': {'page': 1, 'text': 'Set 48 V.'}, 'b': {'page': 2, 'text': 'Régler sur 48 A.'}}
            decisions = {key: {'action': 'translate'} for key in source}
            row = {'id': 'b', 'text': source['b']['text'], 'reference': 'a', 'reference_text': source['a']['text'],
                   'verified': True, 'evidence': 'Previously reviewed.'}
            path.write_text(json.dumps({'source_sha256': 'signature', 'links': [row]}), encoding='utf-8')
            self.assertEqual(plan_duplicates(path, 'different', source, decisions, inventory), [])
            with self.assertRaisesRegex(ReplyError, 'параметры|параметра|Параметры'):
                plan_duplicates(path, 'signature', source, decisions, inventory)
            self.assertEqual(decisions, {'a': {'action': 'translate'}, 'b': {'action': 'translate'}})

    def test_local_copy_rejects_short_or_oversized_download_without_publication(self):
        with TemporaryDirectory() as work:
            src, dst = Path(work) / 'download.pdf', Path(work) / 'job.pdf'
            src.write_bytes(b'PDF')
            for size in (2, 4):
                with self.assertRaises(ValueError):
                    copy_local_download(str(src), dst, size)
                self.assertFalse(dst.exists())
                self.assertFalse(dst.with_suffix('.partial').exists())
            copy_local_download(str(src), dst, 3)
            self.assertEqual(dst.read_bytes(), src.read_bytes())


class RecoveryTest(IsolatedAsyncioTestCase):
    async def test_timeout_retries_consume_package_and_trip_durable_circuit(self):
        roles = VisionProfile.experimental_v2()
        profile = roles['vision']
        with TemporaryDirectory() as work:
            path = Path(work)
            budget = path / 'package.json'
            http = AsyncMock()
            http.post.side_effect = httpx.ReadTimeout('timeout')
            guard = SourceFirstTransport(budget, budget=1000, maximum_charge=25)
            api = FullAPI(profile, '', http, path / 'job', role_profiles=roles, source_first=True, transport=guard)
            with patch('manualbot.full_api.sleep', new_callable=AsyncMock) as wait:
                with self.assertRaisesRegex(ValueError, '3 попытки'):
                    await api.ask('analysis', 'task', {'id': 'a'}, self.fail, role='vision')
            self.assertEqual(http.post.await_count, 3)
            self.assertEqual(wait.await_count, 2)
            self.assertEqual(json.loads(budget.read_text(encoding='utf-8'))['reserved_units'], 75)
            reopened = FullAPI(profile, '', http, path / 'job', role_profiles=roles, source_first=True,
                               transport=SourceFirstTransport(budget, budget=1000, maximum_charge=25))
            self.assertEqual(reopened.ledger['requests'], 3)
            with self.assertRaisesRegex(ValueError, 'временно отключён'):
                await reopened.ask('translation', 'task', {'id': 'b'}, self.fail, role='translation')
            self.assertEqual(http.post.await_count, 3)

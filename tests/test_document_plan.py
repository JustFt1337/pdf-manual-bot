import base64
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

import httpx
import pymupdf as fitz

from manualbot.__main__ import main
from manualbot.document_plan import SCOPE_PROMPT, collect, validate_scope
from manualbot.settings import ApiSettings
from manualbot.translation import ApiError, Translator


def fixture(path):
    with fitz.open() as doc:
        for text in ('Do not touch the plug.', 'Ne touchez pas la fiche.'):
            page = doc.new_page(width=360, height=280)
            page.insert_text((40, 60), text)
        doc.new_page(width=360, height=280)
        doc.save(path)


def decisions():
    return {'decisions': [
        {'id': 'p002-f001', 'action': 'duplicate', 'reason': 'Дубль.', 'equivalent_ids': ['p001-f001']},
        {'id': 'p001-f001', 'action': 'translate', 'reason': 'Английский оригинал.'},
    ]}


class DocumentPlanTest(TestCase):
    def test_model_spacing_uses_confirmed_pdf_trace_without_changing_source_ids(self):
        from manualbot.document_plan import has_mapped_spaces, scope_model_packet

        origin, box = (10, 20), (10, 12, 12, 22)
        page = Mock()
        span = {'font': 'Test', 'chars': [{'c': '\x07', 'origin': origin, 'bbox': box}]}
        page.get_text.return_value = {'blocks': [{'lines': [{'spans': [span]}]}]}
        packet = {'pages': [{'page': 1, 'fragments': [{'id': 'p001-f001', 'text': 'Step\x07three'}]}]}
        page.get_texttrace.return_value = [{'font': 'Test', 'chars': [(32, 1, origin, box)]}]
        self.assertTrue(has_mapped_spaces(page))
        packet['space_alias_pages'] = [1]
        self.assertEqual(scope_model_packet(packet)['pages'][0]['fragments'],
                         [{'id': 'p001-f001', 'text': 'Step three'}])
        self.assertEqual(packet['pages'][0]['fragments'][0]['text'], 'Step\x07three')
        page.get_texttrace.return_value[0]['chars'].append((ord('!'), 5, origin, box))
        self.assertFalse(has_mapped_spaces(page))

    def test_translate_plan_accepts_structured_telegram_inventory(self):
        from manualbot.scoped_translation import approved_scope, source_signature

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            with fitz.open() as doc:
                doc.new_page().insert_text((40, 60), 'Keep dry.\nTrocken halten.')
                doc.save(source)
            packet, _ = collect(source, '1', trial=True, structured=True)
            fragment, = packet['pages'][0]['fragments']
            english, foreign = (fragment['id'] + suffix for suffix in ('.s1', '.s2'))
            plan = {'schema': 'document-plan-v1', 'inventory': packet, 'source_sha256': source_signature(source),
                    'proposed_scope': {'splits': [{'id': fragment['id'], 'ends': [1, 2]}], 'decisions': [
                        {'id': english, 'action': 'translate', 'reason': 'Required text'},
                        {'id': foreign, 'action': 'duplicate', 'reason': 'Same instruction',
                         'equivalent_ids': [english]}]}}
            _, blocks = approved_scope(source, plan)
        self.assertEqual(blocks, [{'id': english, 'page': 1, 'source': 'Keep dry.'}])

    def test_cli_offline_does_not_load_settings_or_change_pdf(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'plan.json'))
            fixture(source)
            before = hashlib.sha256(source.read_bytes()).digest()
            with patch.object(ApiSettings, 'load', side_effect=AssertionError('offline')), patch.object(
                    sys, 'argv', ['manualbot', 'document-plan', str(source), str(output), '--pages', '1–3']):
                main()
            saved = json.loads(output.read_text(encoding='utf-8'))
            self.assertNotIn('proposed_scope', saved)
            pages = saved['inventory']['pages']
            self.assertEqual(pages[1]['fragments'][0]['text'], 'Ne touchez pas la fiche.')
            self.assertFalse(pages[2]['has_text'])
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)

    def test_telegram_selection_limits_trial_and_adds_boundary_previews(self):
        from manualbot.document_plan import collect_telegram_sample, telegram_selection

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            fixture(source)
            selected, images = collect_telegram_sample(source, 'Страницы: 2')
            self.assertEqual(telegram_selection(None), (None, ''))
            self.assertEqual(telegram_selection('  Страницы : 2\nControls'), ('2', 'Controls'))
            self.assertEqual(selected['preview_pages'], [2])
            self.assertEqual(selected['boundary_preview_pages'], [1, 3])
            self.assertEqual(len(images), 3)
            with self.assertRaises(ValueError):
                collect_telegram_sample(source, 'Страницы: 10')

    def test_validation_checks_coverage_and_duplicate_evidence(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            fixture(source)
            packet, images = collect(source, 'all', '3,1')
        self.assertEqual(packet['preview_pages'], [1, 3])
        self.assertTrue(all(base64.b64decode(img).startswith(b'\x89PNG') for img in images))
        reply = decisions()
        self.assertEqual(validate_scope(reply, packet)['pages_needing_visual_review'], [3])
        for refs in ([], ['p100-f001'], ['p002-f001']):
            reply['decisions'][0]['equivalent_ids'] = refs
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                validate_scope(reply, packet)
        reply['decisions'].pop(0)
        with self.assertRaisesRegex(ValueError, 'пропустила'):
            validate_scope(reply, packet)


class ModelScopeTest(IsolatedAsyncioTestCase):
    async def test_preview_uses_single_multimodal_json_request(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            fixture(source)
            packet, images = collect(source, '1–2', '2')
        def handle(request):
            sent = json.loads(request.content)
            messages = sent['messages']
            self.assertEqual(messages[0], {'role': 'system', 'content': SCOPE_PROMPT})
            self.assertEqual(sent['model'], 'vision-test')
            self.assertEqual(sent['response_format'], {'type': 'json_object'})
            self.assertEqual(json.loads(messages[1]['content'][0]['text']), packet)
            self.assertTrue(messages[1]['content'][1]['image_url']['url'].endswith(images[0]))
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(decisions())}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            translator = Translator(ApiSettings('https://example.invalid', 'text-test', 'review-test', 'fake', 'vision-test'), http)
            with self.assertRaises(ValueError):
                await translator.plan_document(packet)
            scope = await translator.plan_document(packet, images=images)
        self.assertEqual(scope['counts'], {'duplicate': 1, 'translate': 1})
        self.assertEqual(translator.requests_by_stage, {'scope': 1})

    async def test_temporary_error_has_no_automatic_retry(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            fixture(source)
            packet, _ = collect(source, '1')
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as http:
            translator = Translator(ApiSettings('https://example.invalid', 'text-test', 'review-test', 'fake'), http)
            with self.assertRaises(ApiError):
                await translator.plan_document(packet)
        self.assertEqual(translator.requests, 1)


class ScopedTranslationTest(IsolatedAsyncioTestCase):
    def setUp(self):
        from manualbot.scoped_translation import source_signature

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / 'manual.pdf'
        fixture(self.source)
        inventory, _ = collect(self.source, '1–2')
        self.plan = {'schema': 'document-plan-v1', 'source_sha256': source_signature(self.source),
                     'inventory': inventory, 'proposed_scope': decisions()}

    async def test_only_approved_english_fragment_is_sent(self):
        from manualbot.scoped_translation import SCOPED_TRANSLATE_PROMPT, approved_scope

        _, blocks = approved_scope(self.source, self.plan)
        def handle(request):
            sent = json.loads(request.content)['messages']
            self.assertEqual(sent[0]['content'], SCOPED_TRANSLATE_PROMPT)
            self.assertEqual(json.loads(sent[1]['content'])['blocks'], [
                {'id': 'p001-f001', 'page': 1, 'source': 'Do not touch the plug.'}])
            body = {'blocks': [{'id': 'p001-f001', 'status': 'translated', 'translation': 'Не трогайте вилку.'}]}
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(body)}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            translator = Translator(ApiSettings('https://example.invalid', 'text-test', 'review-test', 'fake'), http)
            result = await translator.translate_scope(blocks, max_requests=1)
            self.assertEqual(translator.requests, 1)
        self.assertEqual(result, {'p001-f001': 'Не трогайте вилку.'})

    async def test_budget_blocks_requests_before_sending(self):
        blocks = [{'id': str(i), 'source': 'A sentence.'} for i in range(19)]
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: self.fail('network'))) as http:
            translator = Translator(ApiSettings('https://example.invalid', 'text-test', 'review-test', 'fake'), http)
            with self.assertRaisesRegex(ValueError, 'лимит'):
                await translator.translate_scope(blocks, max_requests=1)
            self.assertEqual(translator.requests, 0)

    def test_edited_inventory_is_rejected_and_review_is_not_excluded(self):
        from manualbot.scoped_translation import approved_scope

        frag = self.plan['inventory']['pages'][0]['fragments'][0]
        original = frag['text']
        frag['text'] = 'Changed.'
        with self.assertRaisesRegex(ValueError, 'не совпадает'):
            approved_scope(self.source, self.plan)
        frag['text'] = original
        self.plan['proposed_scope']['decisions'][0].update(action='review', equivalent_ids=[])
        with self.assertRaisesRegex(ValueError, 'решения review'):
            approved_scope(self.source, self.plan)

    def test_invalid_translation_is_rejected(self):
        from manualbot.scoped_translation import approved_scope, validate_translation

        _, blocks = approved_scope(self.source, self.plan)
        for row in ({'status': 'review'}, {'status': 'translated', 'translation': 'Трогайте вилку.'}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_translation({'blocks': [{'id': 'p001-f001', **row}]}, blocks)

    def test_cli_estimates_without_loading_api_settings(self):
        from contextlib import redirect_stdout
        from io import StringIO

        report = self.source.with_suffix('.json')
        report.write_text(json.dumps(self.plan), encoding='utf-8')
        out = StringIO()
        with redirect_stdout(out), patch.object(ApiSettings, 'load', side_effect=AssertionError('offline')), patch.object(
                sys, 'argv', ['manualbot', 'translate-plan', str(self.source), str(report)]):
            main()
        budget = json.loads(out.getvalue())
        self.assertEqual(budget['planned_requests'], 1)
        self.assertEqual(budget['fragments'], 1)
        self.assertEqual(budget['counts']['duplicate'], 1)

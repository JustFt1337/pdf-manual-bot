from types import SimpleNamespace

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx
import pymupdf as fitz

from manualbot.document_plan import collect, split_fragments
from manualbot.document_edition import analyze_edition, build_edition, prepare_edition, edition_coverage
from manualbot.document_overview import (INDEX_PROMPT, OVERVIEW_PROMPT, REFERENCE_PROMPT,
                                        route_references, validate_index, validate_overview)
from manualbot.scoped_translation import source_signature
from manualbot.section_trial import (TRANSLATION_PROMPT, build_section, remember_scope, reopen_scope_report,
                                     validate_batch, validate_visual)
from manualbot.settings import ApiSettings
from manualbot.translation import ApiError, Translator
from manualbot.trial_pdf import render_trial, verify_saved
from manualbot.trial_plan import (LAYOUT_PROMPT, TEMPLATES, VISUAL_PROMPT, prepare_trial, source_artwork,
                                 validate_layout)


async def inline(function, *args, **kwargs):
    return function(*args, **kwargs)


def fixture(folder, *, extra_pages=0):
    source = Path(folder) / 'source.pdf'
    with fitz.open() as doc:
        page = doc.new_page(width=460, height=650)
        page.insert_text((38, 48), 'Setup')
        page.insert_text((38, 80), 'Do not open the cover. Keep the cable dry.')
        page.draw_rect(fitz.Rect(90, 107, 295, 173), color=(.15, .3, .55), width=2)
        page.draw_circle((145, 138), 16, color=(.15, .3, .55), width=2)
        page.insert_text((186, 141), 'XR16')
        page.insert_text((90, 196), 'Rear panel')
        page.insert_text((38, 229), 'Voltage')
        page.insert_text((38, 252), 'Frequency')
        page.insert_text((176, 229), '230 V')
        page.insert_text((176, 252), '50 Hz')
        page.insert_text((38, 279), 'Details')
        page.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(38, 268, 70, 283),
                          'uri': 'https://example.org/manual'})
        page.insert_text((38, 304), 'Ruckseite')
        for _ in range(extra_pages):
            doc.new_page().insert_text((40, 60), 'Instrucciones')
        doc.save(source)
    inventory, previews = collect(source, '1', '1', trial=True)
    ident = {row['text']: row['id'] for row in inventory['pages'][0]['fragments']}
    ids = lambda *names: [ident[name] for name in names]
    decisions = [{'id': key, 'action': ('preserve' if name == 'XR16' else 'duplicate' if name == 'Ruckseite'
                 else 'translate'), 'reason': 'Проверка', 'equivalent_ids': ids('Rear panel') if name == 'Ruckseite' else []}
                 for name, key in ident.items()]
    scope = {'decisions': decisions, 'trial': {
        'title': 'Setup', 'boundary': 'Весь однораздельный пример.', 'complete': True, 'blockers': [],
        'groups': [
            {'kind': 'heading', 'ids': ids('Setup')},
            {'kind': 'warning', 'ids': ids('Do not open the cover. Keep the cable dry.'),
             'instructions': {ident['Do not open the cover. Keep the cable dry.']:
                              ['Do not open the cover.', 'Keep the cable dry.']}},
            {'kind': 'figure', 'ids': ids('Rear panel'), 'figure': {'page': 1, 'box': [85, 103, 301, 177],
                                                                'labels': ids('XR16')}},
            {'kind': 'table', 'ids': ids('Voltage', '230 V', 'Frequency', '50 Hz'),
             'rows': [ids('Voltage', '230 V'), ids('Frequency', '50 Hz')]},
            {'kind': 'body', 'ids': ids('Details')}],
        'outside': [], 'duplicate_links': [{'id': ident['Ruckseite'], 'items': [],
                                          'evidence': 'Название задней панели повторяет Rear panel.'}]}}
    return source, inventory, previews, scope, ident


TRANSLATIONS = {
    'Setup': 'Подключение', 'Do not open the cover.': 'Не открывайте крышку.',
    'Keep the cable dry.': 'Держите кабель сухим.', 'Rear panel': 'Задняя панель',
    'Voltage': 'Напряжение', '230 V': '230 В', 'Frequency': 'Частота', '50 Hz': '50 Гц',
    'Details': 'Подробнее',
}


def visual_reply(payload, *, critical=False):
    rows = [{'id': region['id'], 'source_page': pair['source_page'], 'output_page': pair['output_page'],
             'observation': 'Область сопоставлена с исходным фрагментом.'}
            for pair in payload['pairs'] for region in pair['regions']]
    issue = dict(rows[0], issue='На пробе нарушена привязка подписи.', severity='critical')
    return {'checks': rows, 'findings': [issue] if critical else []}


def stub_handler(scope, transcript, *, critical=False, status=200):
    def handler(request):
        data = json.loads(request.content)
        system, content = [row['content'] for row in data['messages']]
        payload = json.loads(content[0]['text'] if isinstance(content, list) else content)
        transcript.append((system, payload, content))
        if status != 200:
            return httpx.Response(status)
        if system == OVERVIEW_PROMPT:
            reply = {'pages': [{'page': n, 'role': 'english' if n == 1 else 'foreign',
                                'note': 'Setup' if n == 1 else 'Другой язык'} for n in payload['preview_pages']]}
        elif system == INDEX_PROMPT:
            reply = {'sections': [{'title': 'Setup', 'pages': [1], 'status': 'complete',
                                   'boundary': 'Весь раздел на стр. 1.'}], 'issues': []}
        elif system == REFERENCE_PROMPT:
            foreign = next(iter(payload['reference_pages']['pages'][0]['fragments']))['id']
            english = next(iter(payload['english_fragments']))
            reply = {'decisions': [{'id': foreign, 'action': 'duplicate', 'reason': 'Повторяет заголовок.',
                                    'equivalent_ids': [english]}],
                     'duplicate_links': [{'id': foreign, 'evidence': 'Тот же заголовок раздела.', 'items': []}]}
        elif system == LAYOUT_PROMPT:
            reply = {'groups': [{'id': group['id'], 'template': TEMPLATES[group['kind']], 'new_page': False}
                                for group in payload['groups']]}
        elif system == TRANSLATION_PROMPT:
            reply = {'blocks': [{'id': row['id'], 'status': 'translated',
                                 'translation': TRANSLATIONS[row['source']]} for row in payload['blocks']]}
        elif system == VISUAL_PROMPT:
            reply = visual_reply(payload, critical=critical)
        else:
            reply = scope
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(reply)}}],
                                        'usage': {'prompt_tokens': 21, 'completion_tokens': 13}})
    return handler


class TrialTest(IsolatedAsyncioTestCase):
    async def test_full_edition_builds_all_sections_and_blocks_unaccounted_pages(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'whole.pdf'
            with fitz.open() as doc:
                for text in ('Setup', 'Voltage', 'Instalación'):
                    doc.new_page().insert_text((40, 60), text)
                doc.save(source)
            inventory, _ = collect(source, 'all', trial=True)
            overview = {'source_sha256': source_signature(source),
                        'sections': [{'title': title, 'pages': [n]} for n, title in enumerate(('Setup', 'Voltage'), 1)]}
            overview['sections'][0]['reference_pages'] = [3]
            packets, issues = prepare_edition(source, overview, inventory)
            transcript = []

            def handler(request):
                data = json.loads(request.content)
                prompt = data['messages'][0]['content']
                message = data['messages'][1]['content']
                payload = json.loads(message[0]['text'] if isinstance(message, list) else message)
                if prompt == REFERENCE_PROMPT and 'check_feedback' not in payload:
                    transcript.append((prompt, payload, message))
                    ident = payload['reference_pages']['pages'][0]['fragments'][0]['id']
                    uncertain = {'decisions': [{'id': ident, 'action': 'review', 'reason': 'Неясная пара.'}],
                                 'duplicate_links': []}
                    return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(uncertain)}}]})
                scope = None
                if 'page_count' in payload:
                    ident = payload['pages'][0]['fragments'][0]['id']
                    scope = {'decisions': [{'id': ident, 'action': 'translate', 'reason': 'Начало раздела'}],
                             'trial': {'title': 'Раздел', 'boundary': 'Одна страница.', 'complete': True,
                                       'groups': [{'kind': 'heading', 'ids': [ident]}], 'outside': [],
                                       'duplicate_links': [], 'blockers': []}}
                    if payload['preview_pages'] == [1] and 'check_feedback' not in payload:
                        scope['trial']['groups'][0]['ids'] = ['unknown']
                return stub_handler(scope, transcript)(request)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                translator = Translator(ApiSettings('https://fake.example', 'text', 'review', 'fake'), client)
                plans, report = await analyze_edition(source, overview, inventory, packets, issues, translator, inline,
                                                        lambda *args: None, repair=True)
                self.assertEqual(report['blockers'], [])
                self.assertEqual(report['build_requests'], 6)
                self.assertEqual(len(transcript), 5)
                self.assertIn('check_feedback', transcript[1][1])
                self.assertIn('check_feedback', transcript[3][1])
                references = report['reference_links']
                self.assertEqual(len(references), 1)
                scopes = {tuple(row['candidate']['pages']): row['plan']['proposed_scope']
                          for row in report['sections']}

                async def saved_scope(pages):
                    return None, scopes[tuple(pages)], overview['source_sha256']

                _, reused = await analyze_edition(
                    source, overview, inventory, packets, issues, translator, inline, lambda *args: None,
                    cached_scope=saved_scope, reference_cache=report)
                self.assertEqual(reused['blockers'], [])
                self.assertEqual(reused['reference_links'], references)
                self.assertEqual(len(transcript), 5)
                self.assertEqual(edition_coverage(inventory, plans[:1])[0]['pages'], [2])
                final = Path(folder) / 'edition.pdf'
                with self.assertRaisesRegex(ValueError, 'спорные фрагменты'):
                    await build_edition(source, final, plans[:1], inventory, translator, inline, lambda *args: None)
                self.assertEqual(len(transcript), 5)
                build_translator = Translator(ApiSettings('https://fake.example', 'text', 'review', 'fake'), client)
                checkpoints = Path(folder) / 'checkpoints'
                result = await build_edition(source, final, plans, inventory, build_translator, inline,
                                             lambda *args: None, reference_links=references, checkpoint_dir=checkpoints)
                self.assertFalse(result['critical'])
                self.assertEqual(result['requests'], 6)
                self.assertEqual(len(transcript), 11)
                self.assertEqual([row['output_page'] for row in result['regions']], [1, 2])
                with fitz.open(final) as doc:
                    self.assertEqual(len(doc), 2)
                    self.assertIn('Подключение', doc[0].get_text())
                    self.assertIn('Напряжение', doc[1].get_text())
                resumed = await build_edition(source, Path(folder) / 'resumed.pdf', plans, inventory,
                                              build_translator, inline, lambda *args: None,
                                              reference_links=references, checkpoint_dir=checkpoints)
                self.assertTrue(all(row.get('reused_checkpoint') for row in resumed['sections']))
                self.assertEqual(len(transcript), 11)
                partial = Path(folder) / 'partial.pdf'
                blocked = edition_coverage(inventory, plans[:1], references)
                partial_translator = Translator(ApiSettings('https://fake.example', 'text', 'review', 'fake'), client)
                result = await build_edition(source, partial, plans[:1], inventory, partial_translator, inline,
                                             lambda *args: None, blockers=blocked, reference_links=references)
                self.assertTrue(result['partial'])
                self.assertEqual(result['requests'], 3)
                with fitz.open(partial) as doc:
                    self.assertEqual(len(doc), 1)
                    self.assertIn('Перевод части документа', doc[0].get_text())

    async def test_vertical_trial_and_critical_review(self):
        with TemporaryDirectory() as folder:
            source, inventory, previews, scope, ident = fixture(folder)
            for critical in (False, True):
                transcript = []
                async with httpx.AsyncClient(transport=httpx.MockTransport(
                        stub_handler(scope, transcript, critical=critical))) as client:
                    translator = Translator(ApiSettings('https://fake.example', 'text', 'review', 'fake', 'vision'),
                                            client)
                    approved = await translator.plan_document(inventory, images=previews)
                    report = {'inventory': inventory, 'proposed_scope': approved,
                              'source_sha256': source_signature(source)}
                    path = Path(folder) / f'trial-{critical}.pdf'
                    result = await build_section(source, path, report, translator, inline)
                    self.assertEqual(result['critical'], critical)
                    self.assertEqual(result['api']['Перевод']['requests'], 1)
                    self.assertEqual(result['api']['Перевод']['prompt_tokens'], 21)
                    self.assertEqual(len(transcript), 4)
                    blocks = transcript[2][1]['blocks']
                    self.assertEqual(set(TRANSLATIONS), {block['source'] for block in blocks})
                    self.assertNotIn(ident['XR16'], {block['fragment_id'] for block in blocks})
                    self.assertEqual(len(transcript[-1][2]), 3)
                    with fitz.open(path) as doc:
                        self.assertEqual(len(doc), 1)
                        self.assertEqual(len(doc[0].get_image_info()), 1)
                        self.assertIn('Не открывайте крышку.', doc[0].get_text())
                        self.assertIn('Держите кабель сухим.', doc[0].get_text())
                        self.assertNotIn('Ruckseite', doc[0].get_text())
                        self.assertEqual(doc[0].get_links()[0]['uri'], 'https://example.org/manual')
                    altered = [dict(row, text='Чужой текст') if row['id'] == ident['Rear panel'] else row
                               for row in result['regions']]
                    with self.assertRaisesRegex(ValueError, 'не совпадает'):
                        verify_saved(path, altered)

    async def test_budget_and_changed_source_fail_before_api(self):
        with TemporaryDirectory() as folder:
            source, inventory, _, scope, _ = fixture(folder)
            transcript = []
            async with httpx.AsyncClient(transport=httpx.MockTransport(stub_handler(scope, transcript))) as client:
                translator = Translator(ApiSettings('https://fake.example', 'text', 'review', 'fake'), client)
                report = {'inventory': inventory, 'proposed_scope': scope, 'source_sha256': source_signature(source)}
                output = Path(folder) / 'trial.pdf'
                with self.assertRaisesRegex(ValueError, 'лимит'):
                    await build_section(source, output, report, translator, inline, max_requests=2)
                report['source_sha256'] = 'old'
                with self.assertRaisesRegex(ValueError, 'изменился'):
                    await build_section(source, output, report, translator, inline)
                self.assertEqual(transcript, [])
                self.assertFalse(output.exists())

    async def test_unavailable_api_is_not_retried(self):
        transcript = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(stub_handler({}, transcript, status=503))) as client:
            translator = Translator(ApiSettings('https://fake.example', 'text', 'review', 'fake'), client)
            with self.assertRaisesRegex(ApiError, 'Автоматического повтора нет'):
                await translator.trial_request(LAYOUT_PROMPT, {}, 'text')
        self.assertEqual(len(transcript), 1)

    async def test_deepseek_trial_uses_provider_reasoning_and_token_defaults(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [
                {'finish_reason': 'length', 'message': {'content': None}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            translator = Translator(ApiSettings('https://api.deepseek.com', 'test', 'test', 'fake'), client)
            with TemporaryDirectory() as folder:
                _, packet, previews, _, _ = fixture(folder)
                with self.assertRaisesRegex(ApiError, 'предела длины ответа'):
                    await translator.plan_document(packet, images=previews)
            for prompt in (LAYOUT_PROMPT, TRANSLATION_PROMPT, VISUAL_PROMPT):
                with self.assertRaisesRegex(ApiError, 'предела длины ответа'):
                    await translator.trial_request(prompt, {}, 'test')
        self.assertEqual(len(requests), 4)
        for request in requests:
            self.assertNotIn('thinking', request)
            self.assertNotIn('max_tokens', request)


class ValidationTest(TestCase):
    def test_midi_style_table_preserves_six_columns_and_multifragment_cell(self):
        with TemporaryDirectory() as folder:
            source, output = (Path(folder) / name for name in ('source.pdf', 'table.pdf'))
            with fitz.open() as doc:
                page = doc.new_page()
                for index, title in enumerate(('MIDI RX/TX', 'Channel', 'Command', 'CC No.', 'Value', 'Comment')):
                    page.insert_text((28 + 83 * index, 40), title)
                for index, text in enumerate(('Snapshot', '1', 'Prg Chg', '1-64', '', 'Program change')):
                    if text:
                        page.insert_text((28 + 83 * index, 67), text)
                page.insert_text((437, 91), 'recalls snapshots')
                doc.save(source)
            packet, _ = collect(source, '1', trial=True, structured=True)
            splits = [{'id': row['id'], 'ends': list(range(1, len(row['source_lines']) + 1))}
                      for row in packet['pages'][0]['fragments'] if 'source_lines' in row]
            normalized = split_fragments(packet, splits)
            ids = {row['text']: row['id'] for row in normalized['pages'][0]['fragments']}
            header = [ids[text] for text in ('MIDI RX/TX', 'Channel', 'Command', 'CC No.', 'Value', 'Comment')]
            body = [ids['Snapshot'], ids['1'], ids['Prg Chg'], ids['1-64'], None,
                    [ids['Program change'], ids['recalls snapshots']]]
            members = header + [ids[text] for text in
                                ('Snapshot', '1', 'Prg Chg', '1-64', 'Program change', 'recalls snapshots')]
            scope = {'splits': splits,
                     'decisions': [{'id': ident, 'action': 'preserve', 'reason': 'Original table fixture'}
                                   for ident in members],
                     'trial': {'title': 'MIDI', 'complete': True, 'boundary': 'Whole table', 'blockers': [],
                               'groups': [{'kind': 'table', 'ids': members, 'rows': [header, body]}],
                               'outside': [], 'duplicate_links': []}}
            trial = prepare_trial(packet, scope, allow_preserve_only=True)
            regions = {row['id']: fitz.Rect(row['box'])
                       for row in render_trial(source, output, trial, {}, set())}
            self.assertEqual(set(regions), set(members))
            self.assertEqual(regions[ids['Program change']].x0, regions[ids['Comment']].x0)
            self.assertEqual(regions[ids['recalls snapshots']].x0, regions[ids['Comment']].x0)
            self.assertEqual(regions[ids['1-64']].x0, regions[ids['CC No.']].x0)
            body[3], body[4] = body[4], body[3]
            with self.assertRaisesRegex(ValueError, 'строками и колонками'):
                prepare_trial(packet, scope, allow_preserve_only=True)

    def test_model_warning_units_must_cover_every_source_instruction(self):
        with TemporaryDirectory() as folder:
            _, packet, _, scope, ident = fixture(folder)
        packet['section_trial'] = True
        key = ident['Do not open the cover. Keep the cable dry.']
        trial = prepare_trial(packet, scope)
        self.assertEqual([unit['source'] for unit in trial.batches[0] if unit['fragment_id'] == key],
                         ['Do not open the cover.', 'Keep the cable dry.'])
        warning = scope['trial']['groups'][1]
        warning['instructions'][key].pop()
        with self.assertRaisesRegex(ValueError, 'точно покрывать'):
            prepare_trial(packet, scope)
        del warning['instructions']
        with self.assertRaisesRegex(ValueError, 'исходные инструкции'):
            prepare_trial(packet, scope)

    def test_line_split_preserves_exact_source_and_geometry(self):
        parent = 'p001-f001'
        packet = {'pages': [{'page': 1, 'fragments': [{'id': parent, 'text': 'Frequency\n50 Hz',
                   'box': [5, 10, 90, 22], 'source_lines': [
                       {'text': 'Frequency', 'box': [5, 10, 32, 22]},
                       {'text': '50 Hz', 'box': [60, 10, 90, 22]},
                   ]}]}]}
        result = split_fragments(packet, [{'id': parent, 'ends': [1, 2]}])
        cells = result['pages'][0]['fragments']
        self.assertEqual([(cell['id'], cell['text'], cell['box']) for cell in cells], [
            (parent + '.s1', 'Frequency', [5, 10, 32, 22]),
            (parent + '.s2', '50 Hz', [60, 10, 90, 22]),
        ])
        self.assertEqual(cells[1]['source_line_range'], [2, 2])
        trial = SimpleNamespace(groups=[{'ids': [cells[0]['id']]}], fragments={cell['id']: cell for cell in cells},
                                outside=[], duplicates=[], pages=[1])
        plans = [({'inventory': packet}, trial)]
        self.assertEqual(edition_coverage(packet, plans)[0]['unresolved_ids'], [parent])
        trial.groups[0]['ids'].append(cells[1]['id'])
        self.assertEqual(edition_coverage(packet, plans), [])
        with self.assertRaisesRegex(ValueError, 'все исходные строки'):
            split_fragments(packet, [{'id': parent, 'ends': [1, 1]}])

    def test_foreign_overview_page_becomes_reference_not_exclusion(self):
        rows = [{'page': 1, 'role': 'english', 'note': 'English'}, {'page': 2, 'role': 'foreign', 'note': 'French'}]
        report = validate_index({'sections': [{'title': 'Setup', 'pages': [1, 2], 'status': 'complete',
                                               'boundary': 'English section and French version.'}], 'issues': []}, rows)
        self.assertEqual(report['sections'][0]['pages'], [1])
        self.assertEqual(report['sections'][0]['reference_pages'], [2])

    def test_unassigned_pages_must_be_routed_or_left_for_review(self):
        sections = [{'reference_pages': []}]
        pending = [{'page': 2}, {'page': 3}]
        assignments = [{'page': 2, 'section': 1, 'reason': 'Испанская версия раздела.'},
                       {'page': 3, 'section': None, 'reason': 'Отдельная декларация.'}]
        with self.assertRaisesRegex(ValueError, 'пропущены'):
            route_references({'assignments': assignments[:1]}, sections, pending)
        self.assertEqual(sections[0]['reference_pages'], [])
        route_references({'assignments': assignments}, sections, pending)
        self.assertEqual(sections[0]['reference_pages'], [2])

    def test_item_coverage_14_to_16(self):
        english1, english2, german = 'p001-f001', 'p001-f002', 'p002-f001'
        packet = {'pages': [
            {'page': 1, 'has_text': True, 'image_count': 0, 'fragments': [
                {'id': english1, 'text': '12. A\n13. B\n14. C'}, {'id': english2, 'text': '15. D\n16. E'}]},
            {'page': 2, 'has_text': True, 'image_count': 0,
             'fragments': [{'id': german, 'text': '14. C\n15. D\n16. E'}]}]}
        translated = [{'id': key, 'action': 'translate', 'reason': 'English'} for key in (english1, english2)]
        duplicate = {'id': german, 'action': 'duplicate', 'reason': 'Deutsch', 'equivalent_ids': [english1]}
        link = {'id': german, 'evidence': 'Три содержательно эквивалентных действия.', 'items': [
            {'number': 14, 'english_id': english1}, {'number': 15, 'english_id': english2}]}
        scope = {'decisions': [*translated, duplicate], 'trial': {
            'title': 'Instructions', 'complete': True, 'boundary': 'Test', 'blockers': [],
            'groups': [{'kind': 'body', 'ids': [english1, english2]}], 'outside': [], 'duplicate_links': [link]}}
        with self.assertRaisesRegex(ValueError, german):
            prepare_trial(packet, scope)
        duplicate['equivalent_ids'].append(english2)
        with self.assertRaisesRegex(ValueError, 'каждого исходного пункта'):
            prepare_trial(packet, scope)
        link['items'].append({'number': 16, 'english_id': english2})
        self.assertEqual(prepare_trial(packet, scope).request_count, 3)

    def test_warning_lost_instruction_and_repeated_id(self):
        with TemporaryDirectory() as folder:
            _, packet, _, scope, _ = fixture(folder)
            trial = prepare_trial(packet, scope)
        batch = [block for block in trial.batches[0] if block['kind'] == 'warning']
        translated = {'id': batch[0]['id'], 'status': 'translated', 'translation': 'Не открывайте крышку.'}
        self.assertEqual(len(batch), 2)
        with self.assertRaisesRegex(ValueError, 'пропустила'):
            validate_batch({'blocks': [translated]}, batch)
        with self.assertRaisesRegex(ValueError, 'повторный'):
            validate_batch({'blocks': [translated, translated]}, batch)
        ok = {'id': batch[1]['id'], 'status': 'keep', 'translation': 'Держите кабель сухим.'}
        with self.assertRaises(ValueError):
            validate_batch({'blocks': [translated, ok]}, batch)

    def test_caption_move_and_crop_leak(self):
        with TemporaryDirectory() as folder:
            _, packet, _, scope, _ = fixture(folder)
            trial = prepare_trial(packet, scope)
            rows = [{'id': group['id'], 'template': TEMPLATES[group['kind']], 'new_page': False}
                    for group in trial.groups]
            rows[-1]['ids'] = trial.groups[2]['ids']
            with self.assertRaisesRegex(ValueError, 'порядок, ID или шаблон'):
                validate_layout({'groups': rows}, trial)
            scope['trial']['groups'][2]['figure']['box'][-1] = 310
            with self.assertRaisesRegex(ValueError, 'захватывает текст'):
                prepare_trial(packet, scope)

    def test_saved_scope_repairs_cut_label_using_native_objects_only(self):
        with TemporaryDirectory() as folder:
            source, packet, _, scope, ident = fixture(folder)
            report = Path(folder) / 'document-plan.json'
            figure = scope['trial']['groups'][2]
            figure['ids'].append(ident['XR16'])
            figure['figure']['box'] = [189, 110, 290, 165]
            data = {'schema': 'document-plan-v1', 'source_sha256': source_signature(source),
                    'inventory': packet, 'proposed_scope': scope}
            report.write_text(json.dumps(data), encoding='utf-8')
            restored, previous, _ = reopen_scope_report(source, report)
            native = source_artwork(source, restored, previous)
            trial = prepare_trial(restored, previous, artwork=native)
            crop = trial.groups[2]['figure']
            self.assertEqual(trial.groups[2]['ids'], [ident['Rear panel']])
            self.assertEqual(crop['labels'], [ident['XR16']])
            self.assertEqual(crop['proposed_box'], [189, 110, 290, 165])
            self.assertTrue(fitz.Rect(crop['box']).contains(fitz.Rect(90, 107, 295, 173)))
            with self.assertRaisesRegex(ValueError, 'выходят за границы'):
                prepare_trial(restored, previous)
            with self.assertRaisesRegex(ValueError, 'выходят за границы'):
                prepare_trial(restored, previous, artwork={1: [[90, 107, 295, 205]]})
            data['inventory']['pages'][0]['fragments'][0]['text'] = 'altered'
            report.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'не совпадают'):
                reopen_scope_report(source, report)

    def test_visual_cannot_reply_ok_or_omit_region(self):
        manifest = [{'source_page': 1, 'output_page': 1, 'regions': [{'id': 'p001-f001'}]}]
        for reply in ({'status': 'ok'}, {'checks': [], 'findings': []}):
            with self.assertRaises(ValueError):
                validate_visual(reply, manifest)

    def test_overview_checks_page_coverage(self):
        page = {'page': 1, 'role': 'english', 'note': 'Начало раздела.'}
        with self.assertRaisesRegex(ValueError, 'пропустил страницы: 2'):
            validate_overview({'pages': [page]}, [1, 2])
        with self.assertRaisesRegex(ValueError, 'повторную'):
            validate_overview({'pages': [page, page]}, [1, 2])



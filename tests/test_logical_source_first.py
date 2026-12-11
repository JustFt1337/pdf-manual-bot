from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pymupdf as fitz

from manualbot.full_api import ReplyError, SourceFirstPaused, SourceFirstTransport, VisionProfile
from manualbot.full_edition import authorize_patch, proposed_text_patches, translate
from manualbot.logical_text import normalize_source, numbered_ranges, source_logical_plan
from manualbot.logical_text import Block, Range, compact, logical_blocks, render_logical_page, review_patch, translation_revision
from manualbot.native_edition import NativeLayoutError, glyphs, toc_entries
from manualbot.settings import MIN_FONT_SCALE
from manualbot.trial_pdf import FONT_FILES


class LogicalGeometryTest(TestCase):
    def test_toc_preserves_section_and_page_sequences_across_pdf_line_breaks(self):
        self.assertEqual(toc_entries('2.2.\nGetting started.......7\n3. Main features.......8'),
                         [('2.2.', 'Getting started', '7'), ('3.', 'Main features', '8')])
        self.assertEqual(toc_entries('See the instructions\n3. Main features.......8'), [])

    def test_logical_source_normalization_does_not_change_units(self):
        self.assertEqual(normalize_source('fi\u200beld\ufeff and a \ufb01lter: feed\u00ad\nback 48 V ±3 dB'),
                         'field and a filter: feedback 48 V ±3 dB')

    def test_continuation_retains_ranges_and_ignores_neighboring_cell(self):
        fragments = {
            'a': {'id': 'a', 'page': 14, 'text': '01\n(min. feed\u00ad', 'box': [40, 100, 72, 115], 'artwork_ids': ['table']},
            'b': {'id': 'b', 'page': 14, 'text': 'back)', 'box': [46, 113, 64, 124], 'artwork_ids': ['table']},
            'c': {'id': 'c', 'page': 14, 'text': 'level', 'box': [76, 113, 100, 124], 'artwork_ids': ['table']},
        }
        decisions = {key: {'action': 'translate'} for key in fragments}
        projected, units = source_logical_plan(fragments, decisions, 'source hash')
        self.assertEqual(projected['a']['logical_text'], '01\n(min. feedback)')
        self.assertEqual(projected['b']['logical_owner'], 'a')
        self.assertNotIn('logical_owner', projected['c'])
        self.assertNotIn('logical_text', fragments['a'])
        self.assertEqual(units[projected['a']['logical_unit']]['ranges'],
                         [{'source_id': 'a', 'start': 0, 'end': len(fragments['a']['text'])},
                          {'source_id': 'b', 'start': 0, 'end': len(fragments['b']['text'])}])

    def test_numbered_list_requires_the_entire_sequence(self):
        self.assertEqual(numbered_ranges('One\n10.\nTwo\n11.\nThree'),
                         [('', 'One'), ('10.', 'Two'), ('11.', 'Three')])
        self.assertEqual(numbered_ranges('One\n10.\nTwo\n12.\nThree'), [])

    def test_fill_and_stroke_source_text_keeps_bold_output(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=320, height=150)
            page.insert_text((32, 54), 'Input label', fontsize=13, render_mode=2, border_width=.018)
            chars = glyphs(page)
            source = {'id': 'label', 'text': 'Input label', 'box': [31, 40, 130, 58],
                      'cell_box': [26, 34, 160, 64]}
            paid = {'label': {'source': source['text'], 'translation': 'Обозначение входа'}}
            blocks = logical_blocks([source], paid, chars)
            _, report = render_logical_page(pdf, page, blocks, chars, obstacles=[])
            self.assertEqual(report['blocks'][0]['bold_runs'], 1)

    def test_columns_table_and_nested_list_preserve_ranges_and_glyph_order(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=540, height=455)
            page.insert_font(fontname='PT', fontfile=str(FONT_FILES['PT']))
            rows = [
                ('left-a', 30, 52, 'Set the gain', 'Настройте усиление'),
                ('left-b', 30, 65, 'before recording.', 'перед записью.'),
                ('right', 305, 53, 'connect the other input.', 'подключите другой вход.'),
                ('right-tail', 305, 105, 'Check the cable.', 'Проверьте кабель.'),
                ('cell-a', 31, 170, 'Input', 'Вход'),
                ('cell-b', 225, 170, 'Output', 'Выход'),
                ('item', 48, 235, '• Connect the cable.', '• Подключите кабель.'),
                ('child', 76, 254, '• Set the level.', '• Задайте уровень.'),
            ]
            fragments, paid = [], {}
            for key, x, y, source, target in rows:
                page.insert_text((x, y), source, fontname='PT', fontsize=11)
                fragments.append({'id': key, 'text': source, 'box': [x - .1, y - 11, x + 150, y + 2]})
                paid[key] = {'source': source, 'translation': target}
            cells = [[25, 151, 204, 181], [204, 151, 404, 181]]
            for item, cell in zip(fragments[4:6], cells):
                item['cell_box'] = cell
                page.draw_rect(fitz.Rect(cell))
            characters = glyphs(page)
            blocks = logical_blocks(fragments, paid, characters)
            self.assertEqual([[part.source_id for part in block.ranges] for block in blocks[:2]],
                             [['left-a', 'left-b'], ['right']])
            self.assertEqual(len({glyph.key for block in blocks for glyph in block.glyphs}), len(characters))
            _, report = render_logical_page(pdf, page, blocks, characters, obstacles=[])
            rendered = report['blocks']
            self.assertEqual(MIN_FONT_SCALE, .85)
            self.assertTrue(all(MIN_FONT_SCALE * row['source_font_size'] <= row['font_size'] <= row['source_font_size']
                                for row in rendered))
            self.assertLess(rendered[0]['box'][2], 305)
            self.assertEqual([row['list_level'] for row in rendered[-2:]], [1, 2])
            for block, cell in zip(rendered[3:5], cells):
                self.assertTrue(fitz.Rect(cell).contains(fitz.Rect(block['box'])))
            with fitz.open(stream=pdf.tobytes(), filetype='pdf') as saved:
                extracted = compact(saved[0].get_text())
                for block in rendered:
                    self.assertIn(compact(block['output'].removeprefix('•')), extracted)
                self.assertEqual(saved[0].get_text().count('•'), 2)

    def test_duplicate_source_ids_and_overlapping_fragment_ownership_are_rejected(self):
        with fitz.open() as pdf:
            page = pdf.new_page()
            page.insert_text((30, 60), 'Test text.')
            chars = glyphs(page)
            row = {'id': 'a', 'text': 'Test text.', 'box': [28, 48, 100, 65]}
            result = {'source': row['text'], 'translation': 'Проверочный текст.'}
            with self.assertRaisesRegex(NativeLayoutError, 'повторный исходный ID'):
                logical_blocks([row, row], {'a': result}, chars)
            with self.assertRaisesRegex(NativeLayoutError, 'глиф привязан дважды'):
                logical_blocks([row, {**row, 'id': 'b'}], {'a': result, 'b': result}, chars)

    def test_cells_left_of_prose_and_staggered_column_respect_source_boundaries(self):
        items = [
            ('left', 90, 50, 'Gain level', 'Уровень'),
            ('right', 240, 50, 'Headphone level setting', 'Громкость наушников'),
            ('staggered', 90, 90, 'Check the monitor.', 'Проверьте уровень сигнала на мониторе.'),
            ('cell', 28, 145, 'Power', 'Питание'),
        ]
        with fitz.open() as pdf:
            page = pdf.new_page(width=380, height=230)
            rows, translations = [], {}
            for key, x, y, source, target in items:
                page.insert_text((x, y), source, fontsize=11)
                rows.append({'id': key, 'text': source, 'box': [x - .1, y - 11, x + 145, y + 2]})
                translations[key] = {'source': source, 'translation': target}
            rows[-1]['cell_box'] = [25, 133, 86, 150]
            page.draw_rect(fitz.Rect(rows[-1]['cell_box']))
            chars = glyphs(page)
            blocks = logical_blocks(rows, translations, chars)
            _, report = render_logical_page(pdf, page, blocks, chars, obstacles=[])
            left, right, lone, cell = report['blocks']
            self.assertEqual(left['right_limit'], lone['right_limit'])
            self.assertLess(lone['box'][2], right['left'])
            self.assertLess(cell['left'], left['left'])
            bounds = fitz.Rect(cell['box'])
            room = fitz.Rect(rows[-1]['cell_box']) + (1, 1, -1, -1)
            self.assertTrue(room.contains(bounds))

    def test_column_gutter_is_inferred_when_no_rows_share_a_baseline(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=380, height=230)
            rows, translations = [], {}
            for key, x, y, source, target in (
                ('left-a', 30, 48, 'Gain level', 'Настройте усиление входного сигнала.'),
                ('right-a', 190, 75, 'Connect headphones.', 'Подключите наушники.'),
                ('left-b', 30, 98, 'Check gain.', 'Проверьте уровень входного сигнала.'),
                ('right-b', 190, 130, 'Monitor input signal.', 'Прослушайте входной сигнал.'),
            ):
                page.insert_text((x, y), source, fontsize=11)
                rows.append({'id': key, 'text': source, 'box': [x - 1, y - 11, x + 145, y + 2]})
                translations[key] = {'source': source, 'translation': target}
            chars = glyphs(page)
            blocks = logical_blocks(rows, translations, chars)
            _, report = render_logical_page(pdf, page, blocks, chars, obstacles=[])
            self.assertTrue(all(report['blocks'][i]['right_limit'] < 190 for i in (0, 2)))

    def test_text_reflows_without_shrinking_past_15_percent_and_excess_edit_is_rejected(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=380, height=150)
            page.insert_text((30, 48), 'Check signal level for the monitor.', fontsize=11)
            chars = glyphs(page)
            source = {'id': 'a', 'text': 'Check signal level for the monitor.', 'box': [29, 35, 220, 52]}
            target = 'Проверьте уровень сигнала, поступающего на монитор.'
            blocks = logical_blocks([source], {'a': {'source': source['text'], 'translation': target}}, chars)
            _, report = render_logical_page(pdf, page, blocks, chars, obstacles=[])
            row, = report['blocks']
            self.assertGreaterEqual(row['font_size'], row['source_font_size'] * MIN_FONT_SCALE)
            self.assertTrue(row['local_reflow'])
        with fitz.open() as pdf:
            page = pdf.new_page(width=200, height=150)
            page.insert_text((30, 48), 'Check gain.', fontsize=11)
            chars = glyphs(page)
            source = {'id': 'a', 'text': 'Check gain.', 'box': [29, 35, 90, 50], 'cell_box': [26, 34, 96, 54]}
            blocks = logical_blocks([source], {'a': {'source': source['text'], 'translation': 'Проверьте усиление.'}}, chars)
            block, = blocks
            patch = {'id': block.key(1), 'base_revision': translation_revision(block.translation), 'old': 'усиление',
                     'new': 'уровень усиления входного сигнала этого аудиоинтерфейса'}
            block.translation = review_patch(block, patch, page=1)
            with self.assertRaisesRegex(NativeLayoutError, 'допустимом кегле'):
                render_logical_page(pdf, page, blocks, chars, obstacles=[])
            self.assertIn('Check gain.', page.get_text())

    def test_text_fails_when_it_would_only_fit_at_82_percent(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=200, height=150)
            page.insert_text((30, 48), 'Inputs', fontsize=11)
            chars = glyphs(page)
            target = 'Подключения'
            max_width = fitz.Font(fontfile=str(FONT_FILES['PT'])).text_length(target, fontsize=.82 * 11)
            source = {'id': 'a', 'text': 'Inputs', 'box': [29, 35, 90, 50],
                      'cell_box': [26, 34, 31.2 + max_width, 54]}
            blocks = logical_blocks([source], {'a': {'source': source['text'], 'translation': target}}, chars)
            with self.assertRaisesRegex(NativeLayoutError, 'допустимом кегле'):
                render_logical_page(pdf, page, blocks, chars, obstacles=[])
            self.assertEqual(page.get_text().strip(), 'Inputs')


class LogicalPatchTest(TestCase):
    def test_list_marker_does_not_make_a_whole_item_patch_addressed(self):
        source = '• When set to USB, only the USB audio playback from your computer will be heard.'
        body = 'При установке в положение USB будет слышно только воспроизведение аудио по USB с компьютера.'
        block = Block('list_item', [Range('p007-f010', 0, len(source))], source, '•\n' + body)
        patch = {'id': block.key(7), 'base_revision': translation_revision(block.translation), 'old': body,
                 'new': 'В положении USB слышно только воспроизведение аудио с компьютера по USB.'}
        with self.assertRaisesRegex(ValueError, 'весь текст блока'):
            review_patch(block, patch, page=7)

    def test_source_first_repair_sends_and_enforces_exact_quote(self):
        block = {'id': 'a'}
        current = 'Не отсоединяйте кабель от устройства.'
        finding = {'id': 'a', 'output_excerpt': 'отсоединяйте кабель'}
        allowed = authorize_patch(block, [finding], current)
        self.assertEqual(allowed['authorized_old_text'], finding['output_excerpt'])
        patch = {'id': 'a', 'old': 'кабель', 'new': 'провод'}
        with self.assertRaisesRegex(ValueError, 'разрешённым фрагментом'):
            proposed_text_patches({'patches': [patch]}, [allowed], {'a': current})
        for findings in ([{'id': 'a'}], [{**finding, 'output_excerpt': 'отключайте'}],
                         [{**finding, 'output_excerpt': current}], [finding, {**finding, 'output_excerpt': 'кабель'}]):
            with self.assertRaisesRegex(ValueError, 'точный адрес'):
                authorize_patch(block, findings, current)

    def test_patch_rejects_stale_repeated_technical_and_ambiguous_edits(self):
        block = Block('paragraph', [Range('p003-f001', 0, 33)],
                      'Do not apply +48 V. Do not disconnect the cable.',
                      'Не подавайте +48 В. Не отсоединяйте кабель.')
        key = block.key(3, 'source')
        self.assertNotEqual(key, block.key(4, 'source'))
        self.assertNotEqual(key, block.key(3, 'another-source'))
        changed = Block(block.role, [Range('p003-f001', 1, 33)], block.original, block.translation)
        self.assertNotEqual(key, changed.key(3, 'source'))
        patch = {'id': key, 'base_revision': translation_revision(block.translation),
                 'old': 'отсоединяйте кабель', 'new': 'отключайте кабель'}
        self.assertIn('Не отключайте', review_patch(block, patch, page=3, source_namespace='source'))
        for invalid in (
            {**patch, 'base_revision': translation_revision('Старая версия.')},
            {**patch, 'old': '+48 В', 'new': '+24 В'},
            {**patch, 'old': '+48 В', 'new': '+48 мА'},
            {**patch, 'old': 'Не отсоединяйте', 'new': 'Отсоедините'},
            {**patch, 'old': 'Не ', 'new': ''},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                review_patch(block, invalid, page=3, source_namespace='source')
        with self.assertRaises(ValueError):
            proposed_text_patches({'patches': [patch, {**patch, 'old': 'кабель', 'new': 'провод'}]},
                                  [{'id': key}], {key: block.translation})
        block.translation = review_patch(block, patch, page=3, source_namespace='source')
        with self.assertRaisesRegex(ValueError, 'текст изменился'):
            review_patch(block, patch, page=3, source_namespace='source')


class TranslationQueueTest(IsolatedAsyncioTestCase):
    async def test_unresolved_id_does_not_block_independent_cache_or_retry_forever(self):
        failing = {'id': 'p001-f001', 'page': 1, 'source': 'A long sentence.'}
        passing = {'id': 'p002-f001', 'page': 2, 'source': 'A short sentence.'}
        idx = {item['id']: {} for item in (failing, passing)}
        roles = VisionProfile.experimental_v2()
        with TemporaryDirectory() as directory:
            api = Mock(source_first=True, profile=roles['vision'], role_profiles=roles, checkpoints=Path(directory))
            api.ask = AsyncMock(return_value=({}, {failing['id']: 'defect'}))
            responses = [({}, {failing['id']: 'defect'}), ({passing['id']: 'Короткое предложение.'}, {}),
                         ({}, {failing['id']: 'defect'})]
            with patch('manualbot.full_edition.clarified', new_callable=AsyncMock, side_effect=responses) as call:
                for _ in range(3):
                    with self.assertRaisesRegex(ReplyError, 'В очереди 1'):
                        await translate(api, None, [[failing], [passing]], idx, {}, None, lambda _: None)
            self.assertEqual(call.await_count, 3)
            self.assertEqual(api.ask.await_count, 2)


class SharedProviderBreakerTest(IsolatedAsyncioTestCase):
    async def test_three_failed_routes_open_one_gate_and_half_open_success_clears_it(self):
        routes = ('glm-5.3-flash', 'gpt-6.1-terra', 'gpt-6.2-sol')
        with TemporaryDirectory() as work:
            path = Path(work) / 'package.json'
            transport = SourceFirstTransport(path, budget=200, maximum_charge=10)
            endpoint = AsyncMock()
            endpoint.post.return_value = httpx.Response(502)
            url = 'https://www.ai-funpay.ru/v1/chat/completions'
            with patch('manualbot.full_api.time', return_value=100):
                for model in routes:
                    await transport.post(endpoint, url, headers={}, json_body={'model': model}, on_send=bool)
                restarted = SourceFirstTransport(path, budget=200, maximum_charge=10)
                with self.assertRaises(SourceFirstPaused):
                    await restarted.post(endpoint, url, headers={}, json_body={'model': routes[0]}, on_send=bool)
                self.assertEqual(endpoint.post.await_count, 3)
            with patch('manualbot.full_api.time', return_value=161):
                endpoint.post.return_value = httpx.Response(200)
                await restarted.post(endpoint, url, headers={}, json_body={'model': routes[0]}, on_send=bool)
            self.assertEqual(endpoint.post.await_count, 4)


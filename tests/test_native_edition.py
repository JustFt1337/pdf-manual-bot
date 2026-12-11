import hashlib
import pickle
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from io import BytesIO

import pymupdf as fitz
from PIL import Image, ImageDraw

from manualbot import native_edition as native
from manualbot.full_edition import needed_blocks
from manualbot.native_edition import NativeLayoutError, render_native_edition
from manualbot.raster_layout import raster_caption
from manualbot.trial_pdf import FONT_FILES, visual_pairs as native_visual_pairs
from manualbot.trial_plan import Trial


class NativeEditionTest(TestCase):
    def test_source_numbering_keeps_link_text_and_pdf_label_when_page_is_removed(self):
        trial = replace(self.trial, source_pages=(1, 3))
        render_native_edition(self.source, self.output, trial, self.translations, self.decisions)
        with fitz.open(self.output) as doc:
            self.assertEqual([page.get_label() for page in doc], ['1', '3'])
            self.assertIn('См. (стр. 3)', doc[0].get_text())
            self.assertEqual(doc[0].get_links()[0]['page'], 1)

    def test_mixed_cell_keeps_source_baselines_and_sizes(self):
        fonts = {name: fitz.Font(fontfile=str(FONT_FILES[name])) for name in ('PT', 'PTBold')}
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((30.5, 40), 'Dimensions', fontsize=10)
            page.insert_text((30.5, 49.12), '(height x width x depth)', fontsize=7)
            chars = native.glyphs(page)
        room = fitz.Rect(30.49, 30.99, 174, 52.4)
        parts = native.mixed_cell_lines('Размеры\n(высота x ширина x глубина)', chars, room, fonts,
                                        lambda *_: True)
        self.assertEqual(len(parts), 2)
        for part, source in zip(parts, (10, 7)):
            self.assertGreaterEqual(part['size'], source * native.MIN_FONT_SCALE)
            self.assertLessEqual(part['size'], source)
            self.assertTrue(room.contains(part['rows'][0][2]))
        self.assertEqual([round(part['rows'][0][1], 2) for part in parts], [40, 49.12])
        self.assertEqual(native.mixed_cell_lines('Размеры\n(В × Ш × Г)', chars,
                         fitz.Rect(30.49, 30.99, 46, 52.4), fonts, lambda *_: True), [])

    def test_inferred_cell_requires_four_matching_rules(self):
        coordinates = [(19.5, 25, 20, 52), (110, 25, 110.5, 52), (20, 24.5, 110, 25), (20, 52, 110, 52.5)]
        rules = [{'rect': fitz.Rect(box), 'items': [('re', fitz.Rect(box), 1)], 'fill': (.5, .5, .5)}
                 for box in coordinates]
        source = fitz.Rect(25, 30, 65, 50)
        self.assertEqual(native.ruled_cell_around(source, rules), fitz.Rect(20, 25, 110, 52))
        for i in range(len(rules)):
            self.assertIsNone(native.ruled_cell_around(source, rules[:i] + rules[i + 1:]))

    def test_tight_footnote_compares_ink_inside_the_source_room(self):
        fonts = {name: fitz.Font(fontfile=str(FONT_FILES[name])) for name in ('PT', 'PTBold')}
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((27, 30), 'Publication notice, line one.', fontsize=7)
            page.insert_text((27, 38.1), 'Publication notice, line two.', fontsize=7)
            chars = native.glyphs(page)
        room = fitz.Rect(27, 23.4, 160, 39.9)
        text = 'Сведения верны на дату издания.\nИзготовитель меняет характеристики.'
        _, size, _, rows = native.fit_tight_source_lines('footnote', text, chars, room, fonts, lambda *_: True)
        self.assertGreaterEqual(size, 7 * native.MIN_FONT_SCALE)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(room.contains(row[2]) for row in rows))
        self.assertFalse(rows[0][2].intersects(rows[1][2]))

    def test_retained_stroked_label_recovers_inherited_width(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((30.54, 100), 'USB', fontsize=9, render_mode=2)
            contents, = page.get_contents()
            doc.update_stream(contents, b'.18 w\nBT\n/helv 9 Tf\n2 Tr\n1 0 0 1 30.54 742 Tm\n(USB) Tj\nET\n')
            page = doc.reload_page(page)
            unchanged = {char.key for char in native.glyphs(page)}
            original = native.retained_text_strokes(page, unchanged)
            self.assertEqual(len(original), 1)
            self.assertAlmostEqual(next(iter(original.values())), .18)
            before = page.get_pixmap().samples
            doc.update_stream(contents, doc.xref_stream(contents).replace(b'.18 w', b'1 w', 1))
            page = doc.reload_page(page)
            self.assertNotEqual(before, page.get_pixmap().samples)
            page = native.restore_retained_text_strokes(page, original, unchanged)
            self.assertEqual(before, page.get_pixmap().samples)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source, self.output = (Path(tmp.name) / name for name in ('source.pdf', 'result.pdf'))
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=500)
            # Keep a badge and a grid with a merged cell on the right.
            page.draw_circle((29, 40), 9, color=None, fill=(1, .5, 0))
            page.draw_rect((20, 80, 350, 140), width=1)
            page.draw_line((160, 80), (160, 140), width=1)
            page.draw_line((20, 110), (160, 110), width=1)
            for x, y, text in ((25, 44, '1'), (45, 44, 'Title'), (30, 100, 'Red'),
                               (30, 130, 'Green'), (170, 114, 'Power'), (25, 175, 'Read (p. 3)')):
                page.insert_text((x, y), text, fontsize=10)
            doc.new_page(width=400, height=500).insert_text((30, 60), 'Duplicate')
            doc.new_page(width=400, height=500).insert_text((30, 60), 'Next')
            doc[0].insert_link({'kind': fitz.LINK_GOTO, 'from': doc[0].search_for('Read (p. 3)')[0],
                                'page': 2, 'to': fitz.Point(0, 60)})
            doc.set_toc([[1, 'Title', 1], [2, 'Next', 3]])
            doc.save(self.source)
        self.translations = {'title': 'Панель', 'red': 'Красный', 'green': 'Зелёный',
                             'power': 'Питание', 'link': 'См. (стр. 3 оригинала)', 'next': 'Далее'}
        fragments = {}
        with fitz.open(self.source) as doc:
            for key, text, number in [('badge', '1', 1), ('title', 'Title', 1), ('red', 'Red', 1),
                                      ('green', 'Green', 1), ('power', 'Power', 1),
                                      ('link', 'Read (p. 3)', 1), ('dup', 'Duplicate', 2), ('next', 'Next', 3)]:
                fragments[key] = {'text': text, 'box': list(doc[number-1].search_for(text)[0]), 'page': number}
        self.decisions = {k: {'action': 'duplicate' if k == 'dup' else 'translate' if k in self.translations
                              else 'preserve'} for k in fragments}
        self.trial = Trial('Guide', '', [
            {'id': 'heading', 'kind': 'heading', 'ids': ['badge', 'title']},
            {'id': 'table', 'kind': 'table', 'ids': ['red', 'power', 'green'],
             'rows': [['red', 'power'], ['green', None]]},
            {'id': 'body', 'kind': 'body', 'ids': ['link', 'next']},
        ], [], [{'id': 'dup', 'english_ids': ['next'], 'verified': True}], fragments,
            [[{'fragment_id': k} for k in self.translations]])

    def test_keeps_badge_merged_cell_geometry_outline_and_link(self):
        regions = render_native_edition(self.source, self.output, self.trial, self.translations, self.decisions)
        by_id = {row['id']: row for row in regions}
        with fitz.open(self.source) as before, fitz.open(self.output) as doc:
            self.assertEqual(len(doc), 2)
            self.assertEqual(doc[0].rect, before[0].rect)
            self.assertEqual(doc.get_toc(), [[1, 'Title', 1], [2, 'Next', 2]])
            link, = doc[0].get_links()
            self.assertEqual((link['page'], link['to']), (1, fitz.Point(0, 60)))
            self.assertIn('См. (стр. 2)', doc[0].get_text())
            self.assertEqual(by_id['link']['internal_link']['output_target']['id'], 'next')
            self.assertEqual(by_id['link']['internal_link']['source_target']['page'], 3)
            for clip in [(18, 29, 40, 51), (18, 79, 352, 84), (158, 79, 162, 141), (18, 108, 161, 112)]:
                rect = fitz.Rect(clip)
                self.assertEqual(before[0].get_pixmap(clip=rect).samples, doc[0].get_pixmap(clip=rect).samples)
            self.assertGreater(by_id['power']['box'][0], 160)
            self.assertLess(by_id['green']['box'][2], 160)

    def test_overflow_does_not_publish_or_overwrite(self):
        self.output.write_bytes(b'previous')
        with self.assertRaisesRegex(NativeLayoutError, 'power'):
            render_native_edition(self.source, self.output, self.trial,
                                  {**self.translations, 'power': 'Длинный текст ' * 200}, self.decisions)
        self.assertEqual(self.output.read_bytes(), b'previous')

    def test_deferred_page_still_plans_independent_page_without_publishing(self):
        self.output.write_bytes(b'previous')
        regions, cache, error = native.assemble_native_pass(
            self.source, self.output, self.trial, {**self.translations, 'power': 'Длинный текст ' * 200},
            self.decisions, {}, deferred_pages={1})
        self.assertIsNone(regions)
        self.assertIsNone(error)
        self.assertEqual(set(cache), {3})
        self.assertEqual(self.output.read_bytes(), b'previous')

    def test_successful_page_plan_survives_a_worker_round_trip(self):
        first = native.assemble_native_pass(self.source, self.output, self.trial,
            {**self.translations, 'next': 'Слишком длинный текст ' * 200}, self.decisions, {})
        regions, cache, error = pickle.loads(pickle.dumps(first))
        self.assertIsNone(regions)
        self.assertIn('next', error)
        self.assertEqual(set(cache), {1})
        planned_pages = []
        plan = native.page_plan

        def track_page(page, *args, **kwargs):
            planned_pages.append(page.number)
            return plan(page, *args, **kwargs)

        with patch.object(native, 'page_plan', side_effect=track_page):
            regions, _, error = native.assemble_native_pass(
                self.source, self.output, self.trial, self.translations, self.decisions, cache)
        self.assertIsNone(error)
        self.assertTrue(regions)
        self.assertEqual(planned_pages, [2])

    def test_unsupported_rotation_is_detected_before_translation(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=200)
            start = fitz.Point(45, 150)
            page.insert_text(start, '23.3 cm', morph=(start, fitz.Matrix(35)))
            box = list(page.search_for('23.3 cm')[0])
            doc.save(self.output)
        with self.assertRaisesRegex(NativeLayoutError, 'dimension.*стр. 1'):
            native.check_native_text_directions(self.output, {'dimension': {'page': 1, 'box': box}})

    def test_right_angle_dimension_keeps_direction_and_nearby_rule(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=200)
            page.draw_line((83, 80), (83, 155))
            page.insert_text((75, 145), '23.3 cm', rotate=90, fontsize=11)
            page.insert_text((130, 100), 'WX8A')
            fragment = {'page': 1, 'box': list(page.search_for('23.3 cm')[0]), 'text': '23.3 cm'}
            doc.save(self.output)
        self.output.replace(self.source)
        trial = Trial('Guide', '', [{'id': 'body', 'kind': 'body', 'ids': ['dimension']}],
                      [], [], {'dimension': fragment}, [[{'fragment_id': 'dimension'}]])
        native.check_native_text_directions(self.source, trial.fragments)
        row, = render_native_edition(self.source, self.output, trial, {'dimension': '23,3 см'},
                                     {'dimension': {'action': 'translate'}})
        self.assertEqual(row['rotation'], 90)
        with fitz.open(self.output) as output, fitz.open(self.source) as source:
            self.assertIn('23,3 см', output[0].get_text())
            self.assertIn('WX8A', output[0].get_text())
            self.assertEqual(output[0].get_drawings(), source[0].get_drawings())

    def test_repeated_glyphs_at_the_same_position_belong_to_one_block(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=200)
            page.insert_text((45, 52), '...')
            page.insert_text((45, 52), '...')
            chars = native.glyphs(page)
            box = list(native.bounds(char.box for char in chars))
            text = ''.join(char.text for char in chars)
            fonts = {key: fitz.Font(fontfile=str(path)) for key, path in FONT_FILES.items()}
            planned, removed, unchanged = native.page_plan(
                page, {'leader': {'box': box, 'text': text}}, {'leader': '·'}, fonts, {})
            page = native.draw_page(page, planned, removed, unchanged)
            self.assertEqual(page.get_text().strip(), '·')

    def test_repeated_heading_uses_the_cached_translation_on_both_pages(self):
        with fitz.open() as doc:
            fragments = {}
            for number, key in enumerate(('heading', 'running-heading'), 1):
                page = doc.new_page(width=400, height=500)
                page.insert_text((50, 40), 'Panel descriptions', fontsize=12)
                fragments[key] = {'page': number, 'text': 'Panel descriptions',
                                  'box': list(page.search_for('Panel descriptions')[0])}
            doc.save(self.output)
        self.output.replace(self.source)
        fragments['running-heading']['translation_from'] = 'heading'
        groups = [{'id': key, 'kind': 'heading', 'ids': [key]} for key in fragments]
        decisions = {key: {'action': 'translate'} for key in fragments}
        blocks = needed_blocks(groups, fragments, decisions)
        self.assertEqual([row['id'] for row in blocks], ['heading'])
        trial = Trial('Guide', '', groups, [], [], fragments, [[{'fragment_id': 'heading'}]])

        regions = render_native_edition(self.source, self.output, trial, {'heading': 'Описание панелей'}, decisions)

        self.assertEqual([row['text'] for row in regions], ['Описание панелей', 'Описание панелей'])
        with fitz.open(self.output) as doc:
            self.assertEqual([page.get_text().strip() for page in doc], ['Описание панелей', 'Описание панелей'])

    def test_mixed_page_duplicate_requires_local_exclusion(self):
        decisions = {**self.decisions, 'badge': {'action': 'duplicate'}}
        with self.assertRaisesRegex(NativeLayoutError, 'badge'):
            render_native_edition(self.source, self.output, self.trial, self.translations, decisions)
        self.assertFalse(self.output.exists())

    def test_mixed_page_removes_only_the_verified_native_duplicate(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=200)
            page.draw_rect((20, 20, 380, 60), fill=(.8, .9, .8))
            page.insert_text((40, 44), 'Next', fontsize=12)
            page.insert_text((235, 44), 'Avanti', fontsize=12)
            page.insert_text((40, 100), 'Keep this', fontsize=12)
            fragments = {key: {'page': 1, 'text': text, 'box': list(page.search_for(text)[0])}
                         for key, text in [('en', 'Next'), ('it', 'Avanti'), ('keep', 'Keep this')]}
            doc.save(self.output)
        self.output.replace(self.source)
        trial = Trial('Guide', '', [{'id': 'heading', 'kind': 'heading', 'ids': ['en', 'keep']}], [],
                      [{'id': 'it', 'english_ids': ['en'], 'verified': True}], fragments,
                      [[{'fragment_id': 'en'}]])
        decisions = {'en': {'action': 'translate'}, 'keep': {'action': 'preserve'},
                     'it': {'action': 'duplicate', 'equivalent_ids': ['en']}}
        render_native_edition(self.source, self.output, trial, {'en': 'Далее'}, decisions)
        with fitz.open(self.source) as original, fitz.open(self.output) as result:
            text = result[0].get_text()
            self.assertIn('Далее', text)
            self.assertIn('Keep this', text)
            self.assertNotIn('Avanti', text)
            self.assertEqual(result[0].get_drawings(), original[0].get_drawings())

    def test_raster_caption_uses_blank_space_and_does_not_append_a_page(self):
        label_box = fitz.Rect(35, 55, 95, 75)
        picture = Image.new('RGB', (180, 60), '#333333')
        ImageDraw.Draw(picture).text((40, 20), 'POWER', fill='white')
        stream = BytesIO()
        picture.save(stream, 'PNG')
        fragments = {}
        with fitz.open() as doc:
            for number, key in enumerate(('free', 'dense'), 1):
                page = doc.new_page(width=400, height=250)
                if key == 'dense':
                    page.draw_rect(page.rect, color=None, fill=(.75, .75, .75))
                page.insert_image(label_box, stream=stream.getvalue())
                fragments[key] = {'page': number, 'text': 'POWER', 'box': list(label_box), 'visual': True}
            doc.save(self.output)
        self.output.replace(self.source)
        trial = Trial('Guide', '', [{'id': 'free', 'kind': 'body', 'ids': ['free']}],
                      [], [], fragments, [[{'fragment_id': 'free'}]])
        rows = render_native_edition(self.source, self.output, trial, {'free': 'Питание'},
                                     {'free': {'action': 'translate'}})
        self.assertEqual([row['output_page'] for row in rows], [1])
        with fitz.open(self.source) as source, fitz.open(self.output) as output:
            self.assertEqual(len(output), 1)
            self.assertEqual(source[0].get_pixmap(clip=label_box).samples, output[0].get_pixmap(clip=label_box).samples)
            self.assertIn('«POWER» — Питание', output[0].get_text())
        delivered = self.output.read_bytes()
        trial = Trial('Guide', '', [{'id': 'dense', 'kind': 'body', 'ids': ['dense']}],
                      [], [], fragments, [[{'fragment_id': 'dense'}]])
        with self.assertRaisesRegex(NativeLayoutError, 'dense.*нет свободного места'):
            render_native_edition(self.source, self.output, trial, {'dense': 'Питание'},
                                  {'dense': {'action': 'translate'}})
        self.assertEqual(self.output.read_bytes(), delivered)

    def test_raster_caption_abbreviates_a_panel_label_but_keeps_the_full_warning(self):
        self.assertEqual(raster_caption({'text': 'ON'}, 'Включено'), '«ON» — Вкл.')
        warning = 'Предупреждение. Перед подключением отключите питание. Не вскрывать корпус.'
        self.assertEqual(raster_caption({'text': 'Warning. Disconnect power before connecting. Do not open.'}, warning),
                         warning)

    def test_graphic_damage_blocks_candidate(self):
        draw = native.draw_page

        def damaged(*args):
            page = draw(*args)
            page.draw_rect((205, 205, 260, 235), fill=(0, 0, 0))
            return page

        with patch.object(native, 'draw_page', side_effect=damaged), self.assertRaisesRegex(
                NativeLayoutError, 'вне заменяемого текста'):
            render_native_edition(self.source, self.output, self.trial, self.translations, self.decisions)
        self.assertFalse(self.output.exists())

    def test_reviewed_bluetooth_finding_requires_every_cited_glyph_to_match(self):
        signature = hashlib.sha256(self.source.read_bytes()).hexdigest()
        issue = 'Bluetooth icons look missing in both steps.'
        finding = {'id': 'step1', 'severity': 'critical', 'repair': 'none', 'issue': issue,
                   'source_page': 1, 'output_page': 1}
        regions = [{'id': key, 'source_page': 1, 'output_page': 1, 'source_box': [0, 0, 10, 10],
                    'source_icons': [{'text': 'Ġ', 'encoding': 'Ġ', 'box': [0, 0, 10, 10]}]}
                   for key in ('step1', 'step2')]
        glyph = (0, 0), Image.new('L', (3, 3), 255)
        rules = {signature: {('step1', issue): ('step1', 'step2')}}
        with patch.dict(native.REVIEWED_BLUETOOTH_FINDINGS, rules), patch.object(native, 'bluetooth_mask') as mask:
            mask.side_effect = [glyph, glyph, glyph, None]
            self.assertEqual(native.reviewed_bluetooth_findings(self.source, self.source, regions, [finding]), [])
            mask.side_effect = [glyph] * 4
            other = {**finding, 'issue': 'A sentence is missing.'}
            self.assertEqual(native.reviewed_bluetooth_findings(self.source, self.source, regions, [finding, other]),
                             [finding])

    def test_combined_step_and_label_keeps_marker_and_green_backing(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=220)
            page.draw_rect((20, 25, 34, 39), color=None, fill=(1, .5, 0))
            page.draw_rect((20, 62, 53, 76), color=None, fill=(.1, .5, .3))
            page.insert_text((24, 35), '10', color=(1, 1, 1), fontsize=8)
            page.insert_text((41, 35), 'Press the button.', fontsize=9)
            page.insert_text((24, 72), 'MEMO', color=(1, 1, 1), fontsize=8, fontname='hebo')
            marker = page.search_for('10')[0]
            fragments = {'step': {'text': '10' + chr(10) + 'Press the button.', 'page': 1,
                                  'box': list(marker | page.search_for('Press the button.')[0])},
                         'note': {'text': 'MEMO', 'page': 1, 'box': list(page.search_for('MEMO')[0])}}
            doc.save(self.source)
        trial = Trial('Guide', '', [{'id': 'body', 'ids': list(fragments)}], [], [], fragments,
                      [[{'fragment_id': key} for key in fragments]])
        regions = render_native_edition(self.source, self.output, trial,
                    {'step': '10' + chr(10) + 'Нажмите кнопку.', 'note': 'ПРИМЕЧАНИЕ'},
                    {key: {'action': 'translate'} for key in fragments})
        step, note = regions
        self.assertEqual(step['preserved_step']['box'], list(marker))
        self.assertGreater(step['box'][0], 34)
        self.assertEqual(note['text'], 'Прим.')
        with fitz.open(self.source) as before, fitz.open(self.output) as after:
            clip = fitz.Rect(20, 25, 34, 39)
            self.assertEqual(before[0].get_pixmap(clip=clip).samples, after[0].get_pixmap(clip=clip).samples)
            self.assertEqual([d['fill'] for d in before[0].get_drawings()],
                             [d['fill'] for d in after[0].get_drawings()])

    def test_reuses_source_glyph_after_its_only_font_use_is_removed(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=220)
            fontfile = str(FONT_FILES['PT'])
            cid = fitz.Font(fontfile=fontfile).has_glyph(ord('X'))
            xref = page.insert_font(fontname='OriginalIcon', fontfile=fontfile)
            page.insert_text((40, 50), 'Display:', fontsize=10)
            page.insert_text((94, 50), 'X', fontname='OriginalIcon', fontsize=10)
            cmap = int(doc.xref_get_key(xref, 'ToUnicode')[1].split()[0])
            nl = chr(10)
            doc.update_stream(cmap, nl.join(['1 begincodespacerange <0000> <FFFF> endcodespacerange',
                                             f'1 beginbfchar <{cid:04X}> <3007> endbfchar', '']).encode('ascii'))
            doc.save(self.source)
        with fitz.open(self.source) as doc:
            box = list(doc[0].search_for('Display:')[0] | doc[0].search_for('〇')[0])
        trial = Trial('Guide', '', [{'id': 'body', 'ids': ['display']}], [], [],
                      {'display': {'text': 'Display: 〇', 'page': 1, 'box': box}},
                      [[{'fragment_id': 'display'}]])
        row, = render_native_edition(self.source, self.output, trial, {'display': 'Экран: 〇'},
                                     {'display': {'action': 'translate'}})
        self.assertEqual(row['source_icons'][0]['text'], '〇')
        with fitz.open(self.output) as doc:
            self.assertIn('Экран: 〇', doc[0].get_text())
            self.assertTrue(any(code == ord('〇') and glyph > 0 for span in doc[0].get_texttrace()
                                for code, glyph, _, _ in span['chars']))
        signature = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with patch.dict(native.UNREADABLE_CIRCLES, {signature: {'display'}}):
            row, = render_native_edition(self.source, self.output, trial, {'display': 'Экран: 〇'},
                                         {'display': {'action': 'translate'}})
        self.assertNotIn('source_icons', row)
        with fitz.open(self.output) as doc:
            self.assertIn('Экран: 〇', doc[0].get_text())
            circle, = [span for span in doc[0].get_texttrace()
                       if any(code == ord('〇') for code, _, _, _ in span['chars'])]
            self.assertIn('Droid Sans Fallback', circle['font'])

    def test_long_heading_fills_its_empty_band_without_moving_the_rule(self):
        with fitz.open() as doc:
            page = doc.new_page(width=450, height=220)
            page.insert_text((40, 42), 'Errors', fontsize=20, fontname='hebo')
            page.draw_line((40, 50), (410, 50), width=1)
            fragments = {'title': {'text': 'Errors', 'page': 1, 'box': list(page.search_for('Errors')[0])}}
            doc.save(self.source)
        trial = Trial('Guide', '', [{'id': 'heading', 'kind': 'heading', 'ids': ['title']}], [], [], fragments,
                      [[{'fragment_id': 'title'}]])
        title = 'Поиск и устранение неисправностей'
        region, = render_native_edition(self.source, self.output, trial, {'title': title},
                                        {'title': {'action': 'translate'}})
        self.assertLess(region['box'][3], 50)
        with fitz.open(self.output) as doc:
            self.assertEqual(doc[0].get_text().strip(), title)

    def test_note_uses_aligned_separator_width_without_shrinking_or_crossing_neighbors(self):
        translations = {'note': 'Чтобы отменить сопряжение, нажмите и удерживайте эту кнопку.'}
        decisions = {'note': {'action': 'translate'}}
        rule = fitz.Rect(29, 88, 391, 94)
        for kind, neighbor in (('body', False), ('table', False), ('body', True)):
            with self.subTest(kind=kind, neighbor=neighbor):
                with fitz.open() as doc:
                    page = doc.new_page(width=420, height=180)
                    page.insert_text((30, 60), 'Hold to unpair.', fontsize=9)
                    page.insert_text((30, 77), 'Then delete registration data.', fontsize=9)
                    page.draw_line((30, 90), (390, 90))
                    if neighbor:
                        page.insert_text((170, 60), 'Other column', fontsize=9)
                    fragments = {'note': {'text': 'Hold to unpair.', 'page': 1,
                                          'box': list(page.search_for('Hold to unpair.')[0])}}
                    doc.save(self.source)
                    rule_pixels = page.get_pixmap(clip=rule).samples
                trial = Trial('Guide', '', [{'id': 'block', 'kind': kind, 'ids': ['note']}], [], [],
                              fragments, [[{'fragment_id': 'note'}]])
                if kind == 'table' or neighbor:
                    with self.assertRaisesRegex(NativeLayoutError, 'note'):
                        render_native_edition(self.source, self.output, trial, translations, decisions)
                    self.assertFalse(self.output.exists())
                else:
                    row, = render_native_edition(self.source, self.output, trial, translations, decisions)
                    self.assertGreater(row['box'][2], fragments['note']['box'][2] + 55)
                    with fitz.open(self.output) as doc:
                        page = doc[0]
                        self.assertEqual(page.get_pixmap(clip=rule).samples, rule_pixels)
                        spans = [span for block in page.get_text('dict')['blocks']
                                 for line in block['lines'] for span in line['spans']]
                        self.assertEqual({span['text']: span['size'] for span in spans if span['text'].strip()},
                                         {'Then delete registration data.': 9, translations['note']: 9})
                    self.output.unlink()

    def test_reflows_explicit_paragraph_splits_and_keeps_each_id(self):
        with fitz.open() as doc:
            page = doc.new_page(width=250, height=150)
            originals = {'line1': 'Charge the battery regularly even when',
                         'line2': 'you do not use it.', 'next': 'Next block'}
            fragments = {}
            for i, (key, text) in enumerate(originals.items()):
                page.insert_text((25, [50, 63, 86][i]), text, fontsize=10)
                fragments[key] = {'text': text, 'page': 1, 'box': list(page.search_for(text)[0])}
                if i < 2:
                    fragments[key].update(parent_id='paragraph', source_line_range=[i+1, i+1])
            page.draw_line((25, 74), (240, 74))
            doc.save(self.source)
        translations = {'line1': 'Регулярно заряжайте встроенный аккумулятор, даже когда',
                        'line2': 'он не используется.', 'next': 'Следующий блок'}
        groups = [{'id': 'prose', 'kind': 'body', 'ids': list(fragments)}]
        trial = Trial('Guide', '', groups, [], [], fragments, [[{'fragment_id': k} for k in translations]])
        decisions = {k: {'action': 'translate'} for k in translations}
        rows = render_native_edition(self.source, self.output, trial, translations, decisions)
        self.assertEqual({row['id']: row['text'] for row in rows}, translations)
        first, second, following = rows
        self.assertGreater(second['box'][0], first['box'][0])  # Same line as the tail of line1.
        self.assertLess(second['box'][3], 74)
        self.assertEqual(len(first['text_boxes']), 2)
        self.assertEqual(len(second['text_boxes']), 1)
        manifest, _ = native_visual_pairs(self.source, self.output, rows, trial)
        self.assertEqual(manifest[0]['regions'][0]['output_text_boxes'], first['text_boxes'])
        self.assertGreater(following['box'][1], 74)
        with fitz.open(self.output) as doc:
            page = doc[0]
            self.assertEqual(native.normalize(page.get_text()), ' '.join(translations.values()))
            spans = [span for block in page.get_text('dict')['blocks'] for line in block['lines']
                     for span in line['spans']]
            self.assertTrue(all(abs(span['size'] - 10) < .01 for span in spans))
        # Identical-looking lines in separate plan groups must not be combined.
        trial = Trial('Guide', '', [{'id': k, 'kind': 'body', 'ids': [k]} for k in translations],
                      [], [], fragments, trial.batches)
        with self.assertRaisesRegex(native.NativeLayoutError, 'line1:.*не помещается'):
            render_native_edition(self.source, self.output, trial, translations, decisions)
        compacted = {**translations, 'line1': 'Регулярно заряжайте встроенную батарею, даже если'}
        separate = render_native_edition(self.source, self.output, trial, compacted, decisions)
        self.assertAlmostEqual(separate[0]['box'][0], separate[1]['box'][0], places=2)

    def test_warning_reflows_hanging_continuation_and_keeps_separate_items(self):
        with fitz.open() as doc:
            page = doc.new_page(width=250, height=150)
            fragments = {}
            mark_boxes = []
            for key, y, body, marked in (('first', 50, 'Charge the battery regularly even when', True),
                                         ('tail', 63, 'you do not use it.', False),
                                         ('second', 83, 'Always unplug.', True)):
                box = fitz.Rect()
                if marked:
                    page.insert_text((25, y), '•', fontsize=10, fontname='SourcePT',
                                     fontfile=str(FONT_FILES['PT']))
                    mark = page.search_for('•')[-1]
                    mark_boxes.append(mark)
                    box |= mark
                page.insert_text((35, y), body, fontsize=10)
                box |= page.search_for(body)[0]
                fragments[key] = {'text': ('• ' if marked else '') + body, 'page': 1, 'box': list(box)}
            page.draw_line((25, 94), (235, 94))
            clips = [*mark_boxes, fitz.Rect(24, 92, 236, 96)]
            pixels = [page.get_pixmap(clip=clip).samples for clip in clips]
            doc.save(self.source)
        translations = {'first': '• Регулярно заряжайте встроенный аккумулятор, даже когда',
                        'tail': 'он не используется.', 'second': '• Всегда отключайте питание.'}
        groups = [{'id': 'warning', 'kind': 'warning', 'ids': list(translations)}]
        trial = Trial('Guide', '', groups, [], [], fragments, [[{'fragment_id': k} for k in translations]])
        decisions = {k: {'action': 'translate'} for k in translations}
        first, tail, second = render_native_edition(self.source, self.output, trial, translations, decisions)
        self.assertEqual({row['id']: row['text'] for row in (first, tail, second)}, translations)
        self.assertEqual(first['text_boxes'][0], list(mark_boxes[0]))
        self.assertEqual(second['text_boxes'][0], list(mark_boxes[1]))
        self.assertAlmostEqual(first['text_boxes'][1][0], first['text_boxes'][2][0], places=2)
        self.assertGreater(tail['box'][0], first['text_boxes'][2][0])
        self.assertLess(tail['box'][3], second['box'][1])
        with fitz.open(self.output) as doc:
            self.assertEqual([doc[0].get_pixmap(clip=clip).samples for clip in clips], pixels)
            self.assertNotIn('you do not use it', doc[0].get_text())
            spans = [span for block in doc[0].get_text('dict')['blocks'] for line in block['lines']
                     for span in line['spans']]
            self.assertTrue(all(abs(span['size'] - 10) < .01 for span in spans))
        with self.assertRaisesRegex(NativeLayoutError, 'first:.*маркер'):
            render_native_edition(self.source, self.output, trial,
                                  {**translations, 'first': translations['first'][2:]}, decisions)

    def test_wraps_partial_internal_link_without_linking_the_intro(self):
        with fitz.open() as doc:
            page = doc.new_page(width=310, height=180)
            page.draw_line((25, 38), (288, 38))
            page.draw_line((25, 67), (288, 67))
            parts = ('Use this button. See ', 'Bluetooth audio', ' (p. 2)')
            font = fitz.Font('helv')
            x = 25
            anchors = []
            for i, part in enumerate(parts):
                page.insert_text((x, 56), part, fontsize=10, color=(0, .3, .7) if i else (0, 0, 0))
                right = x + font.text_length(part, fontsize=10)
                anchors.append(fitz.Rect(x, 45, right, 59))
                x = right
            original = ''.join(parts)
            fragments = {'link': {'text': original, 'page': 1, 'box': list(page.search_for(original)[0])}}
            doc.new_page(width=310, height=180).insert_text((25, 40), 'Bluetooth audio')
            fragments['target'] = {'text': 'Bluetooth audio', 'page': 2,
                                   'box': list(doc[1].search_for('Bluetooth audio')[0])}
            for anchor in anchors[1:]:
                doc[0].insert_link({'kind': fitz.LINK_GOTO, 'from': anchor,
                                    'page': 1, 'to': fitz.Point(25, 40)})
            doc.save(self.source)
        trial = Trial('Guide', '', [{'id': 'body', 'kind': 'body', 'ids': ['link', 'target']}], [], [], fragments,
                      [[{'fragment_id': 'link'}]])
        translation = ('Для воспроизведения нажмите кнопку. См. раздел '
                       '«Прослушивание аудио с мобильного устройства по Bluetooth» (стр. 2 оригинала)')
        row, _ = render_native_edition(self.source, self.output, trial, {'link': translation},
                                     {'link': {'action': 'translate'}})
        info = row['internal_link']
        self.assertEqual(len(info['boxes']), 2)
        self.assertGreater(info['boxes'][0][0], row['box'][0])
        self.assertGreater(info['boxes'][0][1], 38)
        self.assertLess(info['boxes'][1][3], 67)
        manifest, _ = native_visual_pairs(self.source, self.output, [row], trial)
        self.assertEqual(manifest[0]['regions'][0]['internal_link']['click_boxes'], info['boxes'])
        with fitz.open(self.output) as doc:
            page = doc[0]
            self.assertEqual(native.normalize(page.get_text()), translation.replace(' оригинала', ''))
            links = sorted(page.get_links(), key=lambda link: link['from'].y0)
            self.assertEqual(len(links), 2)
            for link in links:
                self.assertEqual((link['page'], link['to']), (1, fitz.Point(25, 40)))
            self.assertLessEqual(info['boxes'][0][3], info['boxes'][1][1])
            chars = native.glyphs(page)
            active = ''.join(c.text for link in links for c in chars
                             if (c.box.tl + c.box.br) / 2 in link['from'])
            self.assertEqual(active, '«ПрослушиваниеаудиосмобильногоустройствапоBluetooth»(стр.2)')
        # Do not guess which wording to activate when the reference is absent.
        with self.assertRaisesRegex(NativeLayoutError, 'однозначная область ссылки'):
            render_native_edition(self.source, self.output, trial, {'link': 'Нажмите кнопку.'},
                                  {'link': {'action': 'translate'}})

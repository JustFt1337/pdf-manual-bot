from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import hashlib

import pymupdf as fitz

from manualbot import native_edition as native
from manualbot.trial_pdf import visual_pairs
from manualbot.trial_plan import Trial


class RasterNoteTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source, self.output = (Path(tmp.name) / name for name in ('source.pdf', 'result.pdf'))
        self.anchor = (39, 34, 67, 49)
        with fitz.open() as src, fitz.open() as art:
            illustration = art.new_page(width=50, height=25)
            illustration.insert_text((10, 16), 'ON')
            page = src.new_page(width=280, height=150)
            page.insert_image(fitz.Rect(30, 30, 80, 55), pixmap=illustration.get_pixmap())
            src.save(self.source)
        self.trial = Trial('Guide', '', [{'id': 'body', 'kind': 'body', 'ids': ['switch']}], [], [],
                           {'switch': {'text': 'ON', 'visual': True, 'page': 1, 'box': list(self.anchor)}},
                           [[{'fragment_id': 'switch'}]])
        self.digest = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def render(self):
        return native.render_native_edition(self.source, self.output, self.trial,
                                            {'switch': 'Вкл.'}, {'switch': {'action': 'translate'}})

    def test_russian_note_keeps_exact_raster_and_is_reported_for_review(self):
        with patch.dict(native.RASTER_NOTES, {self.digest: {'switch': (1, 'ON', self.anchor, (100, 33, 240, 50))}}):
            rows = self.render()
        self.assertEqual(rows[0]['text'], '«ON» — Вкл.')
        with fitz.open(self.source) as before, fitz.open(self.output) as after:
            clip = fitz.Rect(self.anchor)
            self.assertEqual(before[0].get_pixmap(clip=clip).samples, after[0].get_pixmap(clip=clip).samples)
        manifest, _ = visual_pairs(self.source, self.output, rows, self.trial)
        self.assertEqual(manifest[0]['regions'][0]['preserved_raster_label']['text'], 'ON')

    def test_reviewed_note_cannot_use_an_occupied_room(self):
        with patch.dict(native.RASTER_NOTES, {self.digest: {'switch': (1, 'ON', self.anchor, (68, 33, 240, 50))}}), \
                self.assertRaises(native.NativeLayoutError):
            self.render()
        self.assertFalse(self.output.exists())

    def test_automatic_note_cannot_use_an_empty_source_area(self):
        self.trial.fragments['switch']['box'] = [100, 35, 120, 50]
        with self.assertRaisesRegex(native.NativeLayoutError, 'нуждается в подтверждении'):
            self.render()
        self.assertFalse(self.output.exists())

    def test_anchor_candidates_use_pdf_bounds_and_reject_a_box_with_native_text(self):
        raster_box = fitz.Rect(30, 30, 80, 55)
        native_box = fitz.Rect(95, 30, 175, 55)
        with fitz.open(self.source) as doc:
            page = doc[0]
            page.draw_rect(native_box)
            page.insert_text((105, 46), 'CAUTION')
            doc.save(self.output)
        self.output.replace(self.source)
        choices, crops = native.raster_anchor_candidates(
            self.source, {'page': 1, 'box': [32, 58, 165, 68]}, limit=5)
        self.assertEqual(choices, [{'region_id': 'r1', 'box': list(raster_box), 'image': 2}])
        self.assertEqual(len(crops), 1)


class ImageMarginTest(TestCase):
    def test_prose_can_extend_into_white_image_margin_but_not_over_artwork(self):
        translation = 'Используйте кнопку для переключения между режимами.'
        fonts = {key: fitz.Font(fontfile=str(path)) for key, path in native.FONT_FILES.items()}
        for with_mark in (False, True):
            with self.subTest(with_mark=with_mark), fitz.open() as doc, fitz.open() as artwork:
                background = artwork.new_page(width=345, height=75)
                background.draw_rect(fitz.Rect(20, 6, 50, 20), fill=(0, 0, 0))
                if with_mark:
                    background.draw_rect(fitz.Rect(115, 60, 125, 70), fill=(0, 0, 0))
                page = doc.new_page(width=400, height=150)
                page.insert_image(fitz.Rect(15, 10, 360, 85), pixmap=background.get_pixmap())
                page.insert_text((40, 79), 'Change modes.', fontsize=9)
                original = 'Change modes.'
                entries = {'step': {'page': 1, 'text': original, 'box': list(page.search_for(original)[0])}}
                def plan():
                    return native.page_plan(page, entries, {'step': translation}, fonts, {}, prose={'step': 'body'})
                if with_mark:
                    with self.assertRaisesRegex(native.NativeLayoutError, 'нет свободного поля'):
                        plan()
                else:
                    clip = fitz.Rect(30, 10, 75, 35)
                    samples = page.get_pixmap(clip=clip).samples
                    planned, erase, untouched = plan()
                    self.assertEqual(planned['step']['size'], 9)
                    native.draw_page(page, planned, erase, untouched)
                    self.assertIn(translation, page.get_text())
                    self.assertEqual(page.get_pixmap(clip=clip).samples, samples)


class SourceBandTest(TestCase):
    def setUp(self):
        self.fonts = {name: fitz.Font(fontfile=str(path)) for name, path in native.FONT_FILES.items()}

    def test_stacked_card_label_extends_only_where_rendered_background_is_white(self):
        for with_mark in (False, True):
            with self.subTest(with_mark=with_mark), fitz.open() as doc:
                page = doc.new_page(width=260, height=150)
                page.draw_rect(fitz.Rect(64, 40, 210, 100), color=None, fill=(1, 1, 1))
                if with_mark:
                    page.draw_rect(fitz.Rect(102, 53, 103, 54), color=None, fill=(0, 0, 0))
                page.insert_text((60, 59), 'Bank 2', fontsize=12)
                box = list(page.search_for('Bank 2')[0])
                entries = {'bank': {'page': 1, 'box': box, 'text': 'Bank 2'}}
                args = (page, entries, {'bank': 'Банк № 2'}, self.fonts, {})
                if with_mark:
                    with self.assertRaisesRegex(native.NativeLayoutError, 'содержимое схемы'):
                        native.page_plan(*args, figure_labels={'bank': 'diagram'})
                else:
                    planned, erase, untouched = native.page_plan(*args, figure_labels={'bank': 'diagram'})
                    self.assertEqual(planned['bank']['size'], 12)
                    self.assertEqual(len(planned['bank']['rows']), 1)
                    native.draw_page(page, planned, erase, untouched)
                    self.assertEqual(page.get_text().strip(), 'Банк № 2')

    def test_figure_continuation_reflows_without_merging_separate_captions(self):
        for continuation in (False, True):
            with self.subTest(continuation=continuation), fitz.open() as doc:
                page = doc.new_page(width=250, height=150)
                page.draw_line((230, 36), (230, 74))
                texts = ['Charge the battery regularly even when', 'you do not use it.'] if continuation else [
                    'Battery.', 'Power supply.']
                entries = {}
                for i, text in enumerate(texts):
                    page.insert_text((25, 50 + i * 13), text, fontsize=10)
                    entries[i] = {'page': 1, 'box': list(page.search_for(text)[0]), 'text': text,
                                  'parent_id': 'block', 'source_line_range': [i, i]}
                translations = dict(enumerate(['Регулярно заряжайте встроенный аккумулятор, даже когда',
                                               'он не используется.'] if continuation else ['Батарея.', 'Питание.']))
                planned, _, _ = native.page_plan(page, entries, translations, self.fonts, {},
                                                  figure_labels={0: 'diagram', 1: 'diagram'})
                if continuation:
                    self.assertEqual(set(planned[0]['members']), {0, 1})
                    self.assertEqual(len(planned[0]['rows']), 2)
                else:
                    self.assertEqual(set(planned), {0, 1})

    def test_isolated_prose_uses_only_its_unoccupied_band(self):
        for with_rule in (False, True):
            with self.subTest(with_rule=with_rule), fitz.open() as doc:
                page = doc.new_page(width=395, height=150)
                page.insert_text((25, 50), 'The device pairs.', fontsize=9)
                if with_rule:
                    page.draw_line((126, 35), (126, 67))
                entries = {'text': {'page': 1, 'box': list(page.search_for('The device pairs.')[0]),
                                    'text': 'The device pairs.'}}
                args = (page, entries, {'text': 'Так оба ваших устройства устанавливают соединение по Bluetooth.'},
                        self.fonts, {})
                if with_rule:
                    with self.assertRaises(native.NativeLayoutError):
                        native.page_plan(*args, prose={'text': 'body'})
                else:
                    planned, _, _ = native.page_plan(*args, prose={'text': 'body'})
                    self.assertEqual(planned['text']['size'], 9)
                    self.assertEqual(len(planned['text']['rows']), 1)

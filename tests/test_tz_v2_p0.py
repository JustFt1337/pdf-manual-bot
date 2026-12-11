from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pymupdf as fitz

from manualbot import bot, full_edition as full
from manualbot.native_edition import insert_native_page
from manualbot.trial_plan import checked_duplicates
from manualbot.scoped_translation import source_signature, validate_translation
from manualbot.settings import MAX_SOURCE_BYTES, TELEGRAM_CLOUD_DOWNLOAD_BYTES


class InventoryIdentityTest(TestCase):
    def test_alchemix_proportions_are_relative_to_the_visible_page(self):
        bounds = fitz.Rect(0, 0, 500, 700)
        found = full.inventory_visual_box({'box': [.294, .264, .785, .459]}, bounds)
        for got, expected in zip(found, [147, 184.8, 392.5, 321.3]):
            self.assertAlmostEqual(got, expected, places=4)
        for value in ([-.01, 20, 130, 140], [600, 100, 630, 150], [40, 50, 30, 70]):
            with self.subTest(value=value):
                self.assertIsNone(full.inventory_visual_box({'box': value}, bounds))

    def test_alchemix_patch_keeps_old_ids_and_does_not_change_source(self):
        page = {'page': 4, 'size': [500, 700], 'fragments': []}
        inventory = {'page_count': 52, 'pages': [page]}
        previous = {'page': 4, 'note': 'English page', 'splits': [], 'blockers': ['Inspect tab'],
                    'extra': [{'kind': 'text', 'text': 'ENGLISH', 'box': [10, 10, 50, 24]},
                              {'kind': 'figure', 'text': 'Mixer', 'box': [60, 70, 150, 100]}]}
        saved = deepcopy(previous)
        issues, clips = [{'item': 1}], [{'clip': [5, 5, 60, 40]}]
        patch_reply = {'checks': [{'item': 1, 'status': 'resolved', 'observation': 'Gray tab reads ENGLISH.'}],
                       'blockers': [], 'edits': [{'id': 'p004-v001', 'patch': {'box': [10, 10, 55, 24]}}],
                       'append': []}
        result = full.patch_visual_inventory(deepcopy(patch_reply), page, inventory, previous, issues, clips)
        self.assertEqual([row['id'] for row in result['fragments']], ['p004-v001', 'p004-v002'])
        self.assertEqual(result['fragments'][0]['box'], [10, 10, 55, 24])
        self.assertEqual(previous, saved)
        patch_reply['edits'][0]['id'] = 'p004-v002'
        with self.assertRaises(ValueError):
            full.patch_visual_inventory(patch_reply, page, inventory, previous, issues, clips)

    def test_xr_preview_is_not_a_duplicate_proof_and_keeps_real_id(self):
        key = 'p010-v001'
        reply = {'id': key, 'equivalent': True, 'observation': 'Both crops include WiFi and Ethernet connections.'}
        self.assertEqual(full.graphic_preview_reply(reply, key)['id'], key)
        with self.assertRaises(ValueError):
            full.proof_reply(reply, {key})
        for bad in ({**reply, 'id': None}, {**reply, 'id': 'p010-v002'}, {**reply, 'observation': ' '}, {**reply, 'equivalent': 1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, key):
                full.graphic_preview_reply(bad, key)


class TelegramLimitsTest(TestCase):
    def test_local_api_is_explicit_and_does_not_use_proxy(self):
        local = bot._local_telegram_api('http://127.0.0.1:8081')
        self.assertTrue(local.is_local)
        with patch.object(bot, 'Bot') as factory, patch.object(bot, 'AiohttpSession') as session:
            bot._create_bot('token', '', local_api=local)
            session.assert_called_once_with(api=local)
            factory.assert_called_once_with('token', session=session.return_value)
            with self.assertRaises(ValueError):
                bot._create_bot('token', 'http://127.0.0.1:8080', local_api=local)
        for url in ('http://example.test:8081', 'http://localhost', 'http://user:secret@localhost:8081'):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, 'TELEGRAM_LOCAL_API_URL'):
                bot._local_telegram_api(url)

    def test_processor_can_open_and_hash_a_pdf_larger_than_cloud_download(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / 'large.pdf'
            with fitz.open() as doc:
                doc.new_page()
                doc.embfile_add('padding', b'\0')
                doc.save(source)
            # Place harmless leading whitespace within the parser's header
            # window, and store the large tail as a comment before EOF.
            data = source.read_bytes()
            source.write_bytes(data.replace(b'%%EOF', b'%' + b'x' * TELEGRAM_CLOUD_DOWNLOAD_BYTES + b'\n%%EOF'))
            self.assertLess(TELEGRAM_CLOUD_DOWNLOAD_BYTES, source.stat().st_size)
            self.assertLess(source.stat().st_size, MAX_SOURCE_BYTES)
            self.assertEqual(len(source_signature(source)), 64)
            with full._open(source) as doc:
                self.assertEqual(len(doc), 1)


class NativeTransparencyTest(TestCase):
    def test_device_cmyk_and_alpha_survive_copy_and_reopen(self):
        with fitz.open() as source, fitz.open() as result:
            page = source.new_page(width=100, height=100)
            page.draw_rect((10, 10, 70, 70), color=None, fill=(.1, .7, .4, .1), fill_opacity=.5)
            page.draw_rect((30, 30, 90, 90), color=None, fill=(.8, .2, .3, .1), fill_opacity=.5)
            group = source.get_new_xref()
            source.update_object(group, '<< /Type /Group /S /Transparency /CS /DeviceCMYK >>')
            source.xref_set_key(page.xref, 'Group', f'{group} 0 R')
            with fitz.open(stream=source.tobytes()) as original:
                insert_native_page(result, original[0])
                with fitz.open(stream=result.tobytes(garbage=3)) as saved:
                    transferred = saved[0]
                    self.assertEqual(saved.xref_get_key(transferred.xref, 'Group/CS')[1], '/DeviceCMYK')
                    for alpha in (False, True):
                        with self.subTest(alpha=alpha):
                            self.assertEqual(transferred.get_pixmap(alpha=alpha).samples,
                                             original[0].get_pixmap(alpha=alpha).samples)


class TranslationGateTest(TestCase):
    def test_hardware_markings_and_switch_order_must_survive(self):
        source = [{'id': 'switch', 'source': 'Set Effect Selection to OFF, then ON.'}]
        def result(text):
            return {'blocks': [{'id': 'switch', 'status': 'translated', 'translation': text}]}
        good = 'Установите Effect Selection в положение OFF, затем ON.'
        self.assertEqual(validate_translation(result(good), source), {'switch': good})
        with self.assertRaisesRegex(ValueError, 'OFF/ON'):
            validate_translation(result('Установите Effect Selection в положение ON, затем OFF.'), source)
        with self.assertRaisesRegex(ValueError, 'обозначения панели'):
            validate_translation(result('Установите переключатель эффектов в положение OFF, затем ON.'), source)

    def test_patch_only_changes_the_unique_matching_text(self):
        batch, current = [{'id': 'a'}], {'a': 'Сохраните настройку. Предел 50 В.'}
        reply = {'patches': [{'id': 'a', 'old': '50 В', 'new': '5 В'}]}
        self.assertEqual(full.proposed_text_patches(reply, batch, current)['blocks'][0]['translation'],
                         'Сохраните настройку. Предел 5 В.')
        for text in ('Предел 55 В.', 'Предел 50 В. Снова 50 В.'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'ровно один раз'):
                full.proposed_text_patches(reply, batch, {'a': text})


class DuplicateBindingTest(TestCase):
    def test_repeated_english_item_numbers_require_exact_source_lines(self):
        fragments = {'local': {'text': '1. Настройте чувствительность.'},
                     'english': {'text': 'Pitch\n1. Adjust pitch.\nSensitivity\n1. Adjust sensitivity.'}}
        scope = {'decisions': [{'id': 'local', 'action': 'duplicate', 'equivalent_ids': ['english']}]}
        item = {'number': 1, 'english_id': 'english'}
        link = {'id': 'local', 'evidence': 'The sensitivity instruction is the same.', 'items': [item]}
        with self.assertRaisesRegex(ValueError, 'привязку пункта'):
            checked_duplicates([link], scope, set(fragments), fragments)
        item['english_line'] = 3
        with self.assertRaisesRegex(ValueError, 'английскую строку'):
            checked_duplicates([link], scope, set(fragments), fragments)
        item['english_line'] = 4
        result = checked_duplicates([link], scope, set(fragments), fragments)
        self.assertEqual(result[0]['items'][0]['english_line'], 4)

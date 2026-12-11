import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import pymupdf as f

from manualbot import pdf
from manualbot.cache import BatchCache
from manualbot.preflight import select
from manualbot.language import concerns, protected
from manualbot.pdf import inspect, compose, _separate_columns
from manualbot.progress import Progress
from manualbot.settings import Footer, ApiSettings
from manualbot.translation import COMPACT, REVIEW, TRANSLATE, Translator, batches
from manualbot.types import Block, PagePlan


class Layout(unittest.TestCase):
    def test_bullet_continuation_and_copyright_are_accounted_for(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            with f.open() as doc:
                page = doc.new_page(width=460, height=310)
                page.insert_text((42, 75), '¹', fontsize=10)
                page.insert_text((53, 75), 'Make sure to turn the', fontsize=10)
                page.insert_text((53, 89), 'power off before service.', fontsize=10)
                page.insert_text((45, 220), '© 2025 Example Corporation', fontsize=10)
                doc.save(source)
            plan, = inspect(source)
            bullet, metadata = plan.blocks
            self.assertEqual(bullet.source, 'Make sure to turn the power off before service.')
            self.assertEqual(plan.preserved_spans['bullet'], [bullet.anchor])
            self.assertEqual((metadata.mode, metadata.keep_reason), ('keep', 'copyright_notice'))

    def test_translated_internal_reference_keeps_the_original_destination(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=560, height=300)
                doc.new_page(width=560, height=300)
                page = doc[0]
                x = 45
                parts = ('See the manual (', 'Setting up (p. 2)', ').')
                for i, part in enumerate(parts):
                    page.insert_text((x, 75), part, fontsize=10, color=(0, .3, .6) if i == 1 else (0, 0, 0))
                    end = x + f.get_text_length(part, fontsize=10)
                    if i == 1:
                        page.insert_link({'kind': f.LINK_GOTO, 'from': f.Rect(x, 63, end, 78),
                                          'page': 1, 'to': f.Point(30, 60)})
                    x = end
                doc.save(source)
            plans = inspect(source)
            block, = plans[0].blocks
            self.assertEqual(block.mode, 'appendix')
            report = compose(source, output, plans, {block.id: 'См. руководство (Настройка (стр. 3)).'})
            self.assertEqual(report.inline, 0)
            report = compose(source, output, plans, {block.id: 'См. руководство (Настройка (стр. 2)).'})
            self.assertEqual(report.inline, 1)
            with f.open(source) as original, f.open(output) as result:
                old, = original[0].get_links()
                new, = result[0].get_links()
                self.assertEqual((new['kind'], new['page'], new['to']), (old['kind'], old['page'], old['to']))
                self.assertNotEqual(new['from'], old['from'])
                text, = result[0].search_for('Настройка (стр. 2)')
                self.assertTrue(text in new['from'] + (-.1,-.1,.1,.1))

    def test_white_badge_uses_short_caption_inside_the_original_fill(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            fill = f.Rect(40, 60, 69, 73)
            with f.open() as doc:
                page = doc.new_page(width=400, height=300)
                page.draw_rect(fill, color=None, fill=(0, .3, .55))
                page.insert_text((44, 70), 'NOTE', fontsize=8.5, color=(1, 1, 1))
                doc.save(source)
            plans = inspect(source)
            block, = plans[0].blocks
            report = compose(source, output, plans, {block.id: 'Примечание'}, local_reflow=True)
            self.assertEqual((report.inline, report.local_layout_blocks), (1, 1))
            with f.open(output) as result:
                self.assertIn('Прим.', result[0].get_text(clip=fill))
                self.assertNotIn('NOTE', result[0].get_text())
                self.assertEqual(len(result[0].get_drawings()), 1)

    def test_render_failure_in_one_block_keeps_other_placements(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            with f.open() as doc:
                page = doc.new_page()
                page.insert_text((45, 80), 'Overview', fontsize=12)
                page.insert_text((45, 150), 'Filter', fontsize=12)
                doc.save(source)
            plans = inspect(source)
            good, bad = plans[0].blocks
            apply = pdf._apply

            def draw(page, placements):
                if any(block.id == bad.id for block, _, _ in placements):
                    raise RuntimeError('Could not render the second block')
                apply(page, placements)

            with patch.object(pdf, '_apply', side_effect=draw):
                report = compose(source, output, plans, {good.id: 'Обзор', bad.id: 'Фильтр'})
            self.assertEqual(report.inline, 1)
            self.assertEqual(report.overflow, {bad.id: 'Фильтр'})
            with f.open(output) as result:
                self.assertIn('Обзор', result[0].get_text())
                self.assertIn('Filter', result[0].get_text())

    def test_reflow_checks_visible_graphics_inside_obstacle_bounds(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            with f.open() as doc:
                for crosses_text in (False, True):
                    page = doc.new_page(width=400, height=300)
                    page.draw_rect(f.Rect(30, 50, 220, 100), color=(0, .3, .6), width=2)
                    if crosses_text:
                        page.draw_line((45, 74), (145, 74), color=(1, 0, 0), width=2)
                    page.insert_text((45, 80), 'Channel A', fontsize=12)
                doc.save(source)
            plans = inspect(source)
            translations = {b.id: 'Канал A' for plan in plans for b in plan.blocks}
            report = compose(source, output, plans, translations, local_reflow=True)
            self.assertEqual((report.inline, report.local_layout_blocks), (1, 1))
            self.assertEqual(set(report.overflow), {plans[1].blocks[0].id})
            with f.open(source) as original, f.open(output) as result:
                self.assertIn('Канал A', result[0].get_text())
                self.assertEqual(result[1].get_pixmap().samples, original[1].get_pixmap().samples)

    def test_number_badge_stays_original_while_step_is_translated(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=400, height=300)
                page.draw_rect(f.Rect(38, 66, 50, 84), color=None, fill=(.2, .3, .4))
                page.insert_text((41, 80), '1', fontsize=12, color=(1, 1, 1))
                page.insert_text((55, 80), 'Switch off the power.', fontsize=12, color=(0, .33, .56))
                doc.save(source)
            plans = inspect(source)
            block, = plans[0].blocks
            self.assertEqual(block.source, 'Switch off the power.')
            self.assertEqual(block.mode, 'inline')
            self.assertEqual(plans[0].preserved_spans['step_badge'], [block.anchor])
            report = compose(source, output, plans, {block.id: 'Выключите питание.'})
            self.assertEqual(report.inline, 1)
            with f.open(source) as original, f.open(output) as result:
                badge = f.Rect(37, 65, 51, 85)
                self.assertEqual(original[0].get_pixmap(clip=badge).samples, result[0].get_pixmap(clip=badge).samples)

    def test_centered_cover_title_keeps_its_axis(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            title = 'User Guide'
            with f.open() as doc:
                page = doc.new_page(width=400, height=300)
                width = f.get_text_length(title, fontsize=12)
                page.insert_text((200-width/2, 120), title, fontsize=12)
                doc.save(source)
            plans = inspect(source)
            block, = plans[0].blocks
            self.assertTrue(block.centered)
            text = 'Руководство пользователя'
            report = compose(source, output, plans, {block.id: text})
            self.assertEqual(report.inline, 1)
            with f.open(output) as doc:
                rect, = doc[0].search_for(text)
                self.assertAlmostEqual((rect.x0 + rect.x1)/2, 200, places=1)

    def test_standalone_url_in_prose_block_stays_clickable(self):
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('source.pdf', 'translated.pdf'))
            english = 'Read more about the device.'
            url = 'https://example.org/manual'
            translation = 'Подробнее об устройстве.'
            with f.open() as doc:
                page = doc.new_page(width=400, height=300)
                page.insert_text((45, 80), f'{english}\n{url}', fontsize=10)
                url_box, = page.search_for(url)
                page.insert_link({'kind': f.LINK_URI, 'from': url_box, 'uri': url})
                doc.save(source)
            with f.open(source) as doc:
                self.assertEqual(len(doc[0].get_text('blocks')), 1)
            plans = inspect(source)
            block, = plans[0].blocks
            self.assertEqual((block.source, block.mode), (english, 'inline'))
            report = compose(source, output, plans, {block.id: translation})
            self.assertEqual((report.inline, report.issues), (1, []))
            with f.open(source) as original, f.open(output) as result:
                self.assertIn(translation, result[0].get_text())
                self.assertNotIn(english, result[0].get_text())
                self.assertIn(url, result[0].get_text())
                self.assertEqual(result[0].get_links()[0]['uri'], url)
                self.assertEqual(result[0].get_links()[0]['from'], original[0].get_links()[0]['from'])
                self.assertEqual(result[0].get_pixmap(clip=url_box).samples,
                                 original[0].get_pixmap(clip=url_box).samples)

    def test_column_split_keeps_table_headers_and_footer_paragraphs_separate(self):
        def line(box):
            return {'dir': (1, 0), 'bbox': box}

        left = line((40, 100, 125, 108))
        right = line((160, 100, 250, 108))
        continuation = line((160, 110, 230, 118))
        self.assertEqual(_separate_columns([left, right, continuation]), [[left], [right, continuation]])
        later = line((160, 120, 250, 128))
        self.assertEqual(_separate_columns([left, later]), [[left, later]])
        caption1 = line((40, 100, 113, 112))
        caption2 = line((130.7, 100, 181, 112))
        self.assertEqual(_separate_columns([caption1, caption2]), [[caption1], [caption2]])

    def test_opaque_full_page_background_hides_earlier_vector_obstacles(self):
        with TemporaryDirectory() as directory:
            src = Path(directory) / 'source.pdf'
            out = Path(directory) / 'translated.pdf'
            with f.open() as doc:
                page = doc.new_page(width=400, height=300)
                page.draw_rect(f.Rect(35, 60, 155, 95), color=(1, 0, 0), fill=(1, 0, 0))
                page.draw_rect(page.rect, color=None, fill=(.2, .3, .4))
                page.insert_text((40, 80), 'Notes', fontsize=12, color=(1, 1, 1))
                doc.save(src)
            plans = inspect(src)
            self.assertEqual(plans[0].graphics, [])
            report = compose(src, out, plans, {plans[0].blocks[0].id: 'Заметки'})
            self.assertEqual(report.inline, 1)

    def test_manufacturer_label_uses_the_company_name_in_postal_address(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            with f.open() as doc:
                page = doc.new_page(width=600, height=400)
                for y, text in ((60, 'Example Audio UK'),
                                (100, 'Example Audio Ltd, 14 Main Road, Northampton, NN1 5AW, UK'),
                                (140, 'Contact Example Audio UK for service.')):
                    page.insert_text((40, y), text, fontsize=12)
                doc.save(source)
            company, address, instruction = inspect(source)[0].blocks
        self.assertEqual((company.keep_reason, address.keep_reason, instruction.mode),
                         ('manufacturer', 'postal_address', 'inline'))

    def test_power_supply_is_not_a_panel_label(self):
        self.assertEqual(protected('DISCONNECT THE POWER SUPPLY CORD PLUG.'), ())
        self.assertEqual(protected('Turn the POWER switch off.'), ('POWER',))
        self.assertEqual(protected('CHECK INPUT SIGNAL AND HIGH IMPEDANCE.'), ())

    def test_range_dashes_do_not_turn_positive_values_into_negative_ones(self):
        self.assertEqual(concerns('Input voltage 12-24 V', 'Входное напряжение 12–24 В', ()), [])
        self.assertTrue(concerns('Ambient temperature −12 to 24', 'Температура от 12 до 24', ()))

    def test_identifiers_are_kept_and_bold_note_prefix_can_be_translated(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            output = Path(directory) / 'translated.pdf'
            with f.open() as doc:
                page = doc.new_page(width=600, height=400)
                page.insert_text((40, 60), '174401M-VA-A 01/25', fontsize=12)
                page.insert_text((40, 100), '3. (OD) OVERDRIVE', fontsize=12)
                prefix = 'NOTE: '
                page.insert_text((40, 160), prefix, fontsize=12, fontname='hebo')
                end = 40 + f.get_text_length(prefix, fontname='hebo', fontsize=12)
                page.insert_text((end, 160), 'The speaker is disconnected.', fontsize=12)
                doc.save(source)
            plans = inspect(source)
            edition, panel_label, note = plans[0].blocks
            self.assertEqual((edition.keep_reason, panel_label.keep_reason), ('document_code', 'panel_label'))
            self.assertEqual(note.mode, 'inline')
            translated = 'Примечание. Динамик отключён.'
            report = compose(source, output, plans, {note.id: translated})
            self.assertEqual((report.inline, report.missing_blocks), (1, 0))
            with f.open(output) as result:
                text = result[0].get_text()
                for expected in (edition.source, panel_label.source, translated):
                    self.assertIn(expected, text)

    def test_footer_and_replacement(self):
        with TemporaryDirectory() as td:
            src, out, second = (Path(td)/n for n in ('a.pdf','b.pdf','c.pdf'))
            with f.open() as d:
                for _ in range(2):
                    p=d.new_page(width=420,height=595)
                    p.draw_rect(f.Rect(30,180,280,270),color=(0,0,1))
                    p.insert_text((45,80),'Introduction',fontsize=12)
                    p.insert_text((45,120),'Original link',fontsize=10)
                    p.insert_link({'kind':f.LINK_URI,'from':f.Rect(45,108,105,124),'uri':'https://example.com/reference'})
                d.save(src)
            branding=Footer('https://example.org/help','Справка')
            plans=inspect(src,branding)
            words={b.id:'Введение' for p in plans for b in p.blocks if b.source=='Introduction'}
            report=compose(src,out,plans,words,branding)
            self.assertEqual((report.inline,report.footer_pages),(2,1))
            compose(out,second,inspect(out,branding),{},branding)
            with f.open(second) as d:
                self.assertEqual(len(d),2)
                for i,p in enumerate(d):
                    self.assertIn('Введение',p.get_text())
                    self.assertNotIn('Introduction',p.get_text())
                    self.assertEqual(p.get_text().count('Справка'), i)
                    self.assertEqual(len(p.get_drawings()),1)
                    self.assertEqual({l['uri'] for l in p.get_links()}, {'https://example.com/reference'} | ({branding.url} if i else set()))

    def test_language_tabs_stay_intact_when_a_translation_overflows(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td)/n for n in ('a.pdf','b.pdf'))
            with f.open() as d:
                p=d.new_page(width=420,height=595)
                p.insert_text((15,150),'Deutsch',rotate=90,fontsize=9)
                p.insert_text((80,190),'English',rotate=90,fontsize=9)
                p.insert_text((70,80),'English',fontsize=12)
                p.insert_text((70,120),'Read the instructions.',fontsize=10)
                d.save(src)
            plans=inspect(src)
            self.assertEqual(len(plans[0].preserved_spans['language_tab']),1)
            block=next(b for b in plans[0].blocks if b.source=='Read the instructions.')
            long_text='Прочитайте инструкцию. '*200
            report=compose(src,out,plans,{block.id:long_text})
            self.assertEqual(report.overflow[block.id],long_text)
            with f.open(src) as original, f.open(out) as d:
                self.assertEqual(len(d),1)
                self.assertIn('Deutsch',d[0].get_text())
                self.assertEqual(d[0].get_text().count('English'),2)
                self.assertEqual(original[0].get_pixmap().samples, d[0].get_pixmap().samples)

    def test_protection(self):
        self.assertTrue(concerns('25 W VOLUME','20 Вт громкость',('VOLUME',)))
        self.assertEqual(concerns('25 W VOLUME','25 Вт VOLUME',('VOLUME',)),[])
        with self.assertRaises(ValueError):
            Footer('file:///etc/passwd')

    def test_index_heading_is_not_a_panel_label(self):
        self.assertEqual(protected('INPUT AND CONTROL INSTRUCTIONS (FIG. 1 / 2 / 3)'), ())
        self.assertEqual(protected('INPUT\nBalanced male XLR'), ())
        self.assertEqual(protected('INPUT\nJack (unbalanced)'), ())
        self.assertEqual(protected('Plug the cable into INPUT.'), ('INPUT',))

    def test_two_way_speaker_keeps_the_number_when_written_in_words(self):
        self.assertEqual(concerns('2-way monitor, 12 V', 'Двухполосный монитор, 12 В', ()), [])
        self.assertIn('числа отличаются от оригинала',
                      concerns('2-way monitor, 12 V', 'Трёхполосный монитор, 12 В', ()))

    def test_unit_values_are_preserved_as_pairs(self):
        source = 'Use 12 V and 24 W. Offset: −0.5 V.'
        self.assertEqual(concerns(source, 'Используйте 12 В и 24 Вт. Смещение −0,5 В.', ()), [])
        self.assertTrue(concerns(source, 'Используйте 24 В и 12 Вт. Смещение −0,5 В.', ()))


class Review(unittest.IsolatedAsyncioTestCase):
    async def test_shorter_layout_text_requires_matching_values_and_editor_confirmation(self):
        box = (0, 0, 100, 20)
        blocks = [Block(bid, 1, source, box, (box,), 10, 0, 'Regular', True, ())
                  for bid, source in (('valid', 'Do not use a 12 V supply.'),
                                      ('changed', 'Do not use a 24 V supply.'))]
        long_text = {'valid': 'Не допускается использование источника питания напряжением 12 В.',
                     'changed': 'Не допускается использование источника питания напряжением 24 В.'}
        stages = []

        def respond(request):
            body = json.loads(request.content)
            system = body['messages'][0]['content']
            stages.append(system)
            if system == COMPACT:
                rows = [{'id': b.id, 'status': 'fix', 'translation': 'Не используйте блок питания на 12 В.'}
                        for b in blocks]
            else:
                supplied = json.loads(body['messages'][1]['content'])
                self.assertEqual([row['id'] for row in supplied['blocks']], ['valid'])
                rows = [{'id': 'valid', 'status': 'ok'}]
            return httpx.Response(200, json={'choices': [
                {'message': {'content': json.dumps({'blocks': rows})}, 'finish_reason': 'stop'}
            ]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            translator = Translator(ApiSettings('https://example.org', 'draft', 'review', 'fake'), client)
            result = await translator.compact_for_layout([PagePlan(1, blocks, [], [])], long_text)
        self.assertEqual(stages, [COMPACT, REVIEW])
        self.assertEqual(result, {'valid': 'Не используйте блок питания на 12 В.'})

    async def test_batch_can_cover_two_pages_and_budget_includes_review_drafts(self):
        box = (0, 0, 100, 20)
        first = Block('first', 1, 'Notes', box, (box,), 10, 0, 'Regular', False, ())
        second = Block('second', 2, 'Setup', box, (box,), 10, 0, 'Regular', False, ())
        self.assertEqual(list(batches([first, second])), [[first, second]])
        self.assertEqual(list(batches([first, second], max_chars=20,
                                      drafts={'first': 'Примечания', 'second': 'Настройка'})), [[first], [second]])

    async def test_deepseek_enables_thinking_for_draft_and_preserves_editor_defaults(self):
        box = (0, 0, 100, 20)
        block = Block('warning', 1, 'Do not open the cover.', box, (box,), 10, 0, 'Regular', True, ())
        options = {}

        def responder(request):
            body = json.loads(request.content)
            system = body['messages'][0]['content']
            options[system] = body.get('thinking')
            row = {'id': block.id, **({'translation': 'Не открывайте крышку.'} if system == TRANSLATE
                                     else {'status': 'ok'})}
            return httpx.Response(200, json={'choices': [
                {'message': {'content': json.dumps({'blocks': [row]})}, 'finish_reason': 'stop'}
            ]})

        settings = ApiSettings('https://api.deepseek.com', 'deepseek-flash', 'deepseek-flash', 'dummy')
        async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
            texts, issues = await Translator(settings, client).translate([PagePlan(1, [block], [], [])])
        self.assertEqual(options, {TRANSLATE: {'type': 'enabled'}, REVIEW: None})
        self.assertEqual(texts, {block.id: 'Не открывайте крышку.'})
        self.assertEqual(issues, [])

    async def test_glossary_matches_terms_in_each_block_and_reaches_all_translation_stages(self):
        box = (0, 0, 100, 20)
        blocks = [
            Block('a', 1, 'PHANTOM POWER, PAD, THD + N, speaker cabinet, unbalanced line',
                  box, (box,), 10, 0, 'Regular', True, ()),
            Block('b', 1, 'input signal', box, (box,), 10, 0, 'Regular', True, ()),
        ]
        seen = []

        def responder(request):
            body = json.loads(request.content)
            data = json.loads(body['messages'][1]['content'])
            seen.append(data['glossary'])
            row = {'id': 'a', 'translation': 'Фантомное питание и шум.'}
            if len(seen) == 2:
                row = {'id': 'a', 'status': 'review'}
            elif len(seen) == 3:
                row['status'] = 'fix'
            rows = [row]
            if len(seen) < 3:
                second = {'id': 'b', **({'translation': 'Входной сигнал.'} if len(seen) == 1 else {'status': 'ok'})}
                rows.append(second)
            return httpx.Response(200, json={'choices': [
                {'message': {'content': json.dumps({'blocks': rows})}, 'finish_reason': 'stop'}
            ]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
            translator = Translator(ApiSettings('https://example.org', 'draft', 'review', 'dummy'), client)
            texts, issues = await translator.translate([PagePlan(1, blocks, [], [])])
        terms_in_first_block = {'phantom power', 'THD+N', 'speaker cabinet', 'unbalanced'}
        self.assertEqual([set(terms) for terms in seen],
                         [terms_in_first_block | {'input signal'}] * 2 + [terms_in_first_block])
        self.assertEqual(seen[0]['phantom power'], 'фантомное питание')
        self.assertEqual(set(texts), {'a', 'b'})
        self.assertEqual(issues, [])

    async def test_editor_ok_cannot_override_missing_negation(self):
        box = (0, 0, 100, 20)
        block = Block('warning', 1, 'Do not open the cover.', box, (box,), 10, 0, 'Regular', True, ())
        calls = []

        def respond(request):
            calls.append(json.loads(request.content)['messages'][0]['content'])
            row = {'id': block.id, 'translation': 'Откройте крышку.'}
            if len(calls) == 2:
                row = {'id': block.id, 'status': 'ok'}
            elif len(calls) == 3:
                row['status'] = 'fix'
            return httpx.Response(200, json={'choices': [
                {'message': {'content': json.dumps({'blocks': [row]})}, 'finish_reason': 'stop'}
            ]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            translator = Translator(ApiSettings('https://example.org', 'flash', 'flash', 'dummy'), client)
            translations, issues = await translator.translate([PagePlan(1, [block], [], [])])
        self.assertEqual(len(calls), 3)
        self.assertEqual(translations, {})
        self.assertEqual([(issue.block, issue.level) for issue in issues], [(block.id, 'review')])

    async def test_editor_corrects_draft(self):
        box=(0,0,100,20)
        block=Block('test',1,'Do not block the vents.',box,(box,),10,0,'Regular',True,())
        calls=[]
        events=[]
        steps=[]
        def responder(r):
            body=json.loads(r.content)
            calls.append(body['model'])
            row={'id':'test','translation':'Закройте отверстия.'}
            if len(calls)==2:
                row.update(status='fix',translation='Не закрывайте вентиляционные отверстия.')
            return httpx.Response(200,json={'usage': {'prompt_tokens': 20, 'completion_tokens': 5}, 'choices':[{'message':{'content':json.dumps({'blocks':[row]})},'finish_reason':'stop'}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
            tr=Translator(ApiSettings('https://example.org','translate','review','dummy'),client,
                          on_api=lambda event, **data: events.append((event,data)),
                          on_batch=lambda *step: steps.append(step))
            text, issues=await tr.translate([PagePlan(1,[block],[],[])])
        self.assertEqual(calls,['translate','review'])
        self.assertTrue(text['test'].startswith('Не '))
        self.assertFalse(issues)

        self.assertEqual([step[0] for step in steps], ['translate','review'])
        self.assertEqual(events[-1][1]['prompt_tokens'],40)
        self.assertEqual(events[-1][1]['completion_tokens'],10)


class Status(unittest.IsolatedAsyncioTestCase):
    async def test_final_status_escapes_user_fields(self):
        progress = Progress('<manual>.pdf', 'test')
        progress.set(65, 'Проверяю перевод')
        progress.set(12, 'Проверяю перевод')
        progress.api_event('response',request=2,http=200,elapsed=1.2,usage_known=True,
                           prompt_tokens=20,completion_tokens=10, requests_by_stage={'translate':1, 'review':1})
        self.assertIn('65%',progress.render())
        self.assertIn('&lt;manual&gt;.pdf',progress.render())
        self.assertIn('HTTP 200',progress.render())
        self.assertIn('20 вх. / 10 вых.',progress.render())
        self.assertIn('перевод 1 · проверка 1 · исправления 0 · вёрстка 0', progress.render())
        progress.set(100,'Готово',outcome='success')
        self.assertIn('<b>Готово</b>',progress.render())
        self.assertNotIn('100%',progress.render())


class Pilot(unittest.IsolatedAsyncioTestCase):
    async def test_short_review_and_cache_reused(self):
        box=(0,0,100,20)
        block=Block('p001-b001',1,'Do not block vents.',box,(box,),10,0,'Regular',True,())
        plans=[PagePlan(1,[block],[],[])]
        settings=ApiSettings('https://example.org','translate','review','dummy')
        seen=[]
        def reply(r):
            model=json.loads(r.content)['model']
            seen.append(model)
            row={'id':block.id, **({'status':'ok'} if model=='review' else {'translation':'Не перекрывайте вентиляционные отверстия.'})}
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps({'blocks':[row]})}}]})
        with TemporaryDirectory() as td:
            db=Path(td)/'cache.sqlite3'
            async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
                a=await Translator(settings,client,cache=BatchCache(db)).translate(plans)
                cached=Translator(settings,client,cache=BatchCache(db))
                b=await cached.translate(plans)
        self.assertEqual(a,b)
        self.assertEqual(seen,['translate','review'])
        self.assertEqual((cached.requests,cached.cache_hits),(0,2))

    def test_preflight_preserves_critical_and_page_numbers(self):
        box=(0,0,100,20)
        first=Block('p001-b001',1,'(EN) Warnings',box,(box,),10,0,'Regular',True,(),'appendix')
        second=Block('p002-b001',2,'(ES) Texto',box,(box,),10,0,'Regular',False,(),'appendix')
        plans=[PagePlan(1,[first],[],[]),PagePlan(2,[second],[],[])]
        for scope in ('1','inline'):
            picked, issues=select(plans,scope)
            self.assertEqual([p.page for p in picked],[1,2])
            self.assertEqual([p.blocks[0].mode for p in picked],['appendix','keep'])
            self.assertEqual(issues[0].level,'selected_scope' if scope == '1' else 'scope')
            self.assertEqual(picked[1].selected, scope == 'inline')
        with self.assertRaises(ValueError):
            select(plans,'1-3')

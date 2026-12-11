from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

import pymupdf as f

from manualbot import pdf
from manualbot.cache import BatchCache
from manualbot.bot import _compose_with_layout
from manualbot.layout import validate
from manualbot.pdf import compose, inspect
from manualbot.preflight import select
from manualbot.publishing import PublicationFailure, require_finished
from manualbot.settings import ApiSettings, Footer
from manualbot.translation import Translator
from manualbot.types import Issue, Report


class ModelLayoutTest(TestCase):
    def test_local_reflow_fits_without_a_model_plan(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td) / name for name in ('a.pdf', 'b.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=400, height=500)
                page.insert_text((40, 80), 'Notes', fontsize=12)
                page.draw_rect(f.Rect(40, 160, 120, 190), color=(0, 0, 0))
                doc.save(src)
            plans = inspect(src)
            translation = 'Изучите параметры устройства.'
            texts = {plans[0].blocks[0].id: translation}
            self.assertEqual(compose(src, out, plans, texts).inline, 0)
            report = compose(src, out, plans, texts, collect_layout=True, local_reflow=True)
            require_finished(report, 1)
            self.assertEqual(report.local_layout_blocks, 1)
            self.assertEqual(report.layout_requests, [])
            self.assertEqual(report.region_requests, [])
            with f.open(out) as doc:
                self.assertEqual(' '.join(doc[0].get_text().split()), translation)

    def test_complete_model_retry_and_blocked_collision(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td) / name for name in ('a.pdf', 'b.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=400, height=500)
                page.insert_text((40, 80), 'Notes', fontsize=12)
                page.draw_rect(f.Rect(40, 160, 120, 190), color=(0, 0, 0))
                doc.save(src)
            plans = inspect(src)
            block = plans[0].blocks[0]
            translation = {block.id: 'Изучите все параметры устройства перед использованием.'}
            before = compose(src, out, plans, translation, collect_layout=True)
            self.assertEqual([r['id'] for r in before.layout_requests], [block.id])
            with self.assertRaises(PublicationFailure):
                require_finished(before, 1)
            x, y, _, _ = block.box
            options = {block.id: [([x, y, x + 65, y + 58], 1, 1.18),
                                  ([x, y, x + 88, y + 55], .90, 1.18)]}
            after = compose(src, out, plans, translation, layout_plans=options)
            require_finished(after, 1)
            self.assertEqual(after.model_layout_blocks, 1)
            with f.open(out) as doc:
                self.assertNotIn('Notes', doc[0].get_text())
                self.assertEqual(' '.join(doc[0].get_text().split()), translation[block.id])
            plans[0].graphics.append((x, y, x + 95, y + 60))
            rejected = compose(src, out, plans, translation, layout_plans=options)
            with self.assertRaises(PublicationFailure):
                require_finished(rejected, 1)

    def test_explicit_page_selection_leaves_other_pages_untouched(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td) / name for name in ('a.pdf', 'b.pdf'))
            with f.open() as doc:
                for i in range(2):
                    page = doc.new_page(width=400, height=500)
                    page.insert_text((40, 80), 'Notes', fontsize=12)
                    if i:
                        page.insert_text((15, 150), 'Deutsch', rotate=90, fontsize=9)
                doc.save(src)
            footer = Footer('https://example.org/help', 'Справка')
            plans, issues = select(inspect(src, footer), '1')
            translation = {b.id: 'Сведения' for p in plans for b in p.blocks}
            report = compose(src, out, plans, translation, footer, issues, collect_layout=True)
            require_finished(report, 1)
            self.assertEqual(report.layout_requests, [])
            with f.open(src) as original, f.open(out) as saved:
                self.assertEqual(original[1].get_pixmap().samples, saved[1].get_pixmap().samples)

    def test_spanish_prose_and_its_spans_remain_protected(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td) / name for name in ('a.pdf', 'b.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=400, height=500)
                page.insert_text((40, 80), 'Notes', fontsize=12)
                page.insert_text((40, 180), 'Atención Para reducir el riesgo.', fontsize=12)
                doc.save(src)
            plans = inspect(src)
            self.assertEqual([b.mode for b in plans[0].blocks], ['inline', 'keep'])
            report = compose(src, out, plans, {b.id: 'Сведения' for b in plans[0].blocks})
            require_finished(report, 1)
            with f.open(out) as doc:
                self.assertIn('Atención Para reducir el riesgo.', doc[0].get_text())

    def test_unknown_fields_and_nonfinite_coords_rejected(self):
        option = {'box': [0, 0, float('nan'), 20], 'leading': 1.18, 'scale': 1}
        with self.assertRaises(ValueError):
            validate({'blocks': [{'id': 'a', 'options': [option]}]}, {'a'})
        with self.assertRaises(ValueError):
            validate({'blocks': [{'id': 'a', 'options': [], 'translation': 'changed'}]}, {'a'})


class LayoutCacheTest(IsolatedAsyncioTestCase):
    async def test_separate_layout_cache_with_validated_mock_reply(self):
        with TemporaryDirectory() as td:
            cache = BatchCache(Path(td) / 'cache.db')
            tr = Translator(ApiSettings('https://example.org', 'a', 'b', 'fake'), None, cache=cache)
            reply = {'blocks': [{'id': 'a', 'options': [{'box': [1, 2, 50, 60], 'scale': 1, 'leading': 1.18}]}]}
            with patch.object(tr, '_request', AsyncMock(return_value=reply)) as request:
                self.assertEqual(await tr.plan_layout([{'id': 'a'}]), await tr.plan_layout([{'id': 'a'}]))
                request.assert_awaited_once()


class LayoutRoutingTest(IsolatedAsyncioTestCase):
    async def test_only_rejected_region_is_retried_with_feedback(self):
        initial_request = {'id': 'region', 'unresolved': ['text']}
        rejected = {**initial_request, 'validation_feedback': [{'reason': 'box_too_narrow'}]}
        first = Report(overflow={'text': 'текст', 'unsupported': 'другой текст'}, missing_blocks=1,
                       region_requests=[initial_request],
                       issues=[Issue(1, 'unsupported', 'overflow'), Issue(1, 'unverified', 'missing', 'review')])
        after_first = Report(overflow=first.overflow, region_requests=[rejected])
        after_retry = Report(inline=1, overflow={'unsupported': 'другой текст'})
        compose_pdf = AsyncMock(side_effect=[first, after_first, after_retry])
        translator = Mock(plan_regions=AsyncMock(side_effect=[{'region': ['bad']}, {'region': ['fixed']}]),
                          plan_layout=AsyncMock())

        self.assertIs(await _compose_with_layout(compose_pdf, translator, Mock()), after_retry)
        self.assertEqual([call.args[0] for call in translator.plan_regions.await_args_list],
                         [[initial_request], [rejected]])
        translator.plan_layout.assert_not_awaited()
        compose_pdf.assert_awaited_with(region_plans={'region': ['fixed']}, layout_plans={}, local_reflow=True)

    async def test_single_fallback_uses_report_after_region_validation(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td) / name for name in ('a.pdf', 'b.pdf'))
            with f.open() as doc:
                for title in ('First', 'Notice'):
                    page = doc.new_page(width=400, height=500)
                    page.insert_text((65, 80), title, fontsize=12)
                    page.insert_text((65, 109), 'Second paragraph', fontsize=12)
                    page.insert_text((245, 80), '230 V', fontsize=12)
                    page.draw_circle((44, 78), 6, color=(0, 0, 0))
                doc.save(src)
            plans = inspect(src)
            first, second = (plan.blocks[0] for plan in plans)
            translations = {
                first.id: 'Проверьте все параметры устройства.',
                second.id: 'Изучите параметры устройства.',
                **{plan.blocks[1].id: 'Сохраните настройки.' for plan in plans},
            }
            x, y, _, _ = second.box
            reports = []

            async def compose_pdf(**kwargs):
                report = compose(src, out, plans, translations, **kwargs)
                reports.append(report)
                return report

            def propose_regions(regions):
                proposals = {}
                for region in regions:
                    top, bottom = region['blocks']
                    rx, ry, _, _ = top['source_box']
                    bottom_width = 97 if region['page'] == 1 else 12
                    proposals[region['id']] = [{'scale': .8, 'leading': 1.1, 'boxes': [
                        {'id': top['id'], 'box': [rx, ry, rx+97, ry+36]},
                        {'id': bottom['id'], 'box': [rx, ry+36, rx+bottom_width, ry+63]},
                    ]}]
                return proposals

            translator = Mock(plan_regions=AsyncMock(side_effect=propose_regions),
                              plan_layout=AsyncMock(return_value={second.id: [([x, y, x+88, y+28], .8, 1.1)]}))
            # Isolate the model fallback. Local placement has its own render test.
            fit = pdf._fit
            def without_widening(*args, widen=False):
                return None if widen else fit(*args)
            with (patch.object(pdf, 'local_options', return_value=()),
                  patch.object(pdf, '_fit', side_effect=without_widening)):
                report = await _compose_with_layout(compose_pdf, translator, Mock())
            self.assertEqual(set(reports[0].overflow), {first.id, second.id})
            self.assertEqual(set(reports[1].overflow), {second.id})
            translator.plan_layout.assert_awaited_once_with(reports[1].layout_requests)
            self.assertEqual([request['id'] for request in reports[1].layout_requests], [second.id])
            require_finished(report, 4)
            self.assertEqual((report.model_layout_regions, report.model_layout_blocks), (1, 3))
            with f.open(out) as doc:
                for i, block in enumerate((first, second)):
                    self.assertIn(translations[block.id], ' '.join(doc[i].get_text().split()))
                    self.assertIn('230 V', doc[i].get_text())

    async def test_fully_placed_document_skips_model_layout(self):
        finished = Report(inline=1, local_layout_blocks=1)
        compose_pdf = AsyncMock(return_value=finished)
        translator = Mock(plan_regions=AsyncMock(), plan_layout=AsyncMock())

        self.assertIs(await _compose_with_layout(compose_pdf, translator, Mock()), finished)
        compose_pdf.assert_awaited_once()
        translator.plan_layout.assert_not_awaited()

    async def test_successful_compaction_precedes_model_layout(self):
        initial = Report(overflow={'title': 'Длинный заголовок'}, region_requests=[{'id': 'region'}])
        finished = Report(inline=1)
        compact = AsyncMock(return_value=finished)
        compose_pdf = AsyncMock(return_value=initial)
        translator = Mock(plan_regions=AsyncMock(), plan_layout=AsyncMock())
        self.assertIs(await _compose_with_layout(compose_pdf, translator, Mock(), compact_pdf=compact), finished)
        compact.assert_awaited_once_with(initial)
        translator.plan_regions.assert_not_awaited()
        translator.plan_layout.assert_not_awaited()
        translator.plan_regions.assert_not_awaited()

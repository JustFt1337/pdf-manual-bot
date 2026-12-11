import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx
import pymupdf as f

from manualbot.cache import BatchCache
from manualbot.pdf import _fonts, compose, inspect
from manualbot.publishing import PublicationFailure, require_finished
from manualbot.region_layout import candidates, decode
from manualbot.settings import ApiSettings
from manualbot.translation import Translator
from manualbot.types import Block


class RegionRenderTest(TestCase):
    def test_model_can_move_unanchored_text_and_center_it(self):
        original = (60, 60, 145, 75)
        info = {'limits': [25, 25, 245, 130],
                'blocks': [{'translation': 'Описание', 'icon_anchor': False}]}
        options = [{'scale': 1, 'leading': 1.18,
                    'boxes': [{'id': 'text', 'box': [90, 90, 220, 120], 'align': 'center'}]}]
        fonts = _fonts()
        text = Block('text', 1, 'Description', original, (original,), 12, 0, 'Regular', False, ())
        group, = list(candidates(info, [text], [], fonts, options, []))
        _, _, rect = group[0][2][0]
        self.assertAlmostEqual((rect.x0 + rect.x1)/2, 155)
        fixed = Block('text', 1, 'Description', original, (original,), 12, 0, 'Regular', False, (),
                      anchor=(43, 60, 52, 75))
        self.assertEqual(list(candidates(info, [fixed], [], fonts, options, [])), [])

    def test_reflow_is_atomic_and_preserves_icon_and_other_column(self):
        with TemporaryDirectory() as td:
            src, out = (Path(td)/name for name in ('a.pdf','b.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=400,height=500)
                page.insert_text((65,80),'First',fontsize=12)
                page.insert_text((65,109),'Second paragraph',fontsize=12)
                page.insert_text((245,80),'230 V',fontsize=12)
                page.draw_circle((44,78),6,color=(0,0,0))
                doc.save(src)
            plans = inspect(src)
            blocks = [b for b in plans[0].blocks if b.source in ('First','Second paragraph')]
            self.assertEqual(len(blocks), 2)
            tr = {blocks[0].id:'Проверьте все параметры устройства.', blocks[1].id:'Сохраните настройки.'}
            target = sum(b.mode!='keep' for b in plans[0].blocks)
            self.assertEqual(target, 2)
            baseline = compose(src,out,plans,tr,collect_layout=True)
            q, = baseline.region_requests
            self.assertEqual([b['id'] for b in q['blocks']], list(tr))
            self.assertTrue(base64.b64decode(q['image']).startswith(b'\x89PNG'))
            self.assertTrue(base64.b64decode(q['preview_image']).startswith(b'\x89PNG'))
            self.assertNotEqual(q['preview_image'], q['image'])
            x,y,_,_ = blocks[0].box
            first = {'id':blocks[0].id,'box':[x,y,x+97,y+36]}
            second = {'id':blocks[1].id,'box':[x,y+36,x+97,y+63]}
            opt = {'boxes':[first,second],'scale':.80,'leading':1.10}
            bad = {'boxes':[first,{**second,'box':[x,y+36,x+12,y+63]}],'scale':.80,'leading':1.10}
            refused = compose(src,out,plans,tr,region_plans={q['id']:[bad]},collect_layout=True)
            self.assertEqual((refused.inline,refused.model_layout_regions),(baseline.inline,0))
            retry, = refused.region_requests
            self.assertEqual(retry['previous_options'], [bad])
            self.assertEqual(retry['validation_feedback'], [
                {'option': 1, 'block': blocks[1].id, 'reason': 'box_too_narrow'}
            ])
            with self.assertRaises(PublicationFailure):
                require_finished(refused,target)
            report = compose(src,out,plans,tr,region_plans={q['id']:[bad,opt]})
            require_finished(report,target)
            self.assertEqual((report.inline,report.model_layout_regions),(2,1))
            with f.open(src) as a, f.open(out) as b:
                self.assertEqual(a[0].get_pixmap(clip=f.Rect(0,50,58,100)).samples,
                                 b[0].get_pixmap(clip=f.Rect(0,50,58,100)).samples)
                self.assertIn('230 V',b[0].get_text())
                for translation in tr.values():
                    self.assertIn(translation, ' '.join(b[0].get_text().split()))
            with self.assertRaises(ValueError):
                decode({'options':[{**opt,'boxes':[second,first]}]},list(tr))


class RegionRequestTest(IsolatedAsyncioTestCase):
    async def test_crop_sent_separately_and_cache_depends_on_image(self):
        seen = []
        option = {'scale':.9,'leading':1.18,'boxes':[{'id':'b','box':[5,10,45,60]}]}
        def endpoint(request):
            data = json.loads(request.content)
            parts = data['messages'][1]['content']
            self.assertEqual(data['model'], 'deepseek-flash')
            payload = json.loads(parts[0]['text'])
            self.assertNotIn('image', payload)
            self.assertNotIn('preview_image', payload)
            self.assertEqual(payload['image_views'], ['original', 'current_layout'])
            self.assertEqual(data['thinking'], {'type': 'enabled'})
            self.assertNotIn('reasoning_effort', data)
            self.assertNotIn('max_tokens', data)
            seen.append([part['image_url']['url'] for part in parts[1:]])
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps({'options':[option]})}}]})
        with TemporaryDirectory() as td:
            cache = BatchCache(Path(td)/'cache.db')
            async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as http:
                translator = Translator(ApiSettings('https://api.deepseek.com', 'deepseek-flash', 'deepseek-v4-pro', 'test'),
                                        http, cache=cache)
                region = {'id': 'r', 'blocks': [{'id':'b'}], 'image': 'YWJj', 'preview_image': 'ZGVm'}
                self.assertEqual(await translator.plan_regions([region]),{'r':[option]})
                self.assertEqual(await translator.plan_regions([region]),{'r':[option]})
                await translator.plan_regions([{**region, 'preview_image': 'Z2hp'}])
        self.assertEqual(seen, [['data:image/png;base64,YWJj', 'data:image/png;base64,' + image]
                                for image in ('ZGVm', 'Z2hp')])


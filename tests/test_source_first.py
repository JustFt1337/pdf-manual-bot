import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import httpx
import pymupdf as fitz

from manualbot.full_api import FullAPI, SourceFirstTransport, VisionProfile
from manualbot.vision_png import page_image


class SourceFirstBudgetTest(IsolatedAsyncioTestCase):
    async def test_sol_visual_uses_terra_fallback_and_reuses_glm_cache(self):
        legacy = VisionProfile.experimental_v2()
        roles = VisionProfile.experimental_v2(sol_visual=True)
        self.assertEqual(roles['vision'].model, 'gpt-6.1-sol')
        self.assertEqual(roles['vision_legacy'], legacy['vision'])
        self.assertEqual(roles['patch'].model, 'gpt-6.2-sol')
        with fitz.open() as pdf:
            images = (page_image(pdf.new_page(width=40, height=40)),)

        def response(model, content):
            return httpx.Response(200, json={'model': model, 'usage': {
                'prompt_tokens': 20, 'completion_tokens': 10}, 'choices': [
                {'finish_reason': 'stop', 'message': {'content': content}}]})

        with TemporaryDirectory() as work:
            cache = Path(work)
            http = AsyncMock()
            http.post.side_effect = [
                response(legacy['vision'].model, '{"value": 1}'),
                response(roles['vision'].model, '{invalid'),
                response(roles['translation'].model, '{"value": 2}'),
            ]
            old = FullAPI(legacy['vision'], 'mock', http, cache, role_profiles=legacy)
            await old.request('analysis', 'old crop', {}, bool, images=images, role='vision')
            guard = SourceFirstTransport(cache / 'state.json', budget=None, maximum_charge=None)
            beta = FullAPI(roles['vision'], 'mock', http, cache, role_profiles=roles,
                           source_first=True, transport=guard)
            self.assertEqual(await beta.ask('analysis', 'old crop', {}, lambda r: r['value'], images=images), 1)
            self.assertEqual(http.post.await_count, 1)
            self.assertEqual(await beta.ask('analysis', 'new crop', {}, lambda r: r['value'], images=images), 2)
            self.assertEqual([call.kwargs['json']['model'] for call in http.post.await_args_list],
                             [legacy['vision'].model, roles['vision'].model, roles['translation'].model])
            self.assertEqual(beta.stats['analysis']['vision_fallbacks'], 1)

    async def test_source_first_revalidates_compatible_paid_cache_without_transport(self):
        roles = VisionProfile.experimental_v2()
        profile = roles['vision']
        with TemporaryDirectory() as work:
            path = Path(work)
            http = AsyncMock()
            http.post.return_value = httpx.Response(200, json={
                'model': roles['translation'].model,
                'usage': {'prompt_tokens': 20, 'completion_tokens': 10},
                'choices': [{'finish_reason': 'stop', 'message': {'content': '{"value": 1}'}}],
            })
            old = FullAPI(profile, '', http, path, role_profiles=roles)
            await old.ask('test', 'task', {'id': 'fixed'}, bool, role='translation')
            current = FullAPI(profile, '', http, path, role_profiles=roles, source_first=True)
            value = await current.ask('test', 'task', {'id': 'fixed'}, lambda row: row['value'], role='translation')
            self.assertEqual(value, 1)
            with self.assertRaisesRegex(ValueError, 'Сетевые запросы закрыты'):
                await current.ask('test', 'task', {'id': 'changed'}, bool, role='translation')
            http.post.assert_awaited_once()
            self.assertEqual(current.stats['test']['requests'], 0)

    async def test_package_budget_is_reserved_before_post_and_survives_restart(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'package.json'
            transport = SourceFirstTransport(path, budget=150, maximum_charge=100)
            http = AsyncMock()
            http.post.return_value = httpx.Response(200)
            sent = []

            def on_send():
                sent.append(json.loads(path.read_text(encoding='utf-8'))['reserved_units'])

            args = dict(headers={}, json_body={'model': 'test'}, on_send=on_send)
            results = await asyncio.gather(*(transport.post(http, 'https://test', **args) for _ in range(2)),
                                           return_exceptions=True)
            self.assertIsInstance(results[1], ValueError)
            self.assertEqual(sent, [100])
            reopened = SourceFirstTransport(path, budget=150, maximum_charge=100)
            with self.assertRaisesRegex(ValueError, 'Исчерпан выделенный бюджет'):
                await reopened.post(http, 'https://test', **args)
            http.post.assert_awaited_once()

    async def test_rate_limit_opens_shared_breaker_for_all_roles(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'package.json'
            transport = SourceFirstTransport(path, budget=1000, maximum_charge=10)
            http = AsyncMock()
            http.post.return_value = httpx.Response(429, headers={'Retry-After': '120'})
            args = dict(headers={}, on_send=lambda: None)
            await transport.post(http, 'https://test', json_body={'model': 'vision'}, **args)
            reopened = SourceFirstTransport(path, budget=1000, maximum_charge=10)
            with self.assertRaisesRegex(ValueError, 'временно отключён'):
                await reopened.post(http, 'https://test', json_body={'model': 'translation'}, **args)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['reserved_units'], 10)
            http.post.assert_awaited_once()

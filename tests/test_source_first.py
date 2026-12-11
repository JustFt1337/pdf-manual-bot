import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import httpx

from manualbot.full_api import FullAPI, SourceFirstTransport, VisionProfile


class SourceFirstBudgetTest(IsolatedAsyncioTestCase):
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

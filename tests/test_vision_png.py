import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import pymupdf as fitz
import httpx

from manualbot import full_edition as full
from manualbot.full_api import FullAPI, VisionProfile
from manualbot.vision_png import page_image, png_dimensions

PROFILE = VisionProfile('https://api.deepseek.com', 'deepseek-flash', 128000, 12000, 8, 1024)


class PNGTest(TestCase):
    def test_large_page_and_small_crop(self):
        with fitz.open() as doc:
            page = doc.new_page(width=1500, height=3500)
            page.insert_text((50, 70), 'Warning', fontsize=6)
            image = page_image(page)
            self.assertTrue(1495 <= max(png_dimensions(image)) <= 1500)
            clip = fitz.Rect(49.7, 59.3, 97.9, 75.8)
            width, height = png_dimensions(page_image(page, clip))
            self.assertGreaterEqual(width, int(clip.width * 4))
            self.assertGreaterEqual(height, int(clip.height * 4))
            with self.assertRaisesRegex(ValueError, 'область'):
                page_image(page, (-1, 0, 60, 60))
        broken = bytearray(base64.b64decode(image))
        broken[len(broken) // 2] ^= 1
        for invalid in ('%%%%', base64.b64encode(b'not a PNG').decode(), base64.b64encode(broken).decode()):
            with self.assertRaisesRegex(ValueError, 'корректный PNG'):
                png_dimensions(invalid)


class VisualRequestTest(IsolatedAsyncioTestCase):
    async def test_network_timeout_retries_same_visual_request_and_caches_success(self):
        response = httpx.Response(200, json={
            'model': PROFILE.model, 'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}],
            'usage': {'prompt_tokens': 40, 'completion_tokens': 5},
        })
        with TemporaryDirectory() as data, fitz.open() as pdf:
            images = (page_image(pdf.new_page(width=40, height=40)),)
            http = SimpleNamespace(post=AsyncMock(side_effect=[httpx.ReadTimeout('test'), response]))
            messages = []
            meter = FullAPI(PROFILE, 'fake', http, Path(data), on_retry=messages.append)
            with patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                for _ in range(2):
                    self.assertEqual(await meter.ask('test', 'Return JSON', {}, lambda reply: reply, images=images),
                                     {'ok': True})
            sleep.assert_awaited_once_with(2)
            self.assertEqual(http.post.await_count, 2)
            self.assertEqual(*http.post.await_args_list)
            self.assertEqual(json.loads(meter.ledger_path.read_text(encoding='utf-8')), meter.ledger)
            self.assertEqual(meter.ledger['requests'], 2)
            self.assertEqual(meter.stats['test']['network_retries'], 1)
            self.assertEqual(meter.stats['test']['visual_requests'], 2)
            self.assertEqual(meter.stats['test']['cached_visual'], 1)
            self.assertEqual(meter.stats['test']['usage_responses'], 1)
            self.assertEqual(len(messages), 1)

    async def test_network_retries_stop_at_last_attempt_or_budget(self):
        for limit, attempts, detail in ((3, 3, '3 попытки'), (1, 1, 'лимит задачи')):
            with self.subTest(limit=limit), TemporaryDirectory() as data:
                http = SimpleNamespace(post=AsyncMock(side_effect=httpx.ConnectError('test')))
                meter = FullAPI(PROFILE, 'fake', http, Path(data))
                with patch('manualbot.full_api.MAX_REQUESTS', limit), patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                    with self.assertRaisesRegex(ValueError, detail):
                        await meter.ask('test', 'Return JSON', {}, lambda reply: reply)
                self.assertEqual(http.post.await_count, attempts)
                self.assertEqual(meter.ledger['requests'], attempts)
                self.assertEqual(sleep.await_count, attempts - 1)

    async def test_opus_gateway_502_retries_same_visual_request_and_caches_success(self):
        profile = VisionProfile.experimental_opus()
        response = httpx.Response(200, json={
            'model': profile.model, 'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}],
            'usage': {'prompt_tokens': 40, 'completion_tokens': 5},
        })
        with TemporaryDirectory() as data, fitz.open() as pdf:
            images = (page_image(pdf.new_page(width=40, height=40)),)
            http = SimpleNamespace(post=AsyncMock(side_effect=[httpx.Response(502), response]))
            root = Path(data)
            messages = []
            meter = FullAPI(profile, 'fake', http, root, on_retry=messages.append)
            args = ('test', 'Return JSON', {}, lambda r: r)
            with patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                self.assertEqual(await meter.ask(*args, images=images), {'ok': True})
                reopened = FullAPI(profile, 'fake', http, root)
                self.assertEqual(await reopened.ask(*args, images=images), {'ok': True})
            sleep.assert_awaited_once_with(2)
            self.assertEqual(http.post.await_count, 2)
            self.assertEqual(*http.post.await_args_list)
            charge = profile.reservation('Return JSON', {}, 1, profile.reply_limit)
            self.assertEqual(reopened.ledger, {'requests': 2, 'reserved': 2 * charge})
            self.assertEqual(meter.stats['test']['usage_responses'], 1)
            self.assertEqual(reopened.stats['test']['cached_visual'], 1)
            self.assertIn('HTTP 502', messages[0])

    async def test_opus_gateway_502_stops_at_retry_or_budget_limit(self):
        for limit, delays, detail in ((3, [2, 5], 'HTTP 502.*Лимит повторов'), (1, [], 'лимит задачи')):
            with self.subTest(limit=limit), TemporaryDirectory() as data:
                http = SimpleNamespace(post=AsyncMock(return_value=httpx.Response(502)))
                meter = FullAPI(VisionProfile.experimental_opus(), 'fake', http, Path(data))
                with patch('manualbot.full_api.MAX_REQUESTS', limit), patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                    with self.assertRaisesRegex(ValueError, detail):
                        await meter.ask('test', 'Return JSON', {}, lambda r: r)
                self.assertEqual([call.args[0] for call in sleep.await_args_list], delays)
                self.assertEqual(http.post.await_count, 1 + len(delays))
                self.assertEqual(meter.ledger['requests'], 1 + len(delays))
                self.assertEqual(list(Path(data).glob('*.json')), [meter.ledger_path])

    async def test_http_retry_is_specific_to_opus_gateway_502(self):
        for profile, status in ((PROFILE, 502), (VisionProfile.experimental_sol(), 502),
                                (VisionProfile.experimental_opus(), 401), (VisionProfile.experimental_opus(), 429)):
            with self.subTest(model=profile.model, status=status), TemporaryDirectory() as data:
                http = SimpleNamespace(post=AsyncMock(return_value=httpx.Response(status)))
                meter = FullAPI(profile, 'fake', http, Path(data))
                with patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                    with self.assertRaisesRegex(ValueError, f'HTTP {status}.*Автоматического повтора нет'):
                        await meter.ask('test', 'Return JSON', {}, lambda r: r)
                http.post.assert_awaited_once()
                sleep.assert_not_awaited()

    async def test_opus_charges_input_overrun_and_reuses_valid_reply(self):
        profile = VisionProfile.experimental_opus()
        with TemporaryDirectory() as data, fitz.open() as pdf:
            images = (page_image(pdf.new_page(width=40, height=40)),)
            charge = profile.reservation('Return JSON', {}, 1, 256)
            response = httpx.Response(200, json={
                'model': profile.model, 'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}],
                'usage': {'prompt_tokens': charge - 256 + 2000, 'completion_tokens': 5},
            })
            http = SimpleNamespace(post=AsyncMock(return_value=response))
            root = Path(data)
            (root / 'budget.json').write_text('{"requests":22,"reserved":492253}', encoding='utf-8')
            meter = FullAPI(profile, 'fake', http, root)
            args = ('test', 'Return JSON', {}, lambda r: r)
            self.assertEqual(await meter.ask(*args, images=images, output=256), {'ok': True})
            self.assertEqual(meter.stats['test']['input_estimate_overruns'], 1)
            self.assertEqual(meter.stats['test']['input_tokens_above_estimate'], 2000)
            reopened = FullAPI(profile, 'fake', http, root)
            self.assertEqual(reopened.ledger, {'requests': 23, 'reserved': 492253 + charge + 2000})
            self.assertEqual(await reopened.ask(*args, images=images, output=256), {'ok': True})
            http.post.assert_awaited_once()

    async def test_opus_overruns_do_not_bypass_hard_limits(self):
        profile = VisionProfile.experimental_opus()
        charge = profile.reservation('Return JSON', {}, 0, 256)
        for limit, prompt, completion, expected in (
            (charge + 2, charge - 256 + 3, 5, 'общий лимит'),
            (1_000_000, 1, 257, 'лимит ответа или контекста'),
            (1_000_000, profile.context, 5, 'лимит ответа или контекста'),
        ):
            with self.subTest(expected=expected, prompt=prompt), TemporaryDirectory() as data:
                response = httpx.Response(200, json={
                    'model': profile.model, 'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}],
                    'usage': {'prompt_tokens': prompt, 'completion_tokens': completion},
                })
                http = SimpleNamespace(post=AsyncMock(return_value=response))
                meter = FullAPI(profile, 'fake', http, Path(data))
                args = ('test', 'Return JSON', {}, lambda r: r)
                with patch('manualbot.full_api.MAX_TOKENS', limit):
                    with self.assertRaisesRegex(ValueError, expected):
                        await meter.ask(*args, output=256)
                    if expected == 'общий лимит':
                        with self.assertRaisesRegex(ValueError, 'лимит задачи'):
                            await meter.ask(*args, output=256)
                http.post.assert_awaited_once()
                self.assertEqual(list(Path(data).glob('*.json')), [meter.ledger_path])
                self.assertEqual(json.loads(meter.ledger_path.read_text(encoding='utf-8'))['reserved'],
                                 max(charge - 256, prompt) + max(256, completion))

    async def test_deepseek_still_rejects_usage_above_profile_estimate(self):
        with TemporaryDirectory() as data:
            charge = PROFILE.reservation('Return JSON', {}, 0, 256)
            response = httpx.Response(200, json={
                'model': PROFILE.model, 'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}],
                'usage': {'prompt_tokens': charge - 255, 'completion_tokens': 5},
            })
            http = SimpleNamespace(post=AsyncMock(return_value=response))
            meter = FullAPI(PROFILE, 'fake', http, Path(data))
            with self.assertRaisesRegex(ValueError, 'превысил оценку профиля'):
                await meter.ask('test', 'Return JSON', {}, lambda r: r, output=256)
            self.assertEqual(meter.ledger['reserved'], charge)

    async def test_v2_uses_terra_after_persistent_glm_failure_and_shares_budget(self):
        profiles = VisionProfile.experimental_v2()
        models = []

        async def post(_url, *, headers, json):
            models.append(json['model'])
            if json['model'] == profiles['vision'].model:
                return httpx.Response(502)
            return httpx.Response(200, json={
                'model': json['model'], 'usage': {'prompt_tokens': 40, 'completion_tokens': 5},
                'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}],
            })

        with TemporaryDirectory() as data:
            root = Path(data)
            http = SimpleNamespace(post=post)
            api = FullAPI(profiles['vision'], 'fake', http, root, role_profiles=profiles)
            with patch('manualbot.full_api.sleep', new_callable=AsyncMock):
                for page in (1, 2):
                    self.assertEqual(await api.ask('analysis', 'Return JSON', {'page': page}, bool), True)
            reopened = FullAPI(profiles['vision'], 'fake', http, root, role_profiles=profiles)
            self.assertTrue(await reopened.ask('analysis', 'Return JSON', {'page': 1}, bool))
            self.assertEqual(models, [profiles['vision'].model] * 3 + [profiles['translation'].model] * 2)
            self.assertEqual(reopened.ledger['requests'], 5)
            self.assertEqual(api.stats['analysis']['vision_fallbacks'], 2)

    async def test_v2_respects_rate_limit_delay_without_fallback(self):
        profiles = VisionProfile.experimental_v2()
        http = SimpleNamespace(post=AsyncMock(return_value=httpx.Response(429, headers={'Retry-After': '12'})))
        with TemporaryDirectory() as data:
            api = FullAPI(profiles['vision'], 'fake', http, Path(data), role_profiles=profiles)
            with patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                with self.assertRaisesRegex(ValueError, 'HTTP 429'):
                    await api.ask('analysis', 'Return JSON', {}, self.fail)
            self.assertEqual([call.args[0] for call in sleep.await_args_list], [12, 12])
            self.assertEqual([call.kwargs['json']['model'] for call in http.post.await_args_list],
                             [profiles['vision'].model] * 3)
            self.assertEqual(api.ledger['requests'], 3)
            self.assertEqual(list(Path(data).glob('*.json')), [api.ledger_path])

    async def test_invalid_api_replies_are_charged_but_not_cached(self):
        for status, model, content, message in (
            (404, PROFILE.model, '{}', 'HTTP 404'),
            (200, 'another-model', '{}', 'returned model ID'),
            (200, None, '{}', 'returned model ID'),
            (200, PROFILE.model, '{broken', 'структурированный ответ'),
            (200, PROFILE.model, '[]', 'JSON-объект'),
        ):
            with self.subTest(status=status, model=model, content=content), TemporaryDirectory() as data:
                response = httpx.Response(status, json={'model': model,
                    'choices': [{'finish_reason': 'stop', 'message': {'content': content}}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 10}})
                http = SimpleNamespace(post=AsyncMock(return_value=response))
                meter = FullAPI(PROFILE, 'fake', http, Path(data))
                with self.assertRaisesRegex(ValueError, message):
                    await meter.ask('test', 'Return JSON', {}, self.fail)
                http.post.assert_awaited_once()
                self.assertEqual(meter.ledger['requests'], 1)
                self.assertEqual(list(Path(data).glob('*.json')), [meter.ledger_path])

    async def test_authentication_error_is_not_retried(self):
        with TemporaryDirectory() as data:
            http = SimpleNamespace(post=AsyncMock(return_value=httpx.Response(401)))
            meter = FullAPI(PROFILE, 'fake', http, Path(data))
            with patch('manualbot.full_api.sleep', new_callable=AsyncMock) as sleep:
                with self.assertRaisesRegex(ValueError, 'HTTP 401'):
                    await meter.ask('test', 'Return JSON', {}, lambda reply: reply)
            self.assertEqual(meter.ledger['requests'], 1)
            sleep.assert_not_awaited()

    async def test_invalid_png_fails_before_budget_or_transport(self):
        with TemporaryDirectory() as data:
            http = SimpleNamespace(post=AsyncMock())
            meter = FullAPI(PROFILE, 'fake', http, Path(data))
            with self.assertRaisesRegex(ValueError, 'корректный PNG'):
                await meter.ask('test', 'Return JSON', {}, lambda response: response, images=('not PNG',))
            http.post.assert_not_awaited()
            self.assertEqual(meter.ledger['requests'], 0)
            self.assertFalse(meter.ledger_path.exists())

    async def test_translation_splits_by_size_without_losing_visual_context(self):
        batches = [[{'id': 'a', 'source': 'First'}, {'id': 'b', 'source': 'Second'}]]
        idx = {key: {'visual': True} for key in ('a', 'b')}
        meter = SimpleNamespace(profile=PROFILE, ask=AsyncMock(side_effect=lambda *args, **kw: args[3]({
            'blocks': [{'id': args[2]['blocks'][0]['id'], 'status': 'translated', 'translation': 'Перевод'}]})))

        async def render(_fn, _source, batch, *_):
            return ([{'id': b['id'], 'image': i} for i, b in enumerate(batch, 1)], ['012345'] * len(batch))

        with patch.object(full, 'MAX_IMAGE_BYTES', 10):
            translations = await full.translate(meter, None, batches, idx, {}, render, lambda _: None)
        self.assertEqual(set(translations), {'a', 'b'})
        self.assertEqual(meter.ask.await_count, 2)
        for call, key in zip(meter.ask.await_args_list, ('a', 'b')):
            self.assertEqual(call.args[2]['images'], [{'id': key, 'image': 1}])
            self.assertEqual(len(call.kwargs['images']), 1)

    async def test_translation_repairs_only_missing_id_and_rebinds_its_image(self):
        batch = [{'id': 'a', 'source': 'First'}, {'id': 'b', 'source': 'Second'}]
        idx = {key: {'visual': True} for key in ('a', 'b')}
        replies = iter([
            {'blocks': [{'id': 'a', 'status': 'translated', 'translation': 'Первый'}]},
            {'blocks': [{'id': 'b', 'status': 'translated', 'translation': 'Второй'}]},
        ])
        meter = SimpleNamespace(profile=PROFILE, ask=AsyncMock(side_effect=lambda *args, **kw: args[3](next(replies))))

        async def render(*_):
            return [{'id': 'a', 'image': 1}, {'id': 'b', 'image': 2}], ['image-a', 'image-b']

        actual = await full.translate(meter, None, [batch], idx, {}, render, lambda _: None)
        self.assertEqual(actual, {'a': 'Первый', 'b': 'Второй'})
        repair = meter.ask.await_args_list[1]
        self.assertEqual(repair.args[2]['blocks'], batch[1:])
        self.assertEqual(repair.args[2]['images'], [{'id': 'b', 'image': 1}])
        self.assertEqual(repair.kwargs['images'], ('image-b',))

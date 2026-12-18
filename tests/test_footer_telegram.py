import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pymupdf as pdf
from aiogram.filters.command import CommandObject

from manualbot import bot
from manualbot.preferences import PreferenceStore


class FooterTelegramTests(unittest.IsolatedAsyncioTestCase):
    async def test_saved_footer_is_attached_to_the_automatic_reply_even_if_setting_changes(self):
        url = 'https://example.org/shop/?category=audio'
        with pdf.open() as doc:
            doc.new_page().insert_text((50, 80), 'Volume settings.')
            doc.new_page().insert_text((50, 80), 'Connect the instrument.')
            raw = doc.tobytes()
        finished = asyncio.Event()
        outputs = []

        async def send(file, *, caption, **kwargs):
            with pdf.open(file.path) as result:
                outputs.append((file.filename, caption, result[0].get_text(), result[1].get_text(),
                                [link['uri'] for link in result[1].get_links()]))

        async def download(_, destination, **kwargs):
            destination.write_bytes(raw)

        client = SimpleNamespace(
            get_file=AsyncMock(return_value=SimpleNamespace(file_path='test')),
            download_file=download,
            session=SimpleNamespace(close=AsyncMock()),
        )
        m = SimpleNamespace(
            from_user=SimpleNamespace(id=101),
            document=SimpleNamespace(file_id='1', file_name='test.pdf', file_size=len(raw),
                                     mime_type='application/pdf'),
            answer=AsyncMock(), answer_document=send,
        )

        async def publish(progress, status):
            while not progress.final:
                progress.changed.clear()
                await progress.changed.wait()
            finished.set()

        async def poll(dp, *args, **kwargs):
            callbacks = {h.callback.__name__: h.callback for h in dp.message.handlers}

            async def command(args):
                await callbacks['set_footer'](m, CommandObject(prefix='/', command='footer', args=args))
                reply = m.answer.await_args
                self.assertTrue(reply.kwargs['link_preview_options'].is_disabled)
                return reply.args[0]

            self.assertIn(f'Сайт магазина → {url}', await command(f'{url} Сайт магазина'))
            self.assertIn('выключен', await command('off'))
            self.assertIn(f'Сайт магазина → {url}', await command('saved'))
            self.assertTrue(await callbacks['receive'](m))
            self.assertIn('выключен', await command('off'))
            await asyncio.wait_for(finished.wait(), 10)

        def fake_translation(_client, _prompt, payload, _model):
            glossary = {'Volume settings.': 'Настройки громкости.',
                        'Connect the instrument.': 'Подключите инструмент.'}
            return {k: glossary[value] for k, value in json.loads(payload).items()}, {}

        with (
            TemporaryDirectory() as work,
            patch.dict(os.environ, {'MANUALBOT_AUTO': '1', 'FUNPAY_API_KEY': 'fake',
                                     'BOT_TOKEN': 'fake', 'TELEGRAM_ALLOWED_IDS': '101',
                                     'MANUALBOT_DATA_DIR': work}, clear=True),
            patch.object(bot, 'load_dotenv'),
            patch.object(bot, '_create_bot', return_value=client),
            patch.object(bot.Progress, 'publish', publish),
            patch.object(bot.Dispatcher, 'start_polling', poll),
            patch.object(bot, 'ProcessPoolExecutor', side_effect=lambda **_: ThreadPoolExecutor(max_workers=1)),
            patch('manualbot.archive_packets.ask', side_effect=fake_translation) as gateway,
        ):
            await bot.run()
            self.assertFalse(PreferenceStore(Path(work) / 'preferences.sqlite3').get(101).active_footer.url)
            self.assertEqual(len(outputs), 1)
            name, caption, cover, page, urls = outputs[0]
            self.assertEqual(name, 'test_RU.pdf')
            self.assertNotIn('Сайт магазина', cover)
            self.assertIn('Сайт магазина', page)
            self.assertIn('Футер: 1 стр.', caption)
            self.assertEqual(urls, [url])
            gateway.assert_called_once()

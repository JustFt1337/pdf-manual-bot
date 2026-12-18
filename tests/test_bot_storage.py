"""Startup tests: no network or Telegram credentials are used."""
import logging
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from manualbot import __main__ as cli
from manualbot import bot


class BotStorageTests(unittest.TestCase):
    def test_bot_entry_reads_dotenv_and_keeps_private_logs_on_data_volume(self):
        async def fake_poll():
            logging.getLogger('manualbot').info('offline polling fixture')

        with TemporaryDirectory() as temp:
            root = Path(temp)
            # If startup mistakenly touches the default root, mkdir will fail.
            (root / 'local').write_text('not a writable directory')
            data = root / 'mount' / 'data'
            (root / '.env').write_text(f'MANUALBOT_DATA_DIR="{data}"\n')
            with (patch.dict(os.environ, {}, clear=True), patch.object(cli, 'ROOT', root),
                  patch.object(sys, 'argv', ['manualbot', 'bot']), patch.object(bot, 'run', fake_poll)):
                cli.main()
            log = data / 'bot.log'
            self.assertIn('offline polling fixture', log.read_text(encoding='utf-8'))
            self.assertEqual((root / 'local').read_text(), 'not a writable directory')
            if os.name == 'posix':
                self.assertEqual(log.stat().st_mode & 0o077, 0)
                self.assertEqual(data.stat().st_mode & 0o077, 0)

    def test_isolated_bot_never_opens_default_production_log(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with (patch.dict(os.environ, {'MANUALBOT_TEST_TELEGRAM': '1'}, clear=True),
                  patch.object(cli, 'ROOT', root)):
                with self.assertRaisesRegex(ValueError, 'Каталог данных'):
                    cli._run_logged_bot()
            self.assertFalse((root / 'local').exists())

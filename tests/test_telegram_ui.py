from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


from manualbot import bot
from manualbot.preferences import EXAMPLE, PreferenceStore
from manualbot.settings import Footer
from manualbot.telegram_ui import confirmation_keyboard, legacy_keyboard


class TelegramUITest(unittest.TestCase):
    def test_keyboards_offer_single_confirmation(self):
        nonce = 'a' * 32
        rows = confirmation_keyboard(nonce, {'edition': 'Перевести весь PDF'}).inline_keyboard
        self.assertEqual([(button.text, button.callback_data) for [button] in rows], [
            ('Перевести весь PDF', f'pdf:edition:{nonce}'),
            ('Отмена', f'pdf:close:{nonce}'),
        ])
        self.assertEqual([button.callback_data for [button] in legacy_keyboard(nonce).inline_keyboard],
                         [f'pdf:accept:{nonce}', f'pdf:reject:{nonce}'])

    def test_preferences_survive_reopen_and_are_per_user(self):
        with TemporaryDirectory() as td:
            path = Path(td) / 'preferences.sqlite3'
            store = PreferenceStore(path)
            custom = Footer('https://example.org','Мой футер')
            store.set_footer(101,'saved',custom)
            store.set_footer(102,'example')
            store.set_footer(101,'off')
            store = PreferenceStore(path)
            self.assertFalse(store.get(101).active_footer.url)
            self.assertEqual(store.get(102).active_footer,EXAMPLE)
            self.assertEqual(store.set_footer(101,'saved').active_footer,custom)
            with self.assertRaises(ValueError):
                store.set_footer(103,'saved')


class TelegramProxyTest(unittest.TestCase):
    def test_proxy_is_optional_and_configures_only_the_bot_session(self):
        with patch.object(bot, 'Bot') as factory, patch.object(bot, 'AiohttpSession') as session:
            self.assertIs(bot._create_bot('test-token', ''), factory.return_value)
            factory.assert_called_once_with('test-token')
            session.assert_not_called()

            proxy = 'socks5://127.0.0.1:1080'
            self.assertIs(bot._create_bot('test-token', proxy), factory.return_value)
            session.assert_called_once_with(proxy=proxy)
            factory.assert_called_with('test-token', session=session.return_value)

    def test_invalid_url_and_missing_proxy_dependency_have_safe_errors(self):
        missing = RuntimeError('mock-private-detail')
        missing.__cause__ = ImportError('mock-private-detail')
        with patch.object(bot, 'AiohttpSession', side_effect=missing) as session:
            with self.assertRaisesRegex(ValueError, 'TELEGRAM_PROXY_URL') as invalid:
                bot._create_bot('test-token', 'socks5://u:mock-private-detail@127.0.0.1:wrong')
            session.assert_not_called()
            self.assertNotIn('mock-private-detail', str(invalid.exception))

            with self.assertRaisesRegex(ValueError, 'aiohttp-socks') as unavailable:
                bot._create_bot('test-token', 'socks5://u:mock-private-detail@127.0.0.1:1080')
            self.assertNotIn('mock-private-detail', str(unavailable.exception))


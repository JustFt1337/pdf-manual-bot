"""Per-user settings in a portable SQLite file."""
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field

from .settings import Footer

EXAMPLE = Footer('https://pop-music.ru', 'pop-music.ru')


@dataclass(frozen=True)
class Preferences:
    mode: str = 'off'
    custom: Footer = field(default_factory=Footer)

    @property
    def active_footer(self):
        return EXAMPLE if self.mode == 'example' else self.custom if self.mode == 'saved' else Footer()


class PreferenceStore:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS preferences (
                user_id INTEGER PRIMARY KEY, mode TEXT NOT NULL,
                custom_url TEXT NOT NULL, custom_label TEXT NOT NULL)''')

    def get(self, user_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT mode,custom_url,custom_label FROM preferences WHERE user_id=?', (user_id,)).fetchone()
        return Preferences(row[0], Footer(*row[1:])) if row else Preferences()

    def set_footer(self, user_id, mode, custom=None):
        if mode not in ('off', 'example', 'saved') or (custom is not None and (mode != 'saved' or not custom.url)):
            raise ValueError('Неизвестный пресет футера.')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT custom_url,custom_label FROM preferences WHERE user_id=?', (user_id,)).fetchone()
            custom = custom if custom is not None else Footer(*row) if row else Footer()
            if mode == 'saved' and not custom.url:
                raise ValueError('Сначала задайте свой футер: /footer https://example.org Подпись')
            db.execute('''INSERT INTO preferences VALUES (?,?,?,?)
                ON CONFLICT(user_id) DO UPDATE SET mode=excluded.mode,
                custom_url=excluded.custom_url, custom_label=excluded.custom_label''',
                (user_id,mode,custom.url,custom.label))
        return Preferences(mode,custom)


def footer_command(store, user_id, args):
    args = (args or '').strip()
    if not args:
        return store.get(user_id)
    if args.lower() in ('off', 'example', 'saved'):
        return store.set_footer(user_id, args.lower())
    fields = args.split(maxsplit=1)
    custom = Footer(fields[0], fields[1] if len(fields) == 2 else '')
    return store.set_footer(user_id, 'saved', custom)

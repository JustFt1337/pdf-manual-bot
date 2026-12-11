"""Local, versioned cache of validated completion batches; no credentials."""
import hashlib
import json
import sqlite3
from contextlib import closing


class BatchCache:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS batches (key TEXT PRIMARY KEY, value TEXT NOT NULL)')

    @staticmethod
    def key(*parts):
        data = json.dumps(parts, ensure_ascii=False, sort_keys=True).encode('utf-8')
        return hashlib.sha256(data).hexdigest()

    def get(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT value FROM batches WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT OR REPLACE INTO batches VALUES (?,?)', (key,json.dumps(value,ensure_ascii=False)))

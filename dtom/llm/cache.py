"""Persistent response cache (SQLite). Identical requests are never sent twice."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def request_key(payload: dict, salt: str = "") -> str:
    return hashlib.sha256((salt + json.dumps(payload, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()


class Cache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, model TEXT, created REAL, body TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS slots (scope TEXT, t REAL)")

    def _db(self):
        db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        db.execute("PRAGMA busy_timeout=60000")
        return _Closing(db)

    def get(self, k):
        with self._db() as db:
            row = db.execute("SELECT body FROM r WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k, model, body):
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO r VALUES (?,?,?,?)", (k, model, time.time(), json.dumps(body)))

    def acquire(self, scope, per_minute, per_hour):
        """Rate limit shared by all worker processes. Blocks until a slot is free."""
        while True:
            now = time.time()
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("DELETE FROM slots WHERE t<?", (now - 3600,))
                h = db.execute("SELECT COUNT(*), MIN(t) FROM slots WHERE scope=?", (scope,)).fetchone()
                m = db.execute("SELECT COUNT(*), MIN(t) FROM slots WHERE scope=? AND t>?", (scope, now - 60)).fetchone()
                if h[0] < per_hour and m[0] < per_minute:
                    db.execute("INSERT INTO slots VALUES (?,?)", (scope, now))
                    db.execute("COMMIT")
                    return
                db.execute("COMMIT")
            wait = (m[1] + 60 - now) if m[0] >= per_minute else (h[1] + 3600 - now)
            time.sleep(min(max(wait, 0.2), 30))


class _Closing:
    """sqlite3 connections do not close on `with`; on Windows that leaves the file locked."""

    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, *a):
        self.db.close()

"""Content-hash cache, keyed per (document, classifier-chunk).

This granularity is deliberate. Requests are sent as groups of C documents, but
results are cached one document at a time. So a rerun after editing a single
document repays only that document's chunks, not its whole group — grouping
stays a wire-level optimisation and never costs you resumability.

The key covers the model, prompt version, chunk hash and document text, so
editing a classifier definition or bumping --prompt-version invalidates exactly
the affected entries and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


def make_key(model: str, prompt_version: str, chunk_hash: str, doc_text: str) -> str:
    h = hashlib.sha256()
    for part in (model, prompt_version, chunk_hash, doc_text):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self.conn.commit()

    def get_many(self, keys: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for i in range(0, len(keys), 900):  # stay under SQLite's variable limit
            window = keys[i : i + 900]
            placeholders = ",".join("?" * len(window))
            rows = self.conn.execute(
                f"SELECT k, v FROM kv WHERE k IN ({placeholders})", window
            ).fetchall()
            for k, v in rows:
                out[k] = json.loads(v)
        return out

    def set_many(self, items: dict[str, dict]) -> None:
        if not items:
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)",
            [(k, json.dumps(v, ensure_ascii=False)) for k, v in items.items()],
        )
        self.conn.commit()

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM kv").fetchone()[0]

    def close(self) -> None:
        self.conn.close()

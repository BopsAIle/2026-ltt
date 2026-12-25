"""Cache SQLite cho kết quả dự đoán, để bấm lại là ra ngay lúc trình bày.

Khoá có `checkpoint_mtime`: thay checkpoint thì cache cũ tự động không dùng lại.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import threading


class PredictionCache:
    def __init__(self, path: str | pathlib.Path):
        self.path = str(path)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS predictions (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5.0)

    @staticmethod
    def _encode(key: tuple) -> str:
        return "|".join(repr(part) for part in key)

    def get(self, key: tuple) -> list[dict] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM predictions WHERE key = ?", (self._encode(key),)
            ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def put(self, key: tuple, value: list[dict]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO predictions (key, value) VALUES (?, ?)",
                (self._encode(key), json.dumps(value)),
            )

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM predictions")

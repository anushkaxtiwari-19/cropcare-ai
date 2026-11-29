from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class PredictionDatabase:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL
            )""")

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def add(self, filename: str, predicted_class: str, confidence: float, probabilities: list[dict[str, Any]]) -> dict[str, Any]:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO predictions(filename, predicted_class, confidence, probabilities_json) VALUES (?, ?, ?, ?)",
                (filename, predicted_class, confidence, json.dumps(probabilities)),
            )
            row = connection.execute("SELECT * FROM predictions WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self.serialize(row)

    @staticmethod
    def serialize(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["probabilities"] = json.loads(result.pop("probabilities_json"))
        return result

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self.serialize(row) for row in rows]

    def delete(self, record_id: int) -> bool:
        with self.connect() as connection:
            cursor = connection.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
            return cursor.rowcount > 0

    def clear(self) -> int:
        with self.connect() as connection:
            cursor = connection.execute("DELETE FROM predictions")
            return cursor.rowcount

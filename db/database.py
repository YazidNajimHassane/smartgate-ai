from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path("smartgate.db")
SCHEMA_PATH = Path("db/schema.sql")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA_PATH.read_text())

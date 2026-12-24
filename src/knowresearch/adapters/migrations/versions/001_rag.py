"""纯 RAG SQLite 基线 schema。"""

import sqlite3


VERSION = "001"


def upgrade(conn: sqlite3.Connection) -> None:
    for table_name in ("documents", "traces"):
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                source TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                data TEXT NOT NULL
            )
            """
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{table_name}_kind "
            f"ON {table_name}(kind)"
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{table_name}_source "
            f"ON {table_name}(source)"
        )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_messages (
            session_id TEXT PRIMARY KEY,
            messages TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            summary TEXT DEFAULT ''
        )
        """
    )

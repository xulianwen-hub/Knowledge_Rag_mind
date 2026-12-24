import sqlite3

from knowresearch.adapters.migrations import ensure_latest, get_current_version


def test_rag_migration_creates_only_rag_tables(tmp_path):
    db_path = str(tmp_path / "rag.db")
    ensure_latest(db_path)
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {"documents", "traces", "session_messages"} <= tables
    assert "long_term_memory" not in tables
    assert "skills" not in tables
    assert "working_memory" not in tables
    assert get_current_version(db_path) == "001"

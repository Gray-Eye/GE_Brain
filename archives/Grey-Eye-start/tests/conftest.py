"""Shared fixtures and helpers for GE_light tests."""

import os
import tempfile
import shutil
import sqlite3
import time
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures: temporary directories and files
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_data_dir():
    """Provide a temporary data directory and clean it up."""
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def tmp_db_path():
    """Provide a temporary sqlite database path."""
    _, path = tempfile.mkstemp(suffix=".db")
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Fixtures: mock engine / memory / history for integration tests
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm_engine():
    """A MagicMock that mimics LLMEngine.chat()."""
    engine = MagicMock()
    engine.chat.return_value = {"content": "Mock response", "tokens": 10, "tps": 20.0}
    engine.is_thinking_model.return_value = False
    engine.get_status.return_value = (True, True, None)
    return engine


@pytest.fixture
def mock_memory():
    """A MagicMock that mimics MemoryEngine key methods."""
    mem = MagicMock()
    mem.cursor = MagicMock()
    mem.cursor.fetchone.return_value = None
    mem.cursor.fetchall.return_value = []
    mem.get_conversation_history.return_value = []
    mem.get_interaction_dates.return_value = []
    mem.get_stats.return_value = {
        "total_interactions": 0,
        "avg_tokens_per_response": 0,
        "avg_tps": 0,
        "avg_response_time": 0,
    }
    return mem


@pytest.fixture
def mock_history():
    """A MagicMock that mimics HistoryManager key methods."""
    hist = MagicMock()
    hist.get_context.return_value = [{"role": "system", "content": "test"}]
    hist.add_message = MagicMock()
    return hist


# ---------------------------------------------------------------------------
# Helper: in-memory SQLite database
# ---------------------------------------------------------------------------

@pytest.fixture
def in_memory_db():
    """Create an in-memory SQLite connection with the memory schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS telemetry (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp REAL, role TEXT, content TEXT,
        tokens INTEGER DEFAULT 0, tps REAL DEFAULT 0,
        response_time REAL DEFAULT 0, total_duration REAL DEFAULT 0,
        ttft REAL DEFAULT 0, thinking_tokens INTEGER DEFAULT 0,
        answer_tokens INTEGER DEFAULT 0
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS summaries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp REAL, original_messages TEXT,
        summary TEXT, message_count INTEGER
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        start_time REAL, end_time REAL,
        session_metadata TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions_summary (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER, start_time REAL,
        duration_sec REAL, msg_count INTEGER,
        avg_tps REAL, core_topic TEXT, sentiment TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS day_logs (
        date TEXT PRIMARY KEY,
        total_duration REAL, session_count INTEGER,
        peak_hour INTEGER, hardware_efficiency REAL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sync_state (
        key TEXT PRIMARY KEY, last_id INTEGER
    )""")
    conn.execute("INSERT OR IGNORE INTO sync_state (key, last_id) VALUES ('last_synced_telemetry', 0)")
    conn.commit()
    yield conn
    conn.close()

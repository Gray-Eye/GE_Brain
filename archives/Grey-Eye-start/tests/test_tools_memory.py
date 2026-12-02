"""Tests for tools.memory — extract function."""

import os
import tempfile
import sqlite3

import pytest

from tools.memory import extract


class TestExtract:
    def test_extract_nonexistent_db(self):
        pytest.importorskip("pandas")
        result = extract("/nonexistent/path.db", tempfile.mkdtemp())
        assert result is None

    def test_extract_existing_db(self, tmp_data_dir):
        pytest.importorskip("pandas")
        """extract reads telemetry and summaries from a SQLite DB
        and writes parquet files. pandas and pyarrow must be available."""
        db_path = os.path.join(tmp_data_dir, "ge_memory.db")
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE telemetry (id INTEGER, role TEXT, content TEXT)")
        conn.execute("INSERT INTO telemetry VALUES (1, 'user', 'hello')")
        conn.execute("CREATE TABLE summaries (id INTEGER, summary TEXT)")
        conn.execute("INSERT INTO summaries VALUES (1, 'test summary')")
        conn.commit()
        conn.close()

        output = os.path.join(tmp_data_dir, "output")
        os.makedirs(output)
        extract(db_path, output)
        # Should not crash; parquet files only exist if pandas is installed

"""Tests for tools.db — inspect function."""

import os
import sqlite3
import tempfile

from tools.db import inspect


class TestDbInspect:
    def test_inspect_nonexistent_db(self):
        inspect("/nonexistent/path.db")
        # Should not crash

    def test_inspect_existing_db(self, tmp_db_path):
        conn = sqlite3.connect(tmp_db_path)
        conn.execute("CREATE TABLE test_table (id INTEGER, name TEXT)")
        conn.execute("INSERT INTO test_table VALUES (1, 'alice')")
        conn.commit()
        conn.close()

        # Should not crash
        inspect(tmp_db_path)

    def test_inspect_with_table_filter(self, tmp_db_path):
        conn = sqlite3.connect(tmp_db_path)
        conn.execute("CREATE TABLE t1 (id INTEGER)")
        conn.execute("CREATE TABLE t2 (id INTEGER)")
        conn.commit()
        conn.close()

        inspect(tmp_db_path, tables={"t1"})
        # Should not crash

"""Tests for ge_utils.logger — _SQLiteHandler, setup_logger."""

import logging
import os
import tempfile

from ge_utils.logger import _SQLiteHandler, setup_logger, get_logger


class TestSQLiteHandler:
    """_SQLiteHandler writes logs to SQLite correctly."""

    def test_init_creates_table(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        rows = handler.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='event_logs'"
        ).fetchall()
        assert len(rows) == 1
        handler.close()

    def test_emit_stores_record(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        logger = logging.getLogger("test_emit")
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)

        logger.info("hello info")
        logger.warning("uh oh warning")

        rows = handler.conn.execute(
            "SELECT level, msg FROM event_logs ORDER BY id"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0] == ("INFO", "hello info")
        assert rows[1] == ("WARNING", "uh oh warning")
        handler.close()

    def test_emit_with_module_info(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        logger = logging.getLogger("test_module")
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)

        logger.error("oops", exc_info=False)

        row = handler.conn.execute(
            "SELECT level, msg, module FROM event_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert row[0] == "ERROR"
        assert row[1] == "oops"
        # module should be 'test_logger' (this test file)
        assert row[2] == "test_logger"
        handler.close()

    def test_close_closes_connection(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        handler.close()
        assert handler.conn is None

    def test_level_filtering(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("test_level")
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)

        logger.debug("should not appear")
        logger.info("should not appear either")
        logger.warning("this should appear")
        logger.error("this too")

        rows = handler.conn.execute(
            "SELECT level, msg FROM event_logs ORDER BY id"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0][0] == "WARNING"
        handler.close()

    def test_nested_directory_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "sub", "nested", "test.db")
            handler = _SQLiteHandler(db_path)
            assert os.path.exists(os.path.dirname(db_path))
            handler.close()

    def test_multiple_emits(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        logger = logging.getLogger("test_multi")
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)

        for i in range(100):
            logger.info(f"msg {i}")

        rows = handler.conn.execute(
            "SELECT COUNT(*) FROM event_logs"
        ).fetchone()
        assert rows[0] == 100
        handler.close()

    def test_pragma_journal_mode(self, tmp_db_path):
        handler = _SQLiteHandler(tmp_db_path)
        row = handler.conn.execute("PRAGMA journal_mode").fetchone()
        assert row[0] == "wal"
        handler.close()


class TestSetupLogger:
    """setup_logger creates configured logger."""

    def test_setup_logger_basic(self, monkeypatch, tmp_db_path):
        # Avoid creating actual data dir by patching _SQLiteHandler
        # We'll just test the parts we can without side effects
        logger = setup_logger(name="test_ge", level=logging.DEBUG, console_level=logging.DEBUG)
        assert logger.name == "test_ge"
        assert logger.level == logging.DEBUG
        assert len(logger.handlers) >= 2  # StreamHandler + SQLiteHandler

        # Clean up
        for h in logger.handlers:
            h.close()
        logger.handlers.clear()

    def test_get_logger(self):
        logger = get_logger("test_get")
        assert logger.name == "test_get"

    def test_get_logger_default(self):
        logger = get_logger()
        assert logger.name == "GE"

    def test_setup_logger_replaces_handlers(self, monkeypatch, tmp_db_path):
        logger = setup_logger(name="test_replace")
        original_handlers = list(logger.handlers)
        logger2 = setup_logger(name="test_replace")
        # Handlers should have been cleared and re-added
        assert len(logger2.handlers) >= 2
        # Original handlers are closed/removed
        for h in logger.handlers:
            h.close()
        logger.handlers.clear()

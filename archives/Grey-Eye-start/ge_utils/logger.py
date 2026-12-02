import logging, sys, os, sqlite3

class _SQLiteHandler(logging.Handler):
    def __init__(self, db_path):
        super().__init__()
        self.db_path = db_path
        self.conn = None
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS event_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL, level TEXT, name TEXT, msg TEXT,
            module TEXT, func TEXT, line INTEGER
        )""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_event_logs_ts ON event_logs(ts)")
        self.conn.commit()

    def emit(self, record):
        self.conn.execute(
            "INSERT INTO event_logs (ts, level, name, msg, module, func, line) VALUES (?,?,?,?,?,?,?)",
            (record.created, record.levelname, record.name, record.getMessage(),
             record.module, record.funcName, record.lineno))
        self.conn.commit()

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None
        super().close()


def setup_logger(name="GE", level=logging.INFO, console_level=logging.WARNING):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(console_level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    db_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    sh = _SQLiteHandler(os.path.join(db_dir, "ge_info_log.db"))
    sh.setLevel(level)
    logger.addHandler(sh)

    for lib in ("httpx", "transformers", "sentence_transformers", "urllib3", "httpcore"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    return logger


def get_logger(name="GE"):
    return logging.getLogger(name)


if __name__ == "__main__":
    import tempfile
    handler = _SQLiteHandler(tempfile.mktemp(suffix=".db"))
    log = logging.getLogger("test_logger")
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    log.info("hello world")
    log.warning("uh oh")
    rows = handler.conn.execute("SELECT level, msg FROM event_logs ORDER BY id").fetchall()
    assert len(rows) == 2
    assert rows[0] == ("INFO", "hello world")
    assert rows[1] == ("WARNING", "uh oh")
    handler.close()

    l = setup_logger("test_setup")
    assert l.name == "test_setup"
    assert l.level == logging.INFO
    assert len(l.handlers) >= 2

    print("all logger checks passed")

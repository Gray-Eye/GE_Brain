import os
import platform
import re
import sqlite3
import sys
import time
import json
import uuid
import psutil


# ---------------------------------------------------------------------------
# PII masking patterns (opt-in, off by default)
# ---------------------------------------------------------------------------
PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"sk-[a-zA-Z0-9_-]{20,}"), "[API_KEY]"),
    (re.compile(r"Bearer\s+[a-zA-Z0-9-_.]+"), "[BEARER_TOKEN]"),
    (re.compile(r"(eyJ[a-zA-Z0-9_-]+\.){2}[a-zA-Z0-9_-]+"), "[JWT_TOKEN]"),
]


def mask_content(text: str) -> str:
    """Replace known PII patterns with placeholder tokens.

    Applies all PII_PATTERNS regex substitutions. Idempotent — already-masked
    tokens are not matched again.
    """
    if not text:
        return text
    result = text
    for pattern, replacement in PII_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


class MemoryEngine:
    def __init__(self, data_dir=None, enable_pii_masking=False, max_telemetry_rows=10000):
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        os.makedirs(data_dir, exist_ok=True)
        memdir = os.path.join(data_dir, "memory")
        os.makedirs(memdir, exist_ok=True)
        self.db_path = os.path.join(memdir, "ge_memory.db")
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
        self.db_dir = memdir
        self.enable_pii_masking = enable_pii_masking
        self.max_telemetry_rows = max_telemetry_rows
        self._setup()
        self._update_hardware_profile()

    def _setup(self):
        self.cursor.executescript("""
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, role TEXT, content TEXT,
                tokens INTEGER DEFAULT 0, tps REAL DEFAULT 0,
                response_time REAL DEFAULT 0, total_duration REAL DEFAULT 0,
                ttft REAL DEFAULT 0, thinking_tokens INTEGER DEFAULT 0,
                answer_tokens INTEGER DEFAULT 0,
                cpu_percent REAL DEFAULT 0, ram_percent REAL DEFAULT 0,
                temperature_cpu REAL DEFAULT 0, hardware_id TEXT
            );
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, original_messages TEXT,
                summary TEXT, message_count INTEGER
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time REAL, end_time REAL,
                session_metadata TEXT
            );
            CREATE TABLE IF NOT EXISTS sessions_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER, start_time REAL,
                duration_sec REAL, msg_count INTEGER,
                avg_tps REAL, core_topic TEXT, sentiment TEXT
            );
            CREATE TABLE IF NOT EXISTS day_logs (
                date TEXT PRIMARY KEY,
                total_duration REAL, session_count INTEGER,
                peak_hour INTEGER, hardware_efficiency REAL
            );
            CREATE TABLE IF NOT EXISTS sync_state (
                key TEXT PRIMARY KEY, last_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS session_dumps (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                agent           TEXT NOT NULL,
                session_id      TEXT NOT NULL,
                date            TEXT NOT NULL,
                full_content    TEXT NOT NULL,
                source          TEXT NOT NULL DEFAULT 'direct',
                created_at      TEXT DEFAULT (datetime('now', 'localtime'))
            );
            CREATE INDEX IF NOT EXISTS idx_sd_agent ON session_dumps(agent);
            CREATE INDEX IF NOT EXISTS idx_sd_date ON session_dumps(date);
            CREATE INDEX IF NOT EXISTS idx_sd_session ON session_dumps(session_id);
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS hardware_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hardware_id TEXT UNIQUE,
                first_seen REAL,
                last_seen REAL,
                session_count INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0,
                avg_tps REAL,
                cpu_name TEXT,
                cpu_arch TEXT,
                cpu_bits INTEGER,
                cpu_cores INTEGER,
                cpu_physical_cores INTEGER,
                cpu_freq_mhz INTEGER,
                ram_total_gb REAL,
                ram_available_gb REAL,
                os_type TEXT,
                os_version TEXT,
                os_release TEXT,
                python_version TEXT,
                gpu_name TEXT,
                gpu_memory_total_mb INTEGER,
                gpu_available BOOLEAN,
                hardware_json TEXT
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS hardware_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                hardware_id TEXT,
                cpu_percent REAL,
                ram_percent REAL,
                cpu_temp REAL,
                tokens_per_second REAL,
                response_time REAL,
                model_name TEXT
            )
        """)
        self.cursor.execute("INSERT OR IGNORE INTO sync_state (key, last_id) VALUES ('last_synced_telemetry', 0)")
        self.conn.commit()

    def _get_hardware_id(self):
        hw_id_file = os.path.join(self.db_dir, ".hardware_id")
        if os.path.exists(hw_id_file):
            with open(hw_id_file) as f:
                return f.read().strip()
        hw_id = uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"{platform.node()}-{platform.machine()}-{psutil.cpu_count()}"
        ).hex[:16]
        os.makedirs(self.db_dir, exist_ok=True)
        with open(hw_id_file, "w") as f:
            f.write(hw_id)
        return hw_id

    def _get_system_metrics(self):
        cpu_percent = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory()
        ram_percent = ram.percent
        try:
            temps = psutil.sensors_temperatures()
            cpu_temp = 0.0
            for name, entries in temps.items():
                if name in ("coretemp", "cpu_thermal", "k10temp"):
                    cpu_temp = entries[0].current if entries else 0.0
                    break
        except AttributeError:
            cpu_temp = 0.0
        return cpu_percent, ram_percent, cpu_temp

    def _get_hardware_info(self):
        cpu_name = platform.processor()
        cpu_arch = platform.machine()
        cpu_bits = 64 if sys.maxsize > 2**32 else 32
        cpu_cores = psutil.cpu_count(logical=True)
        cpu_physical = psutil.cpu_count(logical=False)
        cpu_freq = psutil.cpu_freq()
        cpu_freq_mhz = int(cpu_freq.max) if cpu_freq and cpu_freq.max else 0
        ram = psutil.virtual_memory()
        ram_total_gb = round(ram.total / (1024**3), 2)
        ram_avail_gb = round(ram.available / (1024**3), 2)
        os_type = platform.system()
        os_version = platform.version()
        os_release = platform.release()
        py_ver = platform.python_version()
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                parts = result.stdout.strip().split(", ")
                gpu_name = parts[0] if len(parts) > 0 else ""
                gpu_mem = parts[1].replace(" MiB", "") if len(parts) > 1 else "0"
                gpu_available = True
            else:
                gpu_name, gpu_mem, gpu_available = "", 0, False
        except Exception:
            gpu_name, gpu_mem, gpu_available = "", 0, False
        return {
            "hardware_id": self._get_hardware_id(),
            "cpu_name": cpu_name,
            "cpu_arch": cpu_arch,
            "cpu_bits": cpu_bits,
            "cpu_cores": cpu_cores,
            "cpu_physical_cores": cpu_physical,
            "cpu_freq_mhz": cpu_freq_mhz,
            "ram_total_gb": ram_total_gb,
            "ram_available_gb": ram_avail_gb,
            "os_type": os_type,
            "os_version": os_version,
            "os_release": os_release,
            "python_version": py_ver,
            "gpu_name": gpu_name,
            "gpu_memory_total_mb": int(gpu_mem) if gpu_mem else 0,
            "gpu_available": gpu_available,
        }

    def _update_hardware_profile(self):
        info = self._get_hardware_info()
        hw_id = info.pop("hardware_id")
        now = time.time()
        try:
            self.cursor.execute("""
                INSERT INTO hardware_profiles (
                    hardware_id, first_seen, last_seen, cpu_name, cpu_arch,
                    cpu_bits, cpu_cores, cpu_physical_cores, cpu_freq_mhz,
                    ram_total_gb, ram_available_gb, os_type, os_version,
                    os_release, python_version, gpu_name, gpu_memory_total_mb,
                    gpu_available, session_count, total_tokens, avg_tps
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,0,0.0)
            """, (hw_id, now, now) + tuple(info.values()))
        except sqlite3.IntegrityError:
            self.cursor.execute("""
                UPDATE hardware_profiles SET
                    last_seen=?, ram_available_gb=?, os_version=?, os_release=?,
                    session_count = session_count + 1
                WHERE hardware_id=?
            """, (time.time(), info["ram_available_gb"], info["os_version"],
                  info["os_release"], hw_id))

    def _log_hardware_performance(self, cpu_percent, ram_percent, cpu_temp, tps=0.0, response_time=0.0, model_name=""):
        self.cursor.execute("""
            INSERT INTO hardware_performance (timestamp, hardware_id, cpu_percent,
                ram_percent, cpu_temp, tokens_per_second, response_time, model_name)
            VALUES (?,?,?,?,?,?,?,?)
        """, (time.time(), self._get_hardware_id(), cpu_percent, ram_percent,
              cpu_temp, tps, response_time, model_name))

    def _insert(self, table, **kw):
        cols, vals = zip(*kw.items()) if kw else ((), ())
        placeholders = ",".join("?" for _ in vals)
        self.cursor.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})", vals)
        self.conn.commit()

    def mask_content(self, text: str) -> str:
        """Instance-level delegate to module-level mask_content.

        Applies PII pattern replacement on the given text.
        """
        return mask_content(text)

    def _enforce_retention(self):
        """Prune oldest telemetry rows when count exceeds max_telemetry_rows.

        Deletes rows to bring the total to 80% of max, then runs
        incremental vacuum to reclaim space.
        """
        self.cursor.execute("SELECT COUNT(*) FROM telemetry")
        count = self.cursor.fetchone()[0]
        if count > self.max_telemetry_rows:
            target = int(self.max_telemetry_rows * 0.8)
            excess = count - target
            self.cursor.execute(
                "DELETE FROM telemetry WHERE id IN ("
                " SELECT id FROM telemetry ORDER BY id ASC LIMIT ?"
                ")",
                (excess,),
            )
            self.conn.commit()
            self.conn.execute("PRAGMA incremental_vacuum")

    def log_interaction(self, role, content, tokens=0, tps=0.0, response_time=0.0,
                        total_duration=0.0, ttft=0.0, thinking_tokens=0, answer_tokens=0,
                        cpu_percent=0.0, ram_percent=0.0, temperature_cpu=0.0, hardware_id=""):
        if not hardware_id:
            hardware_id = self._get_hardware_id()
        # PII masking (opt-in)
        if self.enable_pii_masking and content:
            content = mask_content(content)
        self._insert("telemetry",
            timestamp=time.time(), role=role, content=content, tokens=tokens, tps=tps,
            response_time=response_time, total_duration=total_duration, ttft=ttft,
            thinking_tokens=thinking_tokens, answer_tokens=answer_tokens,
            cpu_percent=cpu_percent, ram_percent=ram_percent,
            temperature_cpu=temperature_cpu, hardware_id=hardware_id)
        self._enforce_retention()

    def log_summary(self, original_messages, summary, message_count):
        self._insert("summaries", timestamp=time.time(), original_messages=original_messages, summary=summary, message_count=message_count)

    def get_conversation_history(self, limit=50):
        self.cursor.execute("SELECT timestamp, role, content, tokens, tps, response_time FROM telemetry ORDER BY timestamp DESC LIMIT ?", (limit,))
        return self.cursor.fetchall()

    def get_interaction_dates(self, limit=7):
        self.cursor.execute("SELECT DISTINCT strftime('%Y-%m-%d', datetime(timestamp, 'unixepoch', 'localtime')) FROM telemetry WHERE role='user' ORDER BY 1 DESC LIMIT ?", (limit,))
        return [r[0] for r in self.cursor.fetchall() if r[0]]

    def get_stats(self):
        self.cursor.execute("SELECT COUNT(*) FROM telemetry")
        total = self.cursor.fetchone()[0]
        self.cursor.execute("SELECT AVG(tokens), AVG(tps) FROM telemetry WHERE role LIKE 'assistant%' AND tokens > 0")
        row = self.cursor.fetchone()
        self.cursor.execute("SELECT AVG(response_time) FROM telemetry WHERE role LIKE 'assistant%' AND response_time > 0")
        rt = self.cursor.fetchone()[0] or 0
        return {"total_interactions": total, "avg_tokens_per_response": row[0] or 0, "avg_tps": row[1] or 0, "avg_response_time": rt}

    def start_session(self, metadata=None):
        self._insert("sessions", start_time=time.time(), end_time=None, session_metadata=json.dumps(metadata or {}))
        return self.cursor.lastrowid

    def end_session(self, session_id):
        self.cursor.execute("UPDATE sessions SET end_time=? WHERE id=? AND end_time IS NULL", (time.time(), session_id))
        self.conn.commit()

    def finalize_medium_memory_session(self, session_id, start_time, duration, msg_count, avg_tps, core_topic, sentiment):
        self._insert("sessions_summary",
            session_id=session_id, start_time=start_time, duration_sec=duration,
            msg_count=msg_count, avg_tps=avg_tps, core_topic=core_topic, sentiment=sentiment)

    def update_day_log(self, date_str, duration, tps):
        self.cursor.execute("SELECT total_duration, session_count, hardware_efficiency FROM day_logs WHERE date=?", (date_str,))
        row = self.cursor.fetchone()
        if row:
            new_count = row["session_count"] + 1
            new_hw = ((row["hardware_efficiency"] * row["session_count"]) + tps) / new_count
            self.cursor.execute("UPDATE day_logs SET total_duration=total_duration+?, session_count=?, hardware_efficiency=? WHERE date=?", (duration, new_count, new_hw, date_str))
        else:
            self._insert("day_logs", date=date_str, total_duration=duration, session_count=1, peak_hour=int(time.strftime("%H")), hardware_efficiency=tps)
        self.conn.commit()

    def get_session_stats(self, session_id=None):
        if session_id:
            self.cursor.execute("SELECT start_time, end_time, session_metadata FROM sessions WHERE id=?", (session_id,))
            s = self.cursor.fetchone()
            if not s:
                return {}
            return {"id": session_id, "start_time": s["start_time"], "end_time": s["end_time"],
                    "duration": (s["end_time"] or time.time()) - s["start_time"],
                    "metadata": json.loads(s["session_metadata"]) if s["session_metadata"] else {}}
        self.cursor.execute("SELECT COUNT(*), AVG(end_time-start_time) FROM sessions")
        r = self.cursor.fetchone()
        return {"total_sessions": r[0] or 0, "avg_duration_seconds": r[1] or 0, "avg_messages_per_session": 0}

    def forget_last_n_minutes(self, minutes):
        cutoff = time.time() - minutes * 60
        self.cursor.execute("DELETE FROM telemetry WHERE timestamp>?", (cutoff,))
        deleted = self.cursor.rowcount
        self.conn.commit()
        return deleted

    def clear_all(self):
        for t in ("telemetry", "summaries"):
            self.cursor.execute(f"DELETE FROM {t}")
        self.conn.commit()

    def sync_to_access_layer(self):
        if not hasattr(self, "rag") or not self.rag.is_ready():
            return
        import json
        self.cursor.execute('SELECT last_id FROM sync_state WHERE key="last_synced_telemetry"')
        last_id = self.cursor.fetchone()[0]
        self.cursor.execute("SELECT id, timestamp, role, content FROM telemetry WHERE id > ? AND content IS NOT NULL ORDER BY id ASC", (last_id,))
        new_msgs = [dict(r) for r in self.cursor.fetchall()]
        if not new_msgs:
            return
        self.rag.add_conversations(new_msgs)
        max_id = new_msgs[-1]["id"]
        self.cursor.execute('UPDATE sync_state SET last_id=? WHERE key="last_synced_telemetry"', (max_id,))
        self.conn.commit()

    def dump_session(self, agent: str, session_id: str, date: str, full_content: str, source: str = "direct"):
        self._insert("session_dumps",
            agent=agent,
            session_id=session_id,
            date=date,
            full_content=full_content,
            source=source)

    def get_session_dumps(self, agent: str | None = None, session_id: str | None = None, limit: int = 50) -> list[dict]:
        where = []
        params = []
        if agent:
            where.append("agent = ?")
            params.append(agent)
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        sql = "SELECT * FROM session_dumps"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.cursor.execute(sql, params).fetchall()]

    def semantic_recall(self, query, k=3):
        results = []
        if hasattr(self, "rag") and self.rag.is_ready():
            results.extend(self.rag.query(query, k))
        try:
            from .knowledge_router import KnowledgeRouter
            router = KnowledgeRouter()
            ka_results, _, _ = router.query(query, k=k)
            results.extend(ka_results)
        except Exception:
            pass
        return results

    def close(self):
        self.conn.close()


if __name__ == "__main__":
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    me = MemoryEngine(data_dir=tmp)
    sid = me.start_session({"test": True})
    assert sid > 0
    me.log_interaction("user", "hello")
    me.log_interaction("assistant", "hi", tokens=10, tps=5.0)
    h = me.get_conversation_history()
    assert len(h) >= 2
    s = me.get_stats()
    assert s["total_interactions"] >= 2
    me.end_session(sid)
    dates = me.get_interaction_dates()
    assert isinstance(dates, list)
    # Test session_dumps
    me.dump_session("test-agent", "test-session-001", "2026-07-03", "Full test content here")
    dumps = me.get_session_dumps(agent="test-agent")
    assert len(dumps) == 1
    assert dumps[0]["agent"] == "test-agent"
    assert dumps[0]["full_content"] == "Full test content here"
    me.close()
    shutil.rmtree(tmp)
    print("memory_engine OK")

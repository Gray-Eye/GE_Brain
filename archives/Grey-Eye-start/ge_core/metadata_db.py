import sqlite3
import os
import time
import json

class MetadataDB:
    def __init__(self, db_path=None):
        if db_path is None:
            db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "metadata.db")
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.row_factory = sqlite3.Row
        self._setup()

    def _setup(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS speakers (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                speaker_type TEXT NOT NULL,
                domain_affinities TEXT
            );
            CREATE TABLE IF NOT EXISTS channels (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                storage_path TEXT NOT NULL,
                created_at REAL DEFAULT (strftime('%%s', 'now'))
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY,
                start_time REAL NOT NULL,
                end_time REAL,
                project TEXT,
                session_type TEXT,
                metadata_json TEXT
            );
            CREATE TABLE IF NOT EXISTS chunks_workspace_knowledge (
                id INTEGER PRIMARY KEY,
                session_id INTEGER REFERENCES sessions(id),
                speaker_id INTEGER REFERENCES speakers(id),
                timestamp REAL NOT NULL,
                content_hash TEXT UNIQUE NOT NULL,
                content TEXT NOT NULL,
                embedding_id INTEGER,
                source_path TEXT,
                label TEXT
            );
            CREATE TABLE IF NOT EXISTS chunks_knowledge_artificial (
                id INTEGER PRIMARY KEY,
                session_id INTEGER REFERENCES sessions(id),
                speaker_id INTEGER REFERENCES speakers(id),
                timestamp REAL NOT NULL,
                content_hash TEXT UNIQUE NOT NULL,
                content TEXT NOT NULL,
                embedding_id INTEGER,
                feeding_source TEXT NOT NULL DEFAULT 'manual',
                source_path TEXT,
                label TEXT
            );
            CREATE TABLE IF NOT EXISTS chunks_rag_docs (
                id INTEGER PRIMARY KEY,
                timestamp REAL NOT NULL,
                content_hash TEXT UNIQUE NOT NULL,
                content TEXT NOT NULL,
                embedding_id INTEGER,
                document_format TEXT NOT NULL DEFAULT 'pdf',
                user_label TEXT,
                file_path TEXT NOT NULL,
                page_count INTEGER,
                total_chunks INTEGER
            );
        """)
        self.conn.commit()

    def add_speaker(self, name, speaker_type, domain_affinities=None):
        self.conn.execute(
            "INSERT OR IGNORE INTO speakers (name, speaker_type, domain_affinities) VALUES (?, ?, ?)",
            (name, speaker_type, json.dumps(domain_affinities or []))
        )
        self.conn.commit()

    def add_channel(self, name, description, storage_path):
        self.conn.execute(
            "INSERT OR IGNORE INTO channels (name, description, storage_path) VALUES (?, ?, ?)",
            (name, description, str(storage_path))
        )
        self.conn.commit()

    def add_chunk(self, table, content, timestamp=None, source_path=None, label=None, **extra):
        import hashlib
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        timestamp = timestamp or time.time()
        cols = ["timestamp", "content_hash", "content", "source_path", "label"]
        vals = [timestamp, content_hash, content, str(source_path or ""), label or ""]
        for k, v in extra.items():
            cols.append(k)
            vals.append(v)
        placeholders = ",".join("?" for _ in vals)
        try:
            cursor = self.conn.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})", vals)
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            return None  # duplicate

    def get_chunks_by_channel(self, channel_name, limit=100):
        table_map = {
            "workspace_knowledge": "chunks_workspace_knowledge",
            "knowledge_artificial": "chunks_knowledge_artificial",
            "rag_docs": "chunks_rag_docs",
        }
        table = table_map.get(channel_name)
        if not table:
            return []
        cursor = self.conn.execute(f"SELECT * FROM {table} ORDER BY timestamp DESC LIMIT ?", (limit,))
        return [dict(r) for r in cursor.fetchall()]

    def close(self):
        self.conn.close()

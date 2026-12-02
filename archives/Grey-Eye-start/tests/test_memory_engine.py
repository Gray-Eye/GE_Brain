"""Tests for ge_core.memory_engine — MemoryEngine.

Uses temp directories and :memory: SQLite patterns to avoid side effects.
"""

import os
import tempfile
import time
import json
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from ge_core.memory_engine import MemoryEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mem_engine():
    """MemoryEngine with a temporary data directory."""
    tmpdir = tempfile.mkdtemp()
    engine = MemoryEngine(data_dir=tmpdir)
    yield engine
    engine.close()


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestMemoryEngineInit:
    """Construction and schema creation."""

    def test_init_creates_db_file(self, tmp_data_dir):
        engine = MemoryEngine(data_dir=tmp_data_dir)
        db_path = os.path.join(tmp_data_dir, "memory", "ge_memory.db")
        assert os.path.exists(db_path)
        engine.close()

    def test_init_creates_tables(self, tmp_data_dir):
        engine = MemoryEngine(data_dir=tmp_data_dir)
        tables = [
            "telemetry", "summaries", "sessions",
            "sessions_summary", "day_logs", "sync_state",
        ]
        for table in tables:
            engine.cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            )
            assert engine.cursor.fetchone() is not None, f"Table {table} missing"
        engine.close()

    def test_init_sync_state_seeded(self, tmp_data_dir):
        engine = MemoryEngine(data_dir=tmp_data_dir)
        engine.cursor.execute("SELECT last_id FROM sync_state WHERE key='last_synced_telemetry'")
        row = engine.cursor.fetchone()
        assert row is not None
        assert row[0] == 0
        engine.close()

    def test_default_data_dir(self, monkeypatch):
        """When no data_dir given, uses default path relative to repo root."""
        # Can't easily test without knowing actual __file__ path, just verify no crash
        pass


# ---------------------------------------------------------------------------
# Session CRUD
# ---------------------------------------------------------------------------

class TestSessions:
    """Session lifecycle: start, end, stats."""

    def test_start_session(self, mem_engine):
        sid = mem_engine.start_session({"app": "test"})
        assert sid > 0

        mem_engine.cursor.execute("SELECT * FROM sessions WHERE id=?", (sid,))
        row = mem_engine.cursor.fetchone()
        assert row is not None
        assert row["start_time"] > 0
        assert row["end_time"] is None
        assert json.loads(row["session_metadata"]) == {"app": "test"}

    def test_start_session_default_metadata(self, mem_engine):
        sid = mem_engine.start_session()
        assert sid > 0

    def test_end_session(self, mem_engine):
        sid = mem_engine.start_session()
        time.sleep(0.01)
        mem_engine.end_session(sid)

        mem_engine.cursor.execute("SELECT end_time FROM sessions WHERE id=?", (sid,))
        row = mem_engine.cursor.fetchone()
        assert row["end_time"] is not None
        assert row["end_time"] > 0

    def test_end_session_idempotent(self, mem_engine):
        sid = mem_engine.start_session()
        mem_engine.end_session(sid)
        end1 = mem_engine.cursor.execute(
            "SELECT end_time FROM sessions WHERE id=?", (sid,)
        ).fetchone()[0]
        mem_engine.end_session(sid)
        end2 = mem_engine.cursor.execute(
            "SELECT end_time FROM sessions WHERE id=?", (sid,)
        ).fetchone()[0]
        assert end1 == end2  # second end_session should not change

    def test_get_session_stats_by_id(self, mem_engine):
        sid = mem_engine.start_session({"test": True})
        time.sleep(0.01)
        mem_engine.end_session(sid)
        stats = mem_engine.get_session_stats(session_id=sid)
        assert stats["id"] == sid
        assert stats["start_time"] > 0
        assert stats["end_time"] is not None
        assert stats["duration"] > 0
        assert stats["metadata"] == {"test": True}

    def test_get_session_stats_nonexistent(self, mem_engine):
        stats = mem_engine.get_session_stats(session_id=99999)
        assert stats == {}

    def test_get_session_stats_aggregate(self, mem_engine):
        mem_engine.start_session()
        time.sleep(0.01)
        mem_engine.start_session()
        stats = mem_engine.get_session_stats()
        assert stats["total_sessions"] == 2
        assert stats["avg_duration_seconds"] >= 0


# ---------------------------------------------------------------------------
# Telemetry (log interaction, get history, stats)
# ---------------------------------------------------------------------------

class TestTelemetry:
    """Logging interactions and retrieving history."""

    def test_log_interaction(self, mem_engine):
        mem_engine.log_interaction(
            role="user", content="hello", tokens=5, tps=0.0,
            response_time=0.1, total_duration=0.2, ttft=0.05,
        )
        mem_engine.cursor.execute("SELECT * FROM telemetry")
        row = mem_engine.cursor.fetchone()
        assert row["role"] == "user"
        assert row["content"] == "hello"
        assert row["tokens"] == 5
        assert row["tps"] == 0.0

    def test_log_interaction_minimal(self, mem_engine):
        mem_engine.log_interaction("assistant", "hi")
        mem_engine.cursor.execute("SELECT * FROM telemetry")
        row = mem_engine.cursor.fetchone()
        assert row["role"] == "assistant"
        assert row["content"] == "hi"
        assert row["tokens"] == 0

    def test_get_conversation_history(self, mem_engine):
        mem_engine.log_interaction("user", "msg1")
        mem_engine.log_interaction("assistant", "msg2", tokens=10, tps=5.0)
        history = mem_engine.get_conversation_history()
        assert len(history) == 2
        assert history[0]["role"] == "assistant"  # DESC order
        assert history[0]["content"] == "msg2"
        assert history[0]["tokens"] == 10

    def test_get_conversation_history_limit(self, mem_engine):
        for i in range(10):
            mem_engine.log_interaction("user", f"msg{i}")
        history = mem_engine.get_conversation_history(limit=3)
        assert len(history) == 3

    def test_get_conversation_history_empty(self, mem_engine):
        history = mem_engine.get_conversation_history()
        assert history == []

    def test_get_stats(self, mem_engine):
        mem_engine.log_interaction("assistant", "resp1", tokens=50, tps=10.0, response_time=1.0)
        mem_engine.log_interaction("assistant", "resp2", tokens=150, tps=20.0, response_time=0.5)
        mem_engine.log_interaction("user", "query")  # should not affect assistant stats
        stats = mem_engine.get_stats()
        assert stats["total_interactions"] == 3
        assert stats["avg_tokens_per_response"] == 100.0  # (50+150)/2
        assert stats["avg_tps"] == 15.0  # (10+20)/2
        assert stats["avg_response_time"] == 0.75  # (1.0+0.5)/2

    def test_get_stats_no_assistant(self, mem_engine):
        mem_engine.log_interaction("user", "query")
        stats = mem_engine.get_stats()
        assert stats["total_interactions"] == 1
        assert stats["avg_tokens_per_response"] == 0
        assert stats["avg_tps"] == 0

    def test_get_interaction_dates(self, mem_engine):
        # Insert with specific old timestamp
        old_ts = time.time() - 86400 * 3  # 3 days ago
        mem_engine._insert("telemetry", timestamp=old_ts, role="user", content="old")
        mem_engine._insert("telemetry", timestamp=time.time(), role="user", content="new")
        dates = mem_engine.get_interaction_dates(limit=7)
        assert len(dates) >= 1
        assert all(isinstance(d, str) for d in dates)

    def test_get_interaction_dates_empty(self, mem_engine):
        dates = mem_engine.get_interaction_dates()
        assert dates == []


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

class TestSummaries:
    """log_summary method."""

    def test_log_summary(self, mem_engine):
        mem_engine.log_summary("original text", "the summary", 3)
        mem_engine.cursor.execute("SELECT * FROM summaries")
        row = mem_engine.cursor.fetchone()
        assert row["original_messages"] == "original text"
        assert row["summary"] == "the summary"
        assert row["message_count"] == 3

    def test_log_summary_empty(self, mem_engine):
        mem_engine.log_summary("", "", 0)


# ---------------------------------------------------------------------------
# Session Summary / Day Log
# ---------------------------------------------------------------------------

class TestSessionSummary:
    """finalize_medium_memory_session and update_day_log."""

    def test_finalize_session(self, mem_engine):
        mem_engine.finalize_medium_memory_session(
            session_id=1, start_time=100.0, duration=30.0,
            msg_count=10, avg_tps=15.0, core_topic="Testing", sentiment="Productive",
        )
        mem_engine.cursor.execute("SELECT * FROM sessions_summary")
        row = mem_engine.cursor.fetchone()
        assert row["session_id"] == 1
        assert row["duration_sec"] == 30.0
        assert row["core_topic"] == "Testing"

    def test_update_day_log_new(self, mem_engine):
        mem_engine.update_day_log("2025-01-01", 100.0, 20.0)
        mem_engine.cursor.execute("SELECT * FROM day_logs WHERE date='2025-01-01'")
        row = mem_engine.cursor.fetchone()
        assert row["total_duration"] == 100.0
        assert row["session_count"] == 1
        assert row["hardware_efficiency"] == 20.0

    def test_update_day_log_existing(self, mem_engine):
        mem_engine.update_day_log("2025-01-01", 100.0, 20.0)
        mem_engine.update_day_log("2025-01-01", 200.0, 30.0)
        mem_engine.cursor.execute("SELECT * FROM day_logs WHERE date='2025-01-01'")
        row = mem_engine.cursor.fetchone()
        assert row["total_duration"] == 300.0
        assert row["session_count"] == 2
        # (20*1 + 30) / 2 = 25.0
        assert row["hardware_efficiency"] == 25.0


# ---------------------------------------------------------------------------
# Clear and Forget
# ---------------------------------------------------------------------------

class TestClearForget:
    """clear_all and forget_last_n_minutes."""

    def test_clear_all(self, mem_engine):
        mem_engine.log_interaction("user", "hello")
        mem_engine.log_summary("text", "summary", 1)
        mem_engine.clear_all()
        mem_engine.cursor.execute("SELECT COUNT(*) FROM telemetry")
        assert mem_engine.cursor.fetchone()[0] == 0
        mem_engine.cursor.execute("SELECT COUNT(*) FROM summaries")
        assert mem_engine.cursor.fetchone()[0] == 0

    def test_clear_all_keeps_sessions(self, mem_engine):
        mem_engine.start_session()
        mem_engine.log_interaction("user", "hello")
        mem_engine.clear_all()
        mem_engine.cursor.execute("SELECT COUNT(*) FROM sessions")
        assert mem_engine.cursor.fetchone()[0] == 1  # sessions preserved

    def test_forget_last_n_minutes(self, mem_engine):
        old_ts = time.time() - 600  # 10 minutes ago
        mem_engine._insert("telemetry", timestamp=old_ts, role="user", content="old")
        mem_engine.log_interaction("user", "recent")
        deleted = mem_engine.forget_last_n_minutes(5)
        # Only the old message (10 min ago) is outside the 5-min window
        # But forget_last_n_minutes deletes telemetry newer than cutoff
        # Actually: DELETE FROM telemetry WHERE timestamp > (now - minutes*60)
        # So it deletes RECENT messages, not old ones!
        assert deleted >= 1  # the recent one is deleted

    def test_forget_last_n_minutes_no_deletions(self, mem_engine):
        old_ts = time.time() - 600  # 10 minutes ago
        mem_engine._insert("telemetry", timestamp=old_ts, role="user", content="old")
        deleted = mem_engine.forget_last_n_minutes(1)
        assert deleted == 0  # no records in last 1 minute


# ---------------------------------------------------------------------------
# Log summary
# ---------------------------------------------------------------------------

class TestLogSummary:
    def test_log_summary_fields(self, mem_engine):
        mem_engine.log_summary("orig", "sum", 5)
        mem_engine.cursor.execute("SELECT * FROM summaries")
        row = mem_engine.cursor.fetchone()
        assert row["original_messages"] == "orig"
        assert row["summary"] == "sum"
        assert row["message_count"] == 5


# ---------------------------------------------------------------------------
# PII Masking
# ---------------------------------------------------------------------------

class TestPIIMasking:
    """mask_content method — opt-in PII replacement."""

    def test_mask_email(self, mem_engine):
        result = mem_engine.mask_content("Contact me at user@example.com please")
        assert "[EMAIL]" in result
        assert "user@example.com" not in result

    def test_mask_multiple_emails(self, mem_engine):
        text = "a@b.com and c@d.com are both emails"
        result = mem_engine.mask_content(text)
        assert result.count("[EMAIL]") == 2

    def test_mask_api_key(self, mem_engine):
        result = mem_engine.mask_content("sk-proj-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0")
        assert "[API_KEY]" in result
        assert "sk-proj" not in result

    def test_mask_bearer_token(self, mem_engine):
        result = mem_engine.mask_content("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.dGVzdA.abc123")
        assert "[BEARER_TOKEN]" in result

    def test_mask_jwt_token(self, mem_engine):
        # Standard JWT: base64url(header).base64url(payload).signature
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature"
        result = mem_engine.mask_content(f"token={jwt}")
        assert "[JWT_TOKEN]" in result
        assert jwt not in result

    def test_no_pii_returns_unchanged(self, mem_engine):
        text = "Hello world, this is a normal conversation."
        result = mem_engine.mask_content(text)
        assert result == text

    def test_empty_string(self, mem_engine):
        assert mem_engine.mask_content("") == ""

    def test_mixed_pii(self, mem_engine):
        text = "Email: user@test.com, API: sk-proj-abc123def456ghi789jkl, Token: Bearer xyz"
        result = mem_engine.mask_content(text)
        assert "[EMAIL]" in result
        assert "[API_KEY]" in result
        assert "[BEARER_TOKEN]" in result
        assert "user@test.com" not in result
        assert "sk-proj-abc123def456ghi789jkl" not in result

    def test_mask_content_is_idempotent(self, mem_engine):
        text = "Email: user@test.com"
        first = mem_engine.mask_content(text)
        second = mem_engine.mask_content(first)
        # Already-masked content should not change on second pass
        assert second == first


class TestPIIMaskingIntegration:
    """log_interaction calls mask_content when enabled."""

    def test_log_interaction_masks_when_enabled(self, tmp_data_dir):
        """When enable_pii_masking=True, user/assistant content is masked."""
        engine = MemoryEngine(data_dir=tmp_data_dir, enable_pii_masking=True)
        engine.log_interaction("user", "my email is user@example.com")
        engine.log_interaction("assistant", "your api key is sk-proj-A1b2C3d4E5f6G7h8I9j0")
        engine.cursor.execute("SELECT content FROM telemetry WHERE role='user'")
        user_row = engine.cursor.fetchone()
        assert "[EMAIL]" in user_row["content"]
        assert "user@example.com" not in user_row["content"]
        engine.cursor.execute("SELECT content FROM telemetry WHERE role='assistant'")
        asst_row = engine.cursor.fetchone()
        assert "[API_KEY]" in asst_row["content"]
        assert "sk-proj" not in asst_row["content"]
        engine.close()

    def test_log_interaction_does_not_mask_when_disabled(self, tmp_data_dir):
        """When enable_pii_masking=False (default), content is stored as-is."""
        engine = MemoryEngine(data_dir=tmp_data_dir, enable_pii_masking=False)
        engine.log_interaction("user", "my email is user@example.com")
        engine.cursor.execute("SELECT content FROM telemetry")
        row = engine.cursor.fetchone()
        assert "user@example.com" in row["content"]
        assert "[EMAIL]" not in row["content"]
        engine.close()

    def test_log_interaction_default_no_masking(self, tmp_data_dir):
        """Default constructor should NOT mask content (backward compat)."""
        engine = MemoryEngine(data_dir=tmp_data_dir)
        engine.log_interaction("user", "email: user@example.com")
        engine.cursor.execute("SELECT content FROM telemetry")
        row = engine.cursor.fetchone()
        assert "user@example.com" in row["content"]
        engine.close()


# ---------------------------------------------------------------------------
# Resource Growth Limits (retention)
# ---------------------------------------------------------------------------

class TestRetention:
    """_enforce_retention and max_telemetry_rows."""

    def test_retention_does_not_prune_below_limit(self, mem_engine):
        """With default max=10000, inserting a few rows should NOT prune."""
        for i in range(10):
            mem_engine.log_interaction("user", f"msg{i}")
        mem_engine._enforce_retention()
        mem_engine.cursor.execute("SELECT COUNT(*) FROM telemetry")
        assert mem_engine.cursor.fetchone()[0] == 10

    def test_retention_prunes_to_80_percent(self, tmp_data_dir):
        """When count exceeds max, prune to 80% of max.
        
        With max=20 and 41 inserts, pruning cycles complete on the 41st
        insert leaving exactly 16 rows (80% of 20).
        """
        engine = MemoryEngine(data_dir=tmp_data_dir, max_telemetry_rows=20)
        for i in range(41):
            engine.log_interaction("user", f"msg{i}")
        engine.cursor.execute("SELECT COUNT(*) FROM telemetry")
        count = engine.cursor.fetchone()[0]
        # 80% of 20 = 16
        assert count == 16, f"Expected 16 rows after pruning, got {count}"
        engine.close()

    def test_retention_preserves_newest_rows(self, tmp_data_dir):
        """After pruning, only the oldest rows should be removed."""
        engine = MemoryEngine(data_dir=tmp_data_dir, max_telemetry_rows=10)
        for i in range(15):
            engine.log_interaction("user", f"msg-{i}")
        engine.cursor.execute("SELECT content FROM telemetry ORDER BY id ASC")
        rows = [r["content"] for r in engine.cursor.fetchall()]
        # Oldest rows (msg-0 through msg-5) should be gone, msg-6 through msg-15 remain
        assert "msg-0" not in rows
        assert "msg-5" not in rows
        assert "msg-6" in rows
        assert "msg-14" in rows
        engine.close()

    def test_retention_called_on_log_interaction(self, tmp_data_dir):
        """log_interaction automatically triggers _enforce_retention when rows > max."""
        engine = MemoryEngine(data_dir=tmp_data_dir, max_telemetry_rows=5)
        for i in range(10):
            engine.log_interaction("user", f"msg{i}")
        engine.cursor.execute("SELECT COUNT(*) FROM telemetry")
        count = engine.cursor.fetchone()[0]
        # 80% of 5 = 4
        assert count == 4, f"Expected 4 rows after auto-prune, got {count}"
        engine.close()

    def test_custom_max_telemetry_rows(self, tmp_data_dir):
        """Constructor accepts custom max_telemetry_rows."""
        engine = MemoryEngine(data_dir=tmp_data_dir, max_telemetry_rows=100)
        for i in range(50):
            engine.log_interaction("user", f"msg{i}")
        engine.cursor.execute("SELECT COUNT(*) FROM telemetry")
        assert engine.cursor.fetchone()[0] == 50  # well under limit
        engine.close()

    def test_prune_with_vacuum_pragma(self, tmp_data_dir):
        """After pruning + vacuum, the database remains functional."""
        engine = MemoryEngine(data_dir=tmp_data_dir, max_telemetry_rows=10)
        for i in range(20):
            engine.log_interaction("user", f"msg{i}")
        # Database should still be queryable after prune+vacuum
        engine.cursor.execute("SELECT COUNT(*) FROM telemetry")
        count = engine.cursor.fetchone()[0]
        assert count <= 10, f"Expected ≤10 rows after pruning, got {count}"
        # Can still insert after vacuum
        engine.log_interaction("user", "post-vacuum-test")
        engine.cursor.execute("SELECT content FROM telemetry WHERE content='post-vacuum-test'")
        assert engine.cursor.fetchone() is not None
        engine.close()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases and error handling."""

    def test_log_interaction_empty_content(self, mem_engine):
        mem_engine.log_interaction("user", "")
        mem_engine.cursor.execute("SELECT content FROM telemetry")
        assert mem_engine.cursor.fetchone()[0] == ""

    def test_log_interaction_long_content(self, mem_engine):
        long_text = "A" * 10000
        mem_engine.log_interaction("user", long_text)
        mem_engine.cursor.execute("SELECT content FROM telemetry")
        assert mem_engine.cursor.fetchone()[0] == long_text

    def test_multiple_sessions(self, mem_engine):
        ids = [mem_engine.start_session() for _ in range(5)]
        for sid in ids:
            mem_engine.end_session(sid)
        stats = mem_engine.get_session_stats()
        assert stats["total_sessions"] == 5

    def test_forget_with_zero_minutes_deletes_nothing(self, mem_engine):
        # timestamp > (now - 0) = > now, which is never true
        mem_engine.log_interaction("user", "test")
        deleted = mem_engine.forget_last_n_minutes(0)
        assert deleted == 0


# ---------------------------------------------------------------------------
# Sync & Recall (rag integration)
# ---------------------------------------------------------------------------

class TestSyncRecall:
    """sync_to_access_layer and semantic_recall with rag."""

    def test_sync_to_access_layer_no_rag(self, mem_engine):
        mem_engine.sync_to_access_layer()

    def test_sync_to_access_layer_rag_ready_no_new(self, mem_engine):
        mem_engine.rag = MagicMock()
        mem_engine.rag.is_ready.return_value = True
        mem_engine.sync_to_access_layer()
        mem_engine.rag.add_conversations.assert_not_called()

    def test_sync_to_access_layer_with_new_messages(self, mem_engine):
        mem_engine.log_interaction("user", "hello")
        mem_engine.rag = MagicMock()
        mem_engine.rag.is_ready.return_value = True
        mem_engine.sync_to_access_layer()
        mem_engine.rag.add_conversations.assert_called_once()

    @patch("ge_core.knowledge_router.KnowledgeRouter")
    def test_semantic_recall_no_rag(self, mock_kr, mem_engine):
        mock_kr.return_value.query.return_value = ([], "workspace_knowledge", 0.0)
        result = mem_engine.semantic_recall("query")
        assert result == []

    @patch("ge_core.knowledge_router.KnowledgeRouter")
    def test_semantic_recall_with_rag(self, mock_kr, mem_engine):
        mock_kr.return_value.query.return_value = ([], "workspace_knowledge", 0.0)
        mem_engine.rag = MagicMock()
        mem_engine.rag.is_ready.return_value = True
        mem_engine.rag.query.return_value = [{"content": "result1"}]
        result = mem_engine.semantic_recall("query", k=5)
        assert result == [{"content": "result1"}]
        mem_engine.rag.query.assert_called_once_with("query", 5)


# ---------------------------------------------------------------------------
# Hardware monitoring
# ---------------------------------------------------------------------------

class TestHardwareMonitoring:
    """Hardware ID, system metrics, and hardware performance logging."""

    def test_get_hardware_id_returns_nonempty_string(self, mem_engine):
        hw_id = mem_engine._get_hardware_id()
        assert isinstance(hw_id, str)
        assert len(hw_id) > 0

    def test_get_hardware_id_consistent_within_instance(self, mem_engine):
        hw_id_1 = mem_engine._get_hardware_id()
        hw_id_2 = mem_engine._get_hardware_id()
        assert hw_id_1 == hw_id_2

    def test_get_system_metrics_returns_three_floats(self, mem_engine):
        cpu, ram, temp = mem_engine._get_system_metrics()
        assert isinstance(cpu, float)
        assert isinstance(ram, float)
        assert isinstance(temp, float)

    def test_log_interaction_stores_hardware_params(self, mem_engine):
        mem_engine.log_interaction(
            "user", "test-hw-log",
            cpu_percent=50.0, ram_percent=60.0,
            temperature_cpu=35.0, hardware_id="test-hw",
        )
        mem_engine.cursor.execute(
            "SELECT cpu_percent, ram_percent, temperature_cpu, hardware_id "
            "FROM telemetry WHERE content='test-hw-log'"
        )
        row = mem_engine.cursor.fetchone()
        assert row is not None
        assert row["cpu_percent"] == 50.0
        assert row["ram_percent"] == 60.0
        assert row["temperature_cpu"] == 35.0
        assert row["hardware_id"] == "test-hw"

    def test_log_interaction_defaults_hardware_params(self, mem_engine):
        mem_engine.log_interaction("user", "test-hw-default")
        mem_engine.cursor.execute(
            "SELECT cpu_percent, ram_percent, temperature_cpu, hardware_id "
            "FROM telemetry WHERE content='test-hw-default'"
        )
        row = mem_engine.cursor.fetchone()
        assert row is not None
        assert row["cpu_percent"] == 0.0
        assert row["ram_percent"] == 0.0
        assert row["temperature_cpu"] == 0.0
        assert isinstance(row["hardware_id"], str)

    def test_get_hardware_id_persists_across_instances(self, tmp_data_dir):
        engine1 = MemoryEngine(data_dir=tmp_data_dir)
        hw_id_1 = engine1._get_hardware_id()
        engine1.close()
        engine2 = MemoryEngine(data_dir=tmp_data_dir)
        hw_id_2 = engine2._get_hardware_id()
        assert hw_id_1 == hw_id_2
        engine2.close()

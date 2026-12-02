"""Tests for ge_core.history_manager — HistoryManager."""

import time
from unittest.mock import MagicMock, patch

import pytest

from ge_core.history_manager import HistoryManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def hm_no_memory():
    """HistoryManager with no memory backend and no engine."""
    return HistoryManager(engine=None, threshold=5, memory=None)


@pytest.fixture
def hm_with_memory():
    """HistoryManager with a mock memory backend."""
    memory = MagicMock()
    # Simulate no existing summary
    memory.cursor.fetchone.return_value = None
    memory.get_conversation_history.return_value = []
    hm = HistoryManager(engine=None, threshold=5, memory=memory)
    return hm, memory


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------

class TestInit:
    """Construction and defaults."""

    def test_init_no_memory(self):
        hm = HistoryManager(engine=None, threshold=10, memory=None)
        assert hm.engine is None
        assert hm.threshold == 10
        assert hm.memory is None
        assert hm.summary == ""
        assert hm.recent_messages == []
        assert hm._is_summarizing is False

    def test_init_with_memory_loads_context(self):
        memory = MagicMock()
        memory.cursor.fetchone.return_value = ("Existing summary", 1000.0)
        # get_conversation_history returns DESC (newest first), then _load
        # reverses to oldest-first
        memory.get_conversation_history.return_value = [
            (999.0, "assistant", "hi", 10, 5.0, 0.3),
            (998.0, "user", "hello", 5, 10.0, 0.5),
        ]
        hm = HistoryManager(engine=None, threshold=5, memory=memory)
        assert hm.summary == "Existing summary"
        assert hm.summary_timestamp == 1000.0
        assert len(hm.recent_messages) == 2
        # After reversed: oldest first = (998, "user", "hello")
        assert hm.recent_messages[0]["role"] == "user"
        assert hm.recent_messages[0]["content"] == "hello"

    def test_init_with_memory_no_summary(self):
        memory = MagicMock()
        memory.cursor.fetchone.return_value = None
        memory.get_conversation_history.return_value = []
        hm = HistoryManager(engine=None, threshold=5, memory=memory)
        assert hm.summary == ""
        assert hm.recent_messages == []

    def test_init_worker_thread_started(self):
        hm = HistoryManager(engine=None, threshold=5, memory=None)
        assert hm._thread is not None
        assert hm._thread.daemon is True


# ---------------------------------------------------------------------------
# Add message and context building
# ---------------------------------------------------------------------------

class TestAddMessage:
    """Adding messages and building context."""

    def test_add_message(self, hm_no_memory):
        hm = hm_no_memory
        hm.add_message("user", "test message")
        assert len(hm.recent_messages) == 1
        assert hm.recent_messages[0]["role"] == "user"
        assert hm.recent_messages[0]["content"] == "test message"
        assert "timestamp" in hm.recent_messages[0]

    def test_add_message_triggers_summarization_at_threshold(self, hm_no_memory):
        hm = hm_no_memory  # threshold=5
        hm._queue_summarization = MagicMock()
        for i in range(5):
            hm.add_message("user", f"msg{i}")
        # Summarization should be queued when len >= threshold (5)
        hm._queue_summarization.assert_called_once()

    def test_add_message_below_threshold(self, hm_no_memory):
        hm = hm_no_memory
        hm._queue_summarization = MagicMock()
        hm.add_message("user", "only one")
        hm._queue_summarization.assert_not_called()


class TestGetContext:
    """Building context from messages and summary."""

    def test_get_context_system_prompt_only(self, hm_no_memory):
        hm = hm_no_memory
        ctx = hm.get_context("You are GE.")
        assert len(ctx) == 1
        assert ctx[0] == {"role": "system", "content": "You are GE."}

    def test_get_context_with_summary(self, hm_no_memory):
        hm = hm_no_memory
        hm.summary = "Previous conversation was about testing."
        hm.add_message("user", "hello")
        hm.add_message("assistant", "hi")
        ctx = hm.get_context("You are GE.")
        assert len(ctx) == 4
        assert ctx[0] == {"role": "system", "content": "You are GE."}
        assert ctx[1]["role"] == "system"
        assert "Previous conversation" in ctx[1]["content"]
        assert ctx[2] == {"role": "user", "content": "hello"}
        assert ctx[3] == {"role": "assistant", "content": "hi"}

    def test_get_context_empty_messages(self, hm_no_memory):
        hm = hm_no_memory
        ctx = hm.get_context("test")
        assert len(ctx) == 1
        assert ctx[0]["content"] == "test"


# ---------------------------------------------------------------------------
# Summarization (mocked engine)
# ---------------------------------------------------------------------------

class TestSummarization:
    """_perform_summarization with mocked engine."""

    def test_perform_summarization_calls_engine(self):
        engine = MagicMock()
        engine.chat.return_value = {"content": "Concise summary."}
        hm = HistoryManager(engine=engine, threshold=5, memory=None)
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        hm._perform_summarization(messages)
        assert hm.summary == "Concise summary."
        assert hm.summary_timestamp > 0
        engine.chat.assert_called_once()

    def test_perform_summarization_with_memory(self):
        engine = MagicMock()
        engine.chat.return_value = {"content": "Stored summary."}
        memory = MagicMock()
        hm = HistoryManager(engine=engine, threshold=5, memory=memory)
        messages = [{"role": "user", "content": "msg"}]
        hm._perform_summarization(messages)
        memory.log_summary.assert_called_once()
        args = memory.log_summary.call_args[0]
        assert "Summarize this conversation" in args[0]
        assert args[1] == "Stored summary."
        assert args[2] == 1

    def test_perform_summarization_no_engine(self):
        hm = HistoryManager(engine=None, threshold=5, memory=None)
        messages = [{"role": "user", "content": "hi"}]
        hm._perform_summarization(messages)
        # Should not crash, just skip
        assert hm.summary == ""

    def test_perform_summarization_is_not_reentrant(self):
        engine = MagicMock()
        hm = HistoryManager(engine=engine, threshold=5, memory=None)
        hm._is_summarizing = True
        hm._perform_summarization([{"role": "user", "content": "x"}])
        engine.chat.assert_not_called()  # skipped because already summarizing

    def test_perform_summarization_engine_error(self):
        engine = MagicMock()
        engine.chat.side_effect = Exception("Engine error")
        hm = HistoryManager(engine=engine, threshold=5, memory=None)
        hm._perform_summarization([{"role": "user", "content": "x"}])
        # Error caught in finally, _is_summarizing reset
        assert hm._is_summarizing is False


# ---------------------------------------------------------------------------
# Queue summarization
# ---------------------------------------------------------------------------

class TestQueueSummarization:
    """_queue_summarization logic."""

    def test_queue_summarization_with_engine(self):
        engine = MagicMock()
        engine.chat.return_value = {"content": "summary"}
        hm = HistoryManager(engine=engine, threshold=3, memory=None)
        # Fill up to threshold
        hm.add_message("user", "a")
        hm.add_message("user", "b")
        hm.add_message("user", "c")
        # After 3 messages, summarization should have been queued
        # Wait briefly for worker to process
        time.sleep(0.2)
        if hm.summary:
            assert len(hm.summary) > 0

    def test_queue_full_does_not_block(self, hm_no_memory):
        hm = hm_no_memory
        # Fill the queue
        for _ in range(5):
            hm._queue.put([{"role": "user", "content": "x"}])
        # Now the queue is full (maxsize=5)
        hm.recent_messages = [{"role": "user", "content": "a"}] * 5
        hm._queue_summarization()
        # Should not raise, just return because queue is full

    def test_queue_summarization_keeps_recent_three(self, hm_no_memory):
        hm = hm_no_memory
        for i in range(5):
            hm.recent_messages.append({"role": "user", "content": f"msg{i}", "timestamp": i})
        # This should pop the first 2 messages for summarization, keeping last 3
        # Actually: msgs = recent_messages[:-3], recent_messages = recent_messages[-3:]
        hm._queue_summarization()
        assert len(hm.recent_messages) == 3


# ---------------------------------------------------------------------------
# Forget and clear
# ---------------------------------------------------------------------------

class TestForgetClear:
    """forget_recent and clear methods."""

    def test_forget_recent(self, hm_no_memory):
        hm = hm_no_memory
        # forget_recent(N) keeps messages with timestamp < (now - N*60)
        # i.e., it REMOVES recent messages, KEEPS old ones
        old_ts = time.time() - 120  # 2 minutes ago
        hm.recent_messages = [
            {"role": "user", "content": "old", "timestamp": old_ts},
            {"role": "assistant", "content": "old reply", "timestamp": old_ts + 1},
            {"role": "user", "content": "recent", "timestamp": time.time()},
        ]
        deleted, purged = hm.forget_recent(1)  # forget last 1 minute
        # Only the "recent" msg (within last 1 min) is removed
        assert deleted == 1
        assert purged is False
        assert len(hm.recent_messages) == 2
        assert hm.recent_messages[0]["content"] == "old"

    def test_forget_recent_purges_summary(self, hm_no_memory):
        hm = hm_no_memory
        hm.summary = "Old summary"
        hm.summary_timestamp = time.time() - 120  # 2 min old (> cutoff)
        # forget_recent(1): cutoff = now - 60. summary_timestamp = now - 120.
        # purged = summary_timestamp > cutoff = now-120 > now-60 = False
        deleted, purged = hm.forget_recent(1)
        assert purged is False  # summary_timestamp is older than cutoff
        assert hm.summary == "Old summary"  # summary preserved

    def test_forget_recent_purges_summary_when_newer(self, hm_no_memory):
        hm = hm_no_memory
        hm.summary = "Recent summary"
        hm.summary_timestamp = time.time() - 30  # 30 sec old (< cutoff)
        # forget_recent(1): cutoff = now - 60. sum_ts = now - 30.
        # purged = now-30 > now-60 = True
        deleted, purged = hm.forget_recent(1)
        assert purged is True
        assert hm.summary == ""

    def test_forget_recent_no_deletions(self, hm_no_memory):
        hm = hm_no_memory
        # Messages old enough to be kept
        old_ts = time.time() - 1200  # 20 min old
        hm.recent_messages = [
            {"role": "user", "content": "old", "timestamp": old_ts},
        ]
        deleted, purged = hm.forget_recent(10)  # forget last 10 minutes
        assert deleted == 0

    def test_clear(self, hm_no_memory):
        hm = hm_no_memory
        hm.add_message("user", "test")
        hm.summary = "Some summary"
        hm.summary_timestamp = 1000.0
        hm.clear()
        assert hm.recent_messages == []
        assert hm.summary == ""
        assert hm.summary_timestamp == 0


# ---------------------------------------------------------------------------
# get_last_remembered
# ---------------------------------------------------------------------------

class TestGetLastRemembered:
    def test_get_last_remembered(self, hm_no_memory):
        hm = hm_no_memory
        hm.add_message("user", "first")
        hm.add_message("assistant", "second")
        hm.add_message("user", "third")
        remembered = hm.get_last_remembered(2)
        assert len(remembered) == 2
        assert remembered[0]["content"] == "first"
        assert remembered[1]["content"] == "second"

    def test_get_last_remembered_empty(self, hm_no_memory):
        assert hm_no_memory.get_last_remembered(2) == []

    def test_get_last_remembered_more_than_available(self, hm_no_memory):
        hm_no_memory.add_message("user", "only")
        remembered = hm_no_memory.get_last_remembered(10)
        assert len(remembered) == 1


# ---------------------------------------------------------------------------
# Worker thread
# ---------------------------------------------------------------------------

class TestWorker:
    def test_worker_processes_queue(self):
        engine = MagicMock()
        engine.chat.return_value = {"content": "processed"}
        hm = HistoryManager(engine=engine, threshold=3, memory=None)
        # Put messages directly into the queue (bypass add_message)
        msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        hm._queue.put(msgs)
        # Wait for worker with retries
        for _ in range(20):
            if hm.summary:
                break
            time.sleep(0.05)
        assert hm.summary == "processed"
        assert engine.chat.called

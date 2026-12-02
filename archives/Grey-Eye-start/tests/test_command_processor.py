"""Tests for ge_core.command_processor — CommandProcessor."""

from unittest.mock import MagicMock, patch

import pytest

from ge_core.command_processor import CommandProcessor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cmd_proc():
    """CommandProcessor with mocked history and memory."""
    history = MagicMock()
    memory = MagicMock()
    # Default: rag mock with is_ready()=False
    memory.rag = MagicMock()
    memory.rag.is_ready.return_value = False
    return CommandProcessor(history, memory)


# ---------------------------------------------------------------------------
# Exit / Shutdown
# ---------------------------------------------------------------------------

class TestExit:
    @pytest.mark.parametrize("inp", ["exit", "quit", "goodbye", "bye", "ge go to sleep"])
    def test_exit_commands(self, cmd_proc, inp):
        h, e, w = cmd_proc.process(inp, 5)
        assert e is True   # should_exit = True
        assert h == 5       # humor unchanged

    def test_exit_preserves_humor(self, cmd_proc):
        h, e, w = cmd_proc.process("exit", 3)
        assert h == 3


# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------

class TestHelp:
    @pytest.mark.parametrize("inp", ["/help", "help", "?", "commands"])
    def test_help_commands(self, cmd_proc, inp):
        h, e, w = cmd_proc.process(inp, 5)
        assert e is False
        assert w is True   # was_cmd = True
        assert h == 5


# ---------------------------------------------------------------------------
# Stats / Status
# ---------------------------------------------------------------------------

class TestStats:
    @pytest.mark.parametrize("inp", ["/stats", "/status", "stats", "status"])
    def test_stats_commands(self, cmd_proc, inp):
        cmd_proc.memory.get_stats.return_value = {
            "total_interactions": 42,
            "avg_tokens_per_response": 100,
            "avg_tps": 15.5,
            "avg_response_time": 1.2,
        }
        h, e, w = cmd_proc.process(inp, 5)
        assert e is False
        assert w is True
        cmd_proc.memory.get_stats.assert_called_once()

    def test_stats_calls_memory(self, cmd_proc):
        cmd_proc.memory.get_stats.return_value = {
            "total_interactions": 42,
            "avg_tokens_per_response": 100.0,
            "avg_tps": 15.5,
            "avg_response_time": 1.2,
        }
        cmd_proc.process("/stats", 5)
        cmd_proc.memory.get_stats.assert_called_once()


# ---------------------------------------------------------------------------
# Humor
# ---------------------------------------------------------------------------

class TestHumor:
    def test_humor_adjust(self, cmd_proc):
        h, e, w = cmd_proc.process("/humor 7", 5)
        assert h == 7
        assert w is True

    def test_humor_clamp_upper(self, cmd_proc):
        h, e, w = cmd_proc.process("/humor 99", 5)
        assert h == 10   # clamped to max 10

    def test_humor_clamp_lower(self, cmd_proc):
        h, e, w = cmd_proc.process("/humor -5", 5)
        assert h == 0    # clamped to min 0

    def test_humor_no_number_keeps_default(self, cmd_proc):
        # Pattern /humor without number — no match
        h, e, w = cmd_proc.process("/humor", 5)
        assert h == 5
        assert w is False  # not matched as humor command

    def test_humor_via_plain_text(self, cmd_proc):
        h, e, w = cmd_proc.process("humor 3", 5)
        assert h == 3
        assert w is True


# ---------------------------------------------------------------------------
# Clear / Reset
# ---------------------------------------------------------------------------

class TestClear:
    def test_clear(self, cmd_proc):
        with patch("builtins.input", return_value="CONFIRM"):
            h, e, w = cmd_proc.process("/clear", 5)
        assert e is False
        assert w is True
        cmd_proc.memory.clear_all.assert_called_once()
        cmd_proc.history.clear.assert_called_once()

    def test_clear_cancelled(self, cmd_proc):
        with patch("builtins.input", return_value="nope"):
            h, e, w = cmd_proc.process("/clear", 5)
        assert e is False
        assert w is True
        cmd_proc.memory.clear_all.assert_not_called()

    def test_reset_alias(self, cmd_proc):
        with patch("builtins.input", return_value="CONFIRM"):
            h, e, w = cmd_proc.process("reset", 5)
        assert w is True


# ---------------------------------------------------------------------------
# Forget
# ---------------------------------------------------------------------------

class TestForget:
    def test_forget_valid(self, cmd_proc):
        cmd_proc.memory.forget_last_n_minutes.return_value = 5
        cmd_proc.history.forget_recent.return_value = (3, False)
        h, e, w = cmd_proc.process("forget 10", 5)
        assert e is False
        assert w is True
        cmd_proc.memory.forget_last_n_minutes.assert_called_with(10)
        cmd_proc.history.forget_recent.assert_called_with(10)

    def test_forget_invalid_no_number(self, cmd_proc):
        h, e, w = cmd_proc.process("forget", 5)
        assert w is True
        cmd_proc.memory.forget_last_n_minutes.assert_not_called()

    def test_forget_zero(self, cmd_proc):
        h, e, w = cmd_proc.process("forget 0", 5)
        assert w is True
        cmd_proc.memory.forget_last_n_minutes.assert_not_called()


# ---------------------------------------------------------------------------
# Thinking
# ---------------------------------------------------------------------------

class TestThinking:
    def test_thinking_status(self, cmd_proc):
        h, e, w = cmd_proc.process("/thinking", 5)
        assert w is True

    def test_thinking_on(self, cmd_proc):
        cmd_proc.show_thinking = False
        h, e, w = cmd_proc.process("/thinking on", 5)
        assert cmd_proc.show_thinking is True
        assert w is True

    def test_thinking_off(self, cmd_proc):
        cmd_proc.show_thinking = True
        h, e, w = cmd_proc.process("/thinking off", 5)
        assert cmd_proc.show_thinking is False
        assert w is True

    @pytest.mark.parametrize("arg", ["1", "true", "yes"])
    def test_thinking_on_variants(self, cmd_proc, arg):
        cmd_proc.show_thinking = False
        cmd_proc.process(f"/thinking {arg}", 5)
        assert cmd_proc.show_thinking is True

    @pytest.mark.parametrize("arg", ["0", "false", "no"])
    def test_thinking_off_variants(self, cmd_proc, arg):
        cmd_proc.show_thinking = True
        cmd_proc.process(f"/thinking {arg}", 5)
        assert cmd_proc.show_thinking is False

    def test_thinking_toggle(self, cmd_proc):
        cmd_proc.show_thinking = True
        cmd_proc.process("/thinking toggle", 5)
        assert cmd_proc.show_thinking is False
        cmd_proc.process("/thinking toggle", 5)
        assert cmd_proc.show_thinking is True


# ---------------------------------------------------------------------------
# Session commands
# ---------------------------------------------------------------------------

class TestSession:
    def test_session_stats(self, cmd_proc):
        cmd_proc.memory.get_session_stats.return_value = {
            "total_sessions": 5,
            "avg_duration_seconds": 120,
        }
        h, e, w = cmd_proc.process("/session", 5)
        assert w is True

    def test_session_start(self, cmd_proc):
        cmd_proc.memory.start_session.return_value = 99
        h, e, w = cmd_proc.process("/session start my_test", 5)
        assert w is True
        cmd_proc.memory.start_session.assert_called_once()

    def test_session_sessions_list(self, cmd_proc):
        cmd_proc.memory.get_session_stats.return_value = {
            "total_sessions": 5,
            "avg_duration_seconds": 120.0,
        }
        h, e, w = cmd_proc.process("/sessions", 5)
        assert w is True
        cmd_proc.memory.get_session_stats.assert_called_once()


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------

class TestRecall:
    def test_recall_with_query(self, cmd_proc):
        cmd_proc.memory.semantic_recall.return_value = [
            {"role": "user", "content": "memory1", "timestamp": 1000000},
        ]
        h, e, w = cmd_proc.process("/recall something", 5)
        assert w is True
        cmd_proc.memory.semantic_recall.assert_called_with("something", k=3)
        cmd_proc.history.add_message.assert_called()

    def test_recall_empty(self, cmd_proc):
        cmd_proc.memory.semantic_recall.return_value = [
            {"role": "user", "content": "found", "timestamp": 1000000},
        ]
        h, e, w = cmd_proc.process("/recall something", 5)
        assert w is True

    def test_recall_no_results(self, cmd_proc):
        cmd_proc.memory.semantic_recall.return_value = []
        h, e, w = cmd_proc.process("/recall nothing", 5)
        assert w is True
        cmd_proc.history.add_message.assert_not_called()

    def test_recall_no_query(self, cmd_proc):
        h, e, w = cmd_proc.process("/recall", 5)
        assert w is True
        cmd_proc.memory.semantic_recall.assert_not_called()


# ---------------------------------------------------------------------------
# RAG commands
# ---------------------------------------------------------------------------

class TestRag:
    def test_rag_no_subcommand(self, cmd_proc):
        h, e, w = cmd_proc.process("/rag", 5)
        assert w is True

    def test_rag_add_no_path(self, cmd_proc):
        h, e, w = cmd_proc.process("/rag add", 5)
        assert w is True

    def test_rag_add_path(self, cmd_proc):
        h, e, w = cmd_proc.process('/rag add /some/path', 5)
        assert w is True
        cmd_proc.memory.rag.ingest_path.assert_called_with("/some/path")

    def test_rag_status(self, cmd_proc):
        h, e, w = cmd_proc.process("/rag status", 5)
        assert w is True

    def test_rag_search(self, cmd_proc):
        cmd_proc.memory.semantic_recall.return_value = [
            {"metadata": {"source_type": "document"}, "content": "doc result"},
        ]
        h, e, w = cmd_proc.process("/rag search test query", 5)
        assert w is True

    def test_rag_search_no_results(self, cmd_proc):
        cmd_proc.memory.semantic_recall.return_value = []
        h, e, w = cmd_proc.process("/rag search missing", 5)
        assert w is True

    def test_rag_search_no_query(self, cmd_proc):
        h, e, w = cmd_proc.process("/rag search", 5)
        assert w is True

    def test_sync(self, cmd_proc):
        h, e, w = cmd_proc.process("/sync", 5)
        assert w is True
        cmd_proc.memory.sync_to_access_layer.assert_called_once()

    def test_index(self, cmd_proc):
        h, e, w = cmd_proc.process("/index", 5)
        assert w is True
        cmd_proc.memory.sync_to_access_layer.assert_called_once()

    def test_search_alias(self, cmd_proc):
        cmd_proc.memory.semantic_recall.return_value = [
            {"metadata": {"source_type": "document"}, "content": "doc"},
        ]
        h, e, w = cmd_proc.process("/search test", 5)
        assert w is True
        # _rag should have been called with "/rag search test"


# ---------------------------------------------------------------------------
# Unknown / regular messages
# ---------------------------------------------------------------------------

class TestUnknown:
    def test_regular_message(self, cmd_proc):
        h, e, w = cmd_proc.process("hello there", 5)
        assert e is False
        assert w is False  # not a command

    def test_empty_input(self, cmd_proc):
        h, e, w = cmd_proc.process("", 5)
        assert e is False
        assert w is False

    def test_whitespace_input(self, cmd_proc):
        h, e, w = cmd_proc.process("   ", 5)
        assert e is False
        assert w is False

    def test_unknown_command(self, cmd_proc):
        h, e, w = cmd_proc.process("/unknown", 5)
        assert e is False
        assert w is False


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------

class TestHardware:
    def test_cmd_hardware_returns_cpu_and_ram(self, cmd_proc):
        result = cmd_proc.cmd_hardware()
        assert "CPU:" in result
        assert "RAM:" in result

    def test_hardware_command_dispatches(self, cmd_proc):
        h, e, w = cmd_proc.process("/hardware", 5)
        assert e is False
        assert w is True

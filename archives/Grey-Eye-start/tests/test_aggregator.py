"""Tests for ge_utils.aggregator — summarize_session."""

from unittest.mock import MagicMock
import pytest

from ge_utils.aggregator import summarize_session


_UNSET = object()  # sentinel to allow distinguishing None from "not provided"


class TestSummarizeSession:
    """summarize_session with mocked memory and llm.

    Critical mocking pattern: cursor.execute() must return self so that
    chained .fetchone() / .fetchall() calls resolve on the same mock.
    """

    def _make_cursor(self, fetchone_val=_UNSET, fetchall_val=_UNSET):
        """Build a cursor stub where execute() returns self."""
        cur = MagicMock()
        cur.execute.return_value = cur
        if fetchone_val is not _UNSET:
            cur.fetchone.return_value = fetchone_val
        if fetchall_val is not _UNSET:
            cur.fetchall.return_value = fetchall_val
        return cur

    def test_happy_path(self):
        cur = self._make_cursor(
            fetchone_val=(100.0,),  # session start_time
            fetchall_val=[
                ("user", "hi", 10.0),
                ("assistant", "hello", 20.0),
            ],
        )
        mem = MagicMock()
        mem.cursor = cur

        llm = MagicMock()
        llm.chat.return_value = {"content": "TOPIC: Testing | SENTIMENT: Productive"}

        summarize_session(mem, llm, 42)

        mem.finalize_medium_memory_session.assert_called_once()
        args = mem.finalize_medium_memory_session.call_args[0]
        assert args[0] == 42       # session_id
        assert args[1] == 100.0    # start_time
        assert args[3] == 2        # msg_count
        assert args[5] == "Testing"
        assert args[6] == "Productive"

        mem.update_day_log.assert_called_once()

    def test_no_session_found(self):
        cur = self._make_cursor(fetchone_val=None)
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_not_called()
        mem.update_day_log.assert_not_called()

    def test_no_telemetry(self):
        cur = self._make_cursor(
            fetchone_val=(100.0,),
            fetchall_val=[],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_not_called()
        mem.update_day_log.assert_not_called()

    def test_empty_tps_values(self):
        cur = self._make_cursor(
            fetchone_val=(200.0,),
            fetchall_val=[
                ("user", "msg1", None),
                ("assistant", "msg2", 0.0),
                ("user", "msg3", -1.0),
            ],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.return_value = {"content": "TOPIC: Chat | SENTIMENT: Neutral"}

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_called_once()
        args = mem.finalize_medium_memory_session.call_args[0]
        assert args[4] == 0.0  # avg_tps = 0 when no valid tps values

    def test_llm_returns_no_topic_format(self):
        cur = self._make_cursor(
            fetchone_val=(100.0,),
            fetchall_val=[("user", "hi", 5.0), ("assistant", "hello", 10.0)],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.return_value = {"content": "Some random response"}

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_called_once()
        args = mem.finalize_medium_memory_session.call_args[0]
        assert args[5] == "General Chitchat"
        assert args[6] == "Neutral"

    def test_llm_extra_whitespace_in_response(self):
        cur = self._make_cursor(
            fetchone_val=(100.0,),
            fetchall_val=[("user", "hello", 5.0)],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.return_value = {"content": "TOPIC:  Testing Stuff  |  SENTIMENT:  Curious  "}

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_called_once()
        args = mem.finalize_medium_memory_session.call_args[0]
        assert args[5] == "Testing Stuff"
        assert args[6] == "Curious"

    def test_llm_raises_exception(self):
        cur = self._make_cursor(
            fetchone_val=(100.0,),
            fetchall_val=[("user", "hi", 5.0)],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.side_effect = Exception("Ollama unreachable")

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_not_called()

    def test_many_telemetry_rows(self):
        rows = [
            ("user" if i % 2 == 0 else "assistant", f"msg_{i}", float(i * 2))
            for i in range(25)
        ]
        cur = self._make_cursor(fetchone_val=(100.0,), fetchall_val=rows)
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.return_value = {"content": "TOPIC: Long chat | SENTIMENT: Mixed"}

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_called_once()
        args = mem.finalize_medium_memory_session.call_args[0]
        assert args[3] == 25   # all rows included in count
        assert args[4] > 0     # avg_tps positive

        # LLM should receive last 20 rows only
        call_arg = llm.chat.call_args[0][0]
        user_content = call_arg[1]["content"]
        lines = user_content.strip().split("\n")
        assert len(lines) == 20, f"Expected 20 lines, got {len(lines)}"

    def test_no_llm_content_key(self):
        cur = self._make_cursor(
            fetchone_val=(100.0,),
            fetchall_val=[("user", "hi", 5.0)],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.return_value = {"no_content": "missing"}

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_called_once()
        args = mem.finalize_medium_memory_session.call_args[0]
        assert args[5] == "General Chitchat"
        assert args[6] == "Neutral"

    def test_no_tps_columns_none(self):
        """Telemetry rows where tps is None should be filtered out."""
        cur = self._make_cursor(
            fetchone_val=(100.0,),
            fetchall_val=[("user", "msg", None), ("assistant", "reply", None)],
        )
        mem = MagicMock()
        mem.cursor = cur
        llm = MagicMock()
        llm.chat.return_value = {"content": "TOPIC: None | SENTIMENT: None"}

        summarize_session(mem, llm, 1)

        mem.finalize_medium_memory_session.assert_called_once()
        # With all None tps, avg_tps should be 0.0
        assert mem.finalize_medium_memory_session.call_args[0][4] == 0.0

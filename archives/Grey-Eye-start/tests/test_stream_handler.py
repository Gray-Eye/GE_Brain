"""Tests for ge_utils.stream_handler — stream_response."""

import time
from unittest.mock import MagicMock

import pytest

from ge_utils.stream_handler import stream_response


def _make_chunk(content="", done=False, eval_count=0):
    msg = {"message": {"content": content}}
    if done:
        msg["done"] = True
        msg["eval_count"] = eval_count
    return msg


class TestStreamHandler:
    """stream_response with mocked engine."""

    def _make_engine(self, chunks):
        eng = MagicMock()
        eng.chat.return_value = iter(chunks)
        return eng

    def test_simple_stream(self):
        chunks = [
            _make_chunk("Hello "),
            _make_chunk("World!"),
            _make_chunk("", done=True, eval_count=3),
        ]
        engine = self._make_engine(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert "Hello" in content
        assert "World!" in content
        assert metrics["tokens"] == 3
        assert isinstance(metrics["ttft"], float)

    def test_thinking_tags_removed(self):
        chunks = [
            _make_chunk("Hello <think>internal"),
            _make_chunk(" thought</think> World!"),
            _make_chunk("", done=True, eval_count=10),
        ]
        engine = self._make_engine(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert "Hello" in content
        assert " World!" in content
        assert "<think>" not in content
        assert "</think>" not in content

    def test_thinking_tags_visible_when_show_thinking(self):
        chunks = [
            _make_chunk("<think>Let me think</think>Answer"),
            _make_chunk("", done=True, eval_count=5),
        ]
        engine = self._make_engine(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=True)
        # Content includes all text, but without <think> tags
        assert "<think>" not in content
        assert "</think>" not in content
        # Both thinking and answer text are in the returned content
        assert "Let me think" in content
        assert "Answer" in content

    def test_no_thinking_tags(self):
        chunks = [
            _make_chunk("Just a plain answer"),
            _make_chunk("", done=True, eval_count=5),
        ]
        engine = self._make_engine(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert content == "Just a plain answer"
        assert metrics["thinking_tokens"] == 0

    def test_metrics_calculated(self):
        start = time.time()
        chunks = [
            _make_chunk("Hello"),
            _make_chunk("", done=True, eval_count=10),
        ]
        engine = self._make_engine(chunks)
        content, metrics = stream_response(engine, [], start, show_thinking=False)
        assert metrics["tokens"] == 10
        assert metrics["thinking_tokens"] + metrics["answer_tokens"] == metrics["tokens"]
        assert metrics["chunk_count"] == 2
        assert metrics["overall_tps"] > 0
        assert metrics["ttft"] >= 0

    def test_done_chunk_mid_stream(self):
        """Handle done flag in the middle of content."""
        chunks = [
            _make_chunk("Part1"),
            _make_chunk(" Part2", done=True, eval_count=7),
        ]
        engine = self._make_engine(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert "Part1" in content
        assert "Part2" in content
        assert metrics["tokens"] == 7

    def test_empty_chunks(self):
        engine = self._make_engine([])
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        # Should handle empty stream gracefully
        assert content == "" or content is not None

    def test_chat_exception(self):
        engine = MagicMock()
        engine.chat.side_effect = Exception("Stream failed")
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        # Should not crash, should return empty
        assert content is not None
        assert content == ""

    def test_chat_exception_sets_default_metrics(self):
        """When streaming fails, metrics dict should have default values."""
        engine = MagicMock()
        engine.chat.side_effect = Exception("Stream connection lost")
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert metrics.get("tokens") == 0
        assert metrics.get("thinking_tokens") == 0
        assert metrics.get("answer_tokens") == 0
        assert metrics.get("ttft") == 0.0
        assert metrics.get("duration") == 0.0
        assert metrics.get("overall_tps") == 0.0

    def test_chat_exception_partial_content_preserved(self):
        """If some chunks were received before the crash, their content is returned."""
        class FailingEngine:
            def __init__(self):
                self.count = 0
            def chat(self, ctx, stream=True):
                yield {"message": {"content": "Partial "}}
                self.count += 1
                yield {"message": {"content": "content "}}
                self.count += 1
                raise Exception("Connection dropped mid-stream")

        engine = FailingEngine()
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert "Partial" in content
        assert "content" in content
        assert metrics.get("tokens") == 0
        assert metrics.get("thinking_tokens") == 0


class TestStreamHandlerWithThinkingRatio:
    """Verify thinking/answer token ratio calculation."""

    def test_half_thinking_half_answer(self):
        chunks = [
            _make_chunk("<think>think text</think>answer text"),
            _make_chunk("", done=True, eval_count=20),
        ]
        engine = MagicMock()
        engine.chat.return_value = iter(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert metrics["thinking_tokens"] > 0
        assert metrics["answer_tokens"] > 0
        assert metrics["thinking_tokens"] + metrics["answer_tokens"] == metrics["tokens"]

    def test_all_thinking_no_answer(self):
        chunks = [
            _make_chunk("<think>only thinking</think>"),
            _make_chunk("", done=True, eval_count=10),
        ]
        engine = MagicMock()
        engine.chat.return_value = iter(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert metrics["answer_tokens"] == 0
        # All tokens attributed to thinking
        assert metrics["thinking_tokens"] == 10

    def test_all_answer_no_thinking(self):
        chunks = [
            _make_chunk("only answer"),
            _make_chunk("", done=True, eval_count=10),
        ]
        engine = MagicMock()
        engine.chat.return_value = iter(chunks)
        content, metrics = stream_response(engine, [], time.time(), show_thinking=False)
        assert metrics["thinking_tokens"] == 0
        assert metrics["answer_tokens"] == 10

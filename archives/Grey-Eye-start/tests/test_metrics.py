"""Tests for ge_utils.metrics — MetricsCollector."""

import time
from ge_utils.metrics import MetricsCollector


def _sample(tokens=100, tps=20.0, ttft=0.5):
    return {"tokens": tokens, "overall_tps": tps, "ttft": ttft}


class TestMetricsCollector:
    """MetricsCollector tracks and reports metrics."""

    def test_empty_collector(self):
        c = MetricsCollector()
        assert len(c) == 0
        stats = c.stats()
        assert stats["total_responses"] == 0
        assert stats["session_duration"] >= 0

    def test_add_single_metric(self):
        c = MetricsCollector()
        c.add(_sample())
        assert len(c) == 1
        stats = c.stats()
        assert stats["total_responses"] == 1
        assert stats["total_tokens"] == 100
        assert stats["avg_tps"] == 20.0
        assert stats["avg_ttft"] == 0.5

    def test_add_multiple_metrics(self):
        c = MetricsCollector()
        c.add(_sample(tokens=100, tps=20.0, ttft=0.5))
        c.add(_sample(tokens=200, tps=30.0, ttft=0.3))
        stats = c.stats()
        assert stats["total_responses"] == 2
        assert stats["total_tokens"] == 300
        assert stats["avg_tps"] == 25.0
        assert stats["avg_ttft"] == 0.4
        assert stats["avg_tokens"] == 150

    def test_recent_empty(self):
        c = MetricsCollector()
        r = c.recent(5)
        assert r["count"] == 0

    def test_recent_with_data(self):
        c = MetricsCollector()
        c.add(_sample(tokens=50, tps=10.0, ttft=0.1))
        c.add(_sample(tokens=100, tps=20.0, ttft=0.5))
        r = c.recent(10)
        assert r["count"] == 2
        assert r["avg_tokens"] == 75

    def test_recent_partial(self):
        c = MetricsCollector()
        for i in range(10):
            c.add(_sample(tokens=100 + i, tps=20.0, ttft=0.5))
        r = c.recent(3)
        assert r["count"] == 3
        # Last 3 tokens: 107, 108, 109 => avg = 108
        assert r["avg_tokens"] == 108.0

    def test_clear(self):
        c = MetricsCollector()
        c.add(_sample())
        assert len(c) == 1
        c.clear()
        assert len(c) == 0
        stats = c.stats()
        assert stats["total_responses"] == 0

    def test_max_history(self):
        c = MetricsCollector(max_history=5)
        for i in range(10):
            c.add(_sample(tokens=100, tps=20.0, ttft=0.5))
        assert len(c) == 5  # max_history enforced

    def test_session_duration_positive(self):
        c = MetricsCollector()
        start = c.start
        time.sleep(0.01)
        stats = c.stats()
        assert stats["session_duration"] > 0
        assert stats["session_duration"] >= time.time() - start - 0.1  # tolerance

    def test_clear_resets_start_time(self):
        c = MetricsCollector()
        old_start = c.start
        time.sleep(0.01)
        c.clear()
        assert c.start > old_start

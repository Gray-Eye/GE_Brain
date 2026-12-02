from collections import deque
import time

class MetricsCollector:
    def __init__(self, max_history=100):
        self.metrics = deque(maxlen=max_history)
        self.start = time.time()

    def add(self, m):
        self.metrics.append(m)

    def stats(self):
        n = len(self.metrics)
        if not n:
            return {"total_responses": 0, "session_duration": time.time() - self.start}
        return {
            "total_responses": n,
            "session_duration": time.time() - self.start,
            "total_tokens": sum(m["tokens"] for m in self.metrics),
            "avg_tps": sum(m["overall_tps"] for m in self.metrics) / n,
            "avg_ttft": sum(m["ttft"] for m in self.metrics) / n,
            "avg_tokens": sum(m["tokens"] for m in self.metrics) / n,
        }

    def recent(self, count=10):
        recent = list(self.metrics)[-count:]
        if not recent:
            return {"count": 0}
        return {
            "count": len(recent),
            "avg_tps": sum(m["overall_tps"] for m in recent) / len(recent),
            "avg_ttft": sum(m["ttft"] for m in recent) / len(recent),
            "avg_tokens": sum(m["tokens"] for m in recent) / len(recent),
        }

    def clear(self):
        self.metrics.clear()
        self.start = time.time()

    def __len__(self):
        return len(self.metrics)


if __name__ == "__main__":
    c = MetricsCollector()
    assert len(c) == 0
    assert c.stats()["total_responses"] == 0

    c.add({"tokens": 100, "overall_tps": 20.0, "ttft": 0.5})
    assert len(c) == 1
    assert c.stats()["total_responses"] == 1
    assert c.stats()["total_tokens"] == 100
    assert c.recent()["count"] == 1

    c.add({"tokens": 200, "overall_tps": 30.0, "ttft": 0.3})
    assert c.stats()["total_responses"] == 2
    assert c.stats()["total_tokens"] == 300
    assert c.recent(1)["count"] == 1
    assert c.recent(1)["avg_tokens"] == 200

    c.clear()
    assert len(c) == 0

    print("all metrics checks passed")

import time
import logging

logger = logging.getLogger(__name__)


def summarize_session(memory, llm, session_id):
    try:
        cur = memory.cursor
        cur.execute("SELECT start_time FROM sessions WHERE id = ?", (session_id,))
        res = cur.fetchone()
        if not res:
            return
        start_time = res[0]
        duration = time.time() - start_time

        cur.execute("SELECT role, content, tps FROM telemetry WHERE timestamp >= ?", (start_time,))
        rows = cur.fetchall()
        if not rows:
            return

        msgs = len(rows)
        tps_vals = [r[2] for r in rows if r[2] and r[2] > 0]
        avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0

        # Last 20 messages for LLM digest
        history = "\n".join(f"{r[0].upper()}: {r[1]}" for r in rows[-20:])
        prompt = [
            {"role": "system", "content": "Extract core topic (one sentence) and sentiment (one word) "
                                          "from this conversation. Format: TOPIC: ... | SENTIMENT: ..."},
            {"role": "user", "content": history},
        ]
        resp = llm.chat(prompt).get("content", "")

        topic = "General Chitchat"
        sentiment = "Neutral"
        if "TOPIC:" in resp and "|" in resp:
            parts = resp.split("|")
            topic = parts[0].replace("TOPIC:", "").strip()
            sentiment = parts[1].replace("SENTIMENT:", "").strip()

        memory.finalize_medium_memory_session(
            session_id, start_time, duration, msgs, avg_tps, topic, sentiment
        )

        memory.update_day_log(
            time.strftime("%Y-%m-%d", time.localtime(start_time)), duration, avg_tps
        )

        logger.info("Session summarized successfully")
    except Exception as e:
        logger.error(f"Summarization failed: {e}")


if __name__ == "__main__":
    class MockCursor:
        def execute(self, sql, params=None):
            if "sessions" in sql:
                self.result = [(100.0,)]
            elif "telemetry" in sql:
                self.result = [("user", "hi", 10.0), ("assistant", "hello", 20.0)]
            return self
        def fetchone(self):
            return self.result[0] if self.result else None
        def fetchall(self):
            return self.result

    class MockMemory:
        cursor = MockCursor()
        def finalize_medium_memory_session(self, *a):
            self.called = a
        def update_day_log(self, *a):
            self.day = a

    class MockLLM:
        def chat(self, ctx, **kw):
            return {"content": "TOPIC: Testing | SENTIMENT: Productive"}

    mem = MockMemory()
    llm = MockLLM()
    summarize_session(mem, llm, 1)
    assert mem.called is not None
    assert mem.called[0] == 1

    print("all aggregator checks passed")

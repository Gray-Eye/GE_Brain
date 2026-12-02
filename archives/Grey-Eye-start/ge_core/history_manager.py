import time
import threading
from queue import Queue


class HistoryManager:
    def __init__(self, engine=None, threshold=15, memory=None):
        self.engine = engine
        self.threshold = threshold
        self.memory = memory
        self.summary = ""
        self.summary_timestamp = 0
        self.recent_messages = []
        self._queue = Queue(maxsize=5)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._is_summarizing = False
        if self.memory:
            self._load_long_term_context()

    def _load_long_term_context(self):
        self.memory.cursor.execute("SELECT summary, timestamp FROM summaries ORDER BY timestamp DESC LIMIT 1")
        row = self.memory.cursor.fetchone()
        if row:
            self.summary, self.summary_timestamp = row[0], row[1]
        for h in reversed(self.memory.get_conversation_history(limit=5)):
            self.recent_messages.append({"role": h[1], "content": h[2], "timestamp": h[0]})

    def add_message(self, role, content):
        self.recent_messages.append({"role": role, "content": content, "timestamp": time.time()})
        if len(self.recent_messages) >= self.threshold:
            self._queue_summarization()

    def _queue_summarization(self):
        if self._queue.full():
            return
        msgs, self.recent_messages = self.recent_messages[:-3], self.recent_messages[-3:]
        try:
            self._queue.put(msgs, block=False)
        except Exception:
            self.recent_messages = msgs + self.recent_messages

    def _worker(self):
        while True:
            try:
                msgs = self._queue.get(timeout=1.0)
                if msgs and self.engine:
                    self._perform_summarization(msgs)
                self._queue.task_done()
            except Exception:
                pass

    def _perform_summarization(self, messages):
        if self._is_summarizing:
            return
        if not self.engine:
            return
        self._is_summarizing = True
        try:
            prompt = "Summarize this conversation concisely (max 3 sentences):\n" + "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
            ctx = [{"role": "system", "content": "You are a conversation summarizer. Be concise."}, {"role": "user", "content": prompt}]
            response = self.engine.chat(ctx)
            self.summary = response["content"]
            self.summary_timestamp = time.time()
            if self.memory:
                self.memory.log_summary(prompt, self.summary, len(messages))
        except Exception:
            pass
        finally:
            self._is_summarizing = False

    def forget_recent(self, minutes):
        cutoff = time.time() - minutes * 60
        n = len(self.recent_messages)
        self.recent_messages = [m for m in self.recent_messages if m["timestamp"] < cutoff]
        purged = self.summary_timestamp > cutoff
        if purged:
            self.summary, self.summary_timestamp = "", 0
        return n - len(self.recent_messages), purged

    def get_context(self, system_prompt):
        ctx = [{"role": "system", "content": system_prompt}]
        if self.summary:
            ctx.append({"role": "system", "content": f"[Previous conversation summary]\n{self.summary}"})
        for m in self.recent_messages:
            ctx.append({"role": m["role"], "content": m["content"]})
        return ctx

    def clear(self):
        self.recent_messages, self.summary, self.summary_timestamp = [], "", 0

    def get_last_remembered(self, n=2):
        return self.recent_messages[:n]


if __name__ == "__main__":
    hm = HistoryManager(engine=None, threshold=3)
    hm.add_message("user", "hello")
    hm.add_message("assistant", "hi")
    ctx = hm.get_context("test prompt")
    assert len(ctx) >= 2
    assert ctx[0]["content"] == "test prompt"
    assert ctx[-1]["role"] == "assistant"
    print("history_manager OK")

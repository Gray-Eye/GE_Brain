import os
import sys
import time
import threading
import concurrent.futures
from .llm_engine import LLMEngine
from .memory_engine import MemoryEngine
from .rag_sync import RAGSync
from .history_manager import HistoryManager
from .personality import get_system_prompt
from .command_processor import CommandProcessor
from .config import GEConfig, BLOCKED_PATTERNS
from .knowledge_router import KnowledgeRouter


_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)


class SessionManager:
    def __init__(self, config, modelfile_path=""):
        self.config = config
        self.humor = config.humor_level
        self.session_id = -1
        self.engine = LLMEngine(model_name=config.model_name, host=config.ollama_host, context_window=config.context_window)
        self.memory = MemoryEngine()
        self.memory.rag = RAGSync(
            data_dir=os.path.join(_REPO, "data", "knowledge"),
            model_path=os.path.join(_REPO, "models", "all-MiniLM-L6-v2"),
        )
        self.history = HistoryManager(engine=self.engine, threshold=config.history_threshold, memory=self.memory)
        self.cmd = CommandProcessor(self.history, self.memory)
        self.offline_mode = False
        self.ollama_available = True
        self._rag_warning_shown = False
        self._poll_interval = 30
        self._poll_thread = None
        self._ensure_model_ready(modelfile_path)

    def _ensure_model_ready(self, modelfile_path):
        print("*happy beeps* GE is performing self-diagnostics...")
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            healthy, available, error = self.engine.get_status()
            if healthy:
                if not available and modelfile_path:
                    print("\nGE: *confused whistle* Registering model...")
                    ok, msg = self.engine.ensure_model(modelfile_path)
                    if not ok:
                        print(f"GE: *sad whistle* {msg}")
                        sys.exit(1)
                    print("Model registered!")
                print("All systems ready!\n")
                return
            if attempt < max_retries:
                print(f"Retrying... ({attempt}/{max_retries})")
                time.sleep(2)
        # All retries exhausted — enter offline mode
        print("\nOllama not available. Entering offline mode — local commands only. I'll check every 30s.")
        self.offline_mode = True
        self.ollama_available = False
        self._start_offline_poll()

    def _start_offline_poll(self):
        """Start the background thread that polls Ollama availability."""
        self._poll_thread = threading.Thread(target=self._offline_poll_ollama, daemon=True)
        self._poll_thread.start()

    def _offline_poll_ollama(self):
        """Periodically check if Ollama has become available again."""
        while not self.ollama_available:
            time.sleep(self._poll_interval)
            healthy, _, _ = self.engine.get_status()
            if healthy:
                self.ollama_available = True
                self.offline_mode = False
                print("\nOllama is back! Type your message to continue.")

    def _sanitize_input(self, user_input: str) -> str:
        """Sanitize user input to prevent prompt injection attacks.

        - Strips null bytes
        - Removes control characters (except \\t, \\n, \\r)
        - Truncates to config.max_input_length
        - Strips known prompt injection patterns
        - Replaces invalid UTF-8 sequences
        """
        if not isinstance(user_input, str):
            return ""
        # Step 1: Replace invalid UTF-8 sequences
        sanitized = user_input.encode("utf-8", errors="replace").decode("utf-8")
        # Step 2: Strip null bytes
        sanitized = sanitized.replace("\x00", "")
        # Step 3: Remove control characters except tab, newline, carriage return
        sanitized = "".join(
            ch for ch in sanitized
            if ch in ("\t", "\n", "\r") or ord(ch) >= 0x20
        )
        # Step 4: Strip known prompt injection patterns (case-insensitive)
        lower = sanitized.lower()
        for pattern in BLOCKED_PATTERNS:
            lower_pattern = pattern.lower()
            while lower_pattern in lower:
                idx = lower.find(lower_pattern)
                sanitized = sanitized[:idx] + sanitized[idx + len(pattern):]
                lower = sanitized.lower()
        # Step 5: Truncate to max_input_length
        max_len = getattr(self.config, "max_input_length", 4096)
        if len(sanitized) > max_len:
            print(f"[Input truncated to {max_len} characters]")
            sanitized = sanitized[:max_len]
        return sanitized

    def _run_rag_query(self, user_input, embedding=None):
        """Run RAG query. Returns (doc_ctx, mem_ctx, seen_set)."""
        doc_ctx, mem_ctx = "", ""
        seen = set()
        if self.memory.rag.is_ready():
            results = self.memory.rag.query(user_input, k=5, embedding=embedding)
            for r in results:
                st = r.get("source_type", "conversation")
                if st == "document":
                    meta = r.get("metadata", {})
                    doc_ctx += f"- [DOC: {meta.get('source', 'Unknown')}] {r['content']}\n"
                else:
                    ts = r.get("timestamp", 0)
                    if time.time() - ts > 300 and r["content"] not in seen:
                        seen.add(r["content"])
                        mem_ctx += f"- [{time.strftime('%Y-%m-%d %H:%M', time.localtime(ts))}] {r['role'].upper()}: {r['content']}\n"
        return doc_ctx, mem_ctx, seen

    def _run_kr_query(self, user_input, embedding=None):
        """Run KnowledgeRouter query. Returns (ka_ctx, seen_set)."""
        ka_ctx = ""
        seen = set()
        router = KnowledgeRouter()
        ka_results, _, _ = router.query(user_input, k=3, embedding=embedding)
        for r in ka_results:
            if r.get("content", "") not in seen:
                seen.add(r["content"])
                ka_ctx += f"- [BRIDGE: {r.get('role', 'system').upper()}] {r['content'][:300]}\n"
        return ka_ctx, seen

    def _build_context(self, user_input):
        user_input = self._sanitize_input(user_input)
        prompt = get_system_prompt(self.humor)

        # RAG readiness warning (once per session)
        if not self._rag_warning_shown and hasattr(self.memory, "rag"):
            rag_msg = self.memory.rag.get_ready_message()
            if rag_msg:
                print(f"Note: RAG is not ready — {rag_msg}")
            self._rag_warning_shown = True

        dates = self.memory.get_interaction_dates(limit=10)
        if dates:
            prompt += f"\n[SYSTEM NOTE: Past interactions on: {', '.join(dates)}.]"
        embedding = None
        if self.memory.rag.is_ready() and self.memory.rag._ensure_model():
            embedding = self.memory.rag.model.encode([user_input])
        doc_ctx, mem_ctx, ka_ctx = "", "", ""
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            rag_future = ex.submit(self._run_rag_query, user_input, embedding)
            kr_future = ex.submit(self._run_kr_query, user_input, embedding)
            doc_ctx, mem_ctx, seen_conv = rag_future.result()
            ka_ctx, kr_seen = kr_future.result()
            seen_conv.update(kr_seen)
        if doc_ctx:
            prompt += f"\n<external_knowledge>\n{doc_ctx}</external_knowledge>\nUse strictly as context.\n"
        if mem_ctx:
            prompt += f"\n<recalled_memories>\n{mem_ctx}</recalled_memories>\nUse as context only.\n"
        if ka_ctx:
            prompt += f"\n<artificial_knowledge>\n{ka_ctx}</artificial_knowledge>\nUse as context only.\n"
        return self.history.get_context(prompt)

    def _stream_and_log(self, context, start_time, user_input=None):
        from ge_utils.stream_handler import stream_response
        content, m = stream_response(self.engine, context, start_time, show_thinking=self.cmd.show_thinking)
        m.setdefault("thinking_tokens", 0)
        m.setdefault("answer_tokens", 0)
        m.setdefault("total_duration", m.get("duration", 0))
        self.history.add_message("assistant", content)
        cpu_pct, ram_pct, cpu_temp = self.memory._get_system_metrics()
        self.memory.log_interaction(
            "assistant", content, tokens=m["tokens"], tps=m["overall_tps"],
            total_duration=m["total_duration"], ttft=m["ttft"],
            thinking_tokens=m["thinking_tokens"], answer_tokens=m["answer_tokens"],
            cpu_percent=cpu_pct, ram_percent=ram_pct, temperature_cpu=cpu_temp)
        self.memory._log_hardware_performance(
            cpu_pct, ram_pct, cpu_temp,
            tps=m["overall_tps"],
            response_time=m["total_duration"],
            model_name=self.config.model_name)
        ttft_s = m["duration"]
        think_s = ""
        if m.get("thinking_tokens", 0) > 0:
            think_s = f" [Think: {m['thinking_tokens']} | Ans: {m['answer_tokens']}]"
        print(f"[Stats: TTFT {m['ttft']:.2f}s | Streaming {m.get('streaming_duration', 0):.2f}s | "
              f"Total {m.get('total_duration', 0):.2f}s]\n"
              f"[Tokens: {m['tokens']}{think_s} | Chunks: {m.get('chunk_count', 0)} | "
              f"Streaming {m.get('streaming_tps', 0):.1f} tps | Overall {m['overall_tps']:.1f} tps]")
        if hasattr(self.memory, "rag"):
            self.memory.rag._maybe_save()
        return content

    def _get_init_context_and_greet(self):
        """Build the initial greeting context and return it, or return None in offline mode."""
        if self.offline_mode:
            return None
        init_prompt = "Power on and greet your user. Tell them you're ready to help."
        ctx = [{"role": "system", "content": get_system_prompt(self.humor)}, {"role": "user", "content": init_prompt}]
        self.history.add_message("user", init_prompt)
        self.memory.log_interaction("user", init_prompt)
        return ctx

    def run(self):
        self.session_id = self.memory.start_session({"command": "auto_start", "timestamp": time.time()})

        # Initial greeting (skip in offline mode)
        if not self.offline_mode:
            try:
                ctx = self._get_init_context_and_greet()
                if ctx:
                    self._stream_and_log(ctx, time.time())
            except Exception:
                sys.exit(1)
        else:
            print("GE is in offline mode. Use /help for available commands.")

        print("\nCommands: 'exit' to quit | '/humor 0-10' | 'forget N' | '/stats' | '/help'")
        print("-" * 60 + "\n")
        try:
            while True:
                try:
                    inp = input("You: ").strip()
                    if not inp:
                        continue
                    inp = self._sanitize_input(inp)
                    self.humor, should_exit, was_cmd = self.cmd.process(inp, self.humor)
                    if should_exit:
                        break
                    if was_cmd:
                        continue
                    # Non-command input
                    if self.offline_mode:
                        if not self.ollama_available:
                            print("Ollama is offline — use /commands or wait for reconnection")
                        else:
                            # Ollama just reconnected — offer to process
                            print("Ollama is back! You can now use text input.")
                        continue
                    start = time.time()
                    self.history.add_message("user", inp)
                    self.memory.log_interaction("user", inp)
                    ctx = self._build_context(inp)
                    self._stream_and_log(ctx, start, inp)
                except KeyboardInterrupt:
                    print("\nGE: *urgent beep* Shutting down...")
                    break
        finally:
            self._cleanup()

    def _cleanup(self):
        print("\n*whirring* Saving memories...")
        if self.session_id > 0:
            self.memory.end_session(self.session_id)
        from ge_utils.aggregator import summarize_session
        try:
            summarize_session(self.memory, self.engine, self.session_id)
        except Exception:
            pass
        self.memory.close()
        print("\nSession ended.")


if __name__ == "__main__":
    print("session_manager module loaded. Run through main.py for live session.")
    print("session_manager OK")

import re
import time
import os
import psutil


class CommandProcessor:
    def __init__(self, history_manager, memory_engine):
        self.history = history_manager
        self.memory = memory_engine
        self.show_thinking = True

    def process(self, user_input, humor_level):
        inp = user_input.lower().strip()
        if inp in ("exit", "quit", "goodbye", "bye", "ge go to sleep"):
            print("\nGE: *sad beep* Powering down... Goodbye!")
            return humor_level, True, True
        if inp in ("/help", "help", "?", "commands"):
            self._help()
            return humor_level, False, True
        if inp in ("/stats", "/status", "stats", "status"):
            self._stats()
            return humor_level, False, True
        m = re.search(r"(?:/humor|humor\s+)(-?\d+)", user_input)
        if m:
            h = max(0, min(10, int(m.group(1))))
            print(f"*spinning head* Humor adjusted to {h}\n")
            return h, False, True
        parts, cmd = user_input.split(), (user_input.split()[0].lower() if user_input.split() else "")
        if cmd in ("/forget", "forget"):
            return self._forget(user_input, humor_level)
        if cmd == "/rag":
            return self._rag(user_input, humor_level)
        if cmd == "/search":
            return self._rag("/rag search " + " ".join(parts[1:]), humor_level)
        if cmd in ("/clear", "reset"):
            self._clear()
            return humor_level, False, True
        if cmd in ("/sync", "/index"):
            print("\n*whirring* Syncing Recall Layer...")
            self.memory.sync_to_access_layer()
            print("GE: *beep* Recall Layer is now up to date.\n")
            return humor_level, False, True
        if inp in ("/sessions",):
            self._session_stats()
            return humor_level, False, True
        if inp.startswith("/session"):
            return self._session(user_input, humor_level)
        if inp.startswith("/recall"):
            return self._recall(user_input, humor_level)
        if inp.startswith("/thinking"):
            return self._thinking(user_input, humor_level)
        if cmd == "/hardware":
            print(f"\n{self.cmd_hardware()}\n")
            return humor_level, False, True
        return humor_level, False, False

    def _rag(self, user_input, humor_level):
        parts = user_input.split()
        if len(parts) < 2:
            print("\nGE: *confused whistle* Usage:\n   /rag add <path>   - Ingest a file or folder\n   /rag status       - Show knowledge base metrics\n   /rag clear        - Wipe document knowledge\n")
            return humor_level, False, True
        cmd = parts[1].lower()
        if cmd == "add":
            if len(parts) < 3:
                print("GE: *confused whistle* Please specify a path to add.")
                return humor_level, False, True
            path = " ".join(parts[2:])
            print(f"\n*whirring* Ingesting '{path}' into knowledge base...")
            try:
                self.memory.rag.ingest_path(path)
                print("GE: *happy beep* Ingestion complete!\n")
            except Exception:
                print("GE: *sad beep* RAG system not available.\n")
        elif cmd == "status":
            rag = self.memory.rag
            if not rag.is_ready():
                print("\nGE: *sad beep* RAG system is not initialized.\n")
                return humor_level, False, True
            total = len(rag.metadata)
            doc_chunks = [m for m in rag.metadata if m.get("source_type") == "document"]
            conv_chunks = [m for m in rag.metadata if m.get("source_type") == "conversation"]
            doc_sources = {}
            for c in doc_chunks:
                meta = c.get("metadata", {})
                doc_sources[meta.get("source")] = meta.get("size_mb", 0)
            print("\n" + "=" * 50)
            print("GE KNOWLEDGE BASE STATUS")
            print("=" * 50)
            print(f"Total entries: {total}")
            print(f"  Conversations: {len(conv_chunks)} interactions")
            print(f"  Documents: {len(doc_chunks)} chunks from {len(doc_sources)} files")
            print(f"Total Doc Size: {sum(doc_sources.values()):.2f} MB")
            print("=" * 50 + "\n")
        elif cmd in ("search", "query"):
            if len(parts) < 3:
                print("GE: *confused whistle* Please specify a search query.")
                return humor_level, False, True
            query = " ".join(parts[2:])
            print(f"\n*whirring* Searching for: '{query}'...")
            results = [r for r in self.memory.semantic_recall(query, k=10) if r.get("metadata", {}).get("source_type") == "document"]
            if not results:
                print("GE: *sad whistle* No matches found in your document library.")
            else:
                print("\nTOP {} DOCUMENT MATCHES".format(len(results)))
                print("=" * 60)
                for i, r in enumerate(results, 1):
                    meta = r.get("metadata", {})
                    print(f"\n[{i}] {meta.get('source', 'Unknown')} (Page {meta.get('page_index', '?')})")
                    print(f"   {r['content'].strip()[:200]}...")
                print()
        elif cmd == "clear":
            print("\n*serious beep* WARNING: This will clear document knowledge only.")
            if input("Type 'CLEAR' to proceed: ") == "CLEAR":
                rag = self.memory.rag
                rag.metadata = [m for m in rag.metadata if m.get("source_type") != "document"]
                if not rag.metadata:
                    if os.path.exists(rag.index_path):
                        os.remove(rag.index_path)
                    rag._initialize()
                rag.save()
                print("GE: *beep* Knowledge base cleared.")
            else:
                print("GE: *relieved beep* Operation cancelled.")
            print()
        return humor_level, False, True

    def _recall(self, user_input, humor_level):
        query = user_input.replace("/recall", "").strip()
        if not query:
            print("\nGE: *confused whistle* Usage: '/recall <topic>'")
            return humor_level, False, True
        print(f"\n*searching* Recalling memories about '{query}'...")
        results = self.memory.semantic_recall(query, k=3)
        if not results:
            print("GE: *sad beep* I don't recall anything relevant.\n")
            return humor_level, False, True
        print(f"GE: *found something* {len(results)} relevant past interactions.\n")
        ctx = "[RECALLED MEMORIES]\n" + "\n".join(f"({time.strftime('%Y-%m-%d', time.localtime(r['timestamp']))}) {r['role'].upper()}: {r['content']}" for r in results)
        self.history.add_message("system", f"The following are recalled memories relevant to '{query}':\n{ctx}")
        print("GE: *beep* Context injected. Ask me anything about these memories!\n")
        return humor_level, False, True

    def _thinking(self, user_input, humor_level):
        parts = user_input.split()
        if len(parts) < 2:
            print(f"\nGE: Thinking output is currently [{'ON' if self.show_thinking else 'OFF'}]")
            print("   Usage: /thinking on|off|toggle\n")
            return humor_level, False, True
        arg = parts[1].lower()
        if arg in ("on", "true", "1", "yes"):
            self.show_thinking = True
            print("\nGE: *beep* Thinking output enabled.\n")
        elif arg in ("off", "false", "0", "no"):
            self.show_thinking = False
            print("\nGE: *beep* Thinking output disabled.\n")
        elif arg == "toggle":
            self.show_thinking = not self.show_thinking
            print(f"\nGE: *click* Thinking output toggled to [{'ON' if self.show_thinking else 'OFF'}].\n")
        else:
            print("\nGE: *confused beep* Usage: '/thinking on|off|toggle'\n")
        return humor_level, False, True

    def _forget(self, user_input, humor_level):
        m = re.search(r"forget\s+(\d+)", user_input)
        if not m or int(m.group(1)) <= 0:
            print("\nGE: *confused whistle* Usage: 'forget <N> minutes'")
            return humor_level, False, True
        minutes = int(m.group(1))
        print(f"\n*whirring* Initiating Forget Protocol ({minutes} minutes)...")
        db_deleted = self.memory.forget_last_n_minutes(minutes)
        active_deleted, summary_purged = self.history.forget_recent(minutes)
        print(f"GE: *data purged* {db_deleted} disk records and {active_deleted} active memories deleted.")
        if summary_purged:
            print("GE: *confused whistle* Recent summary was also purged.")
        last = self.history.get_last_remembered(2)
        if last:
            print("\nGE: My earliest preserved memories:")
            for msg in last:
                preview = msg["content"][:50] + ("..." if len(msg["content"]) > 50 else "")
                print(f" - {msg['role'].capitalize()}: {preview}")
        else:
            print("GE: My active memory is now completely empty.")
        print()
        return humor_level, False, True

    def _clear(self):
        print("\n*serious beep* WARNING: This will clear ALL memory data!")
        if input("Are you sure? Type 'CONFIRM' to proceed: ") == "CONFIRM":
            self.memory.clear_all()
            self.history.clear()
            print("GE: *data wipe complete* All memory has been cleared.")
        else:
            print("GE: *relieved beep* Clear operation cancelled.")
        print()

    def _session_stats(self):
        stats = self.memory.get_session_stats()
        print("\n" + "=" * 50)
        print("SESSION STATISTICS")
        print("=" * 50)
        print(f"Total sessions: {stats.get('total_sessions', 0)}")
        print(f"Avg duration: {stats.get('avg_duration_seconds', 0):.1f} seconds")
        print("=" * 50 + "\n")

    def _session(self, user_input, humor_level):
        parts = user_input.split()
        if len(parts) == 1:
            self._session_stats()
        elif len(parts) >= 2 and parts[1] == "start":
            metadata = {"command": "manual_start", "timestamp": time.time()}
            if len(parts) > 2:
                metadata["name"] = " ".join(parts[2:])
            sid = self.memory.start_session(metadata)
            print(f"\nGE: *happy beep* New session started (ID: {sid})\n")
        elif len(parts) >= 2 and parts[1] == "end":
            print("\nGE: *sad beep* Session ended.\n")
        return humor_level, False, True

    def _stats(self):
        s = self.memory.get_stats()
        print("\n" + "=" * 60)
        print("GE SYSTEM STATISTICS")
        print("=" * 60)
        print(f"\nTotal interactions: {s['total_interactions']}")
        print(f"Avg tokens/response: {s['avg_tokens_per_response']:.1f}")
        print(f"Avg processing speed: {s['avg_tps']:.1f} tokens/sec")
        print(f"Avg response time: {s['avg_response_time']:.2f} seconds")
        print("=" * 60 + "\n")

    def cmd_hardware(self):
        try:
            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory()
            temp_str = ""
            try:
                temps = psutil.sensors_temperatures()
                for name, entries in temps.items():
                    if entries:
                        temp_str = f", CPU temp: {entries[0].current}°C"
                        break
            except AttributeError:
                temp_str = ""
            lines = [
                f"CPU: {cpu}%",
                f"RAM: {ram.percent}% ({ram.used // (1024**3)}GB / {ram.total // (1024**3)}GB)",
                f"{temp_str}",
                f"CPU cores: {psutil.cpu_count(logical=True)} logical / {psutil.cpu_count(logical=False)} physical",
            ]
            return "\n".join(lines)
        except Exception as e:
            return f"Hardware info unavailable: {e}"

    def _help(self):
        print("\n" + "=" * 60)
        print("GE COMMAND REFERENCE")
        print("=" * 60)
        print("\nConversation:")
        print("   /recall <topic>   - Recall past memories")
        print("   /rag add <path>   - Ingest a file/folder")
        print("   /rag status       - Knowledge base status")
        print("   /rag clear        - Clear document knowledge")
        print("   /sync             - Update Recall Layer")
        print("   /humor <0-10>     - Adjust humor level")
        print("   /thinking on|off  - Toggle thinking tokens")
        print("   forget <N>        - Forget last N minutes")
        print("   /clear            - Clear ALL memory")
        print("\nInfo:")
        print("   /stats, /status   - System stats")
        print("   /session          - Session stats")
        print("   /hardware         - System hardware metrics")
        print("   /help, ?          - This help")
        print("\nExit:")
        print("   exit, quit, bye   - Shut down GE")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from ge_core.history_manager import HistoryManager
    from ge_core.memory_engine import MemoryEngine
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    mem = MemoryEngine(data_dir=tmp)
    hm = HistoryManager(engine=None, memory=mem)
    cp = CommandProcessor(hm, mem)
    h, e, w = cp.process("exit", 5)
    assert e is True
    h, e, w = cp.process("hello there", 5)
    assert e is False and w is False
    h, e, w = cp.process("/humor 7", 5)
    assert h == 7 and w is True
    h, e, w = cp.process("/humor 99", 5)
    assert h == 10
    mem.close()
    shutil.rmtree(tmp)
    print("command_processor OK")

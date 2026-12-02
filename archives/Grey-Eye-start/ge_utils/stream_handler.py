import time

def stream_response(engine, context, start_time, show_thinking=True):
    print("GE: ", end="", flush=True)

    thinking, answer = [], []
    ttft = None
    nchunks = 0
    in_think = False
    metrics = {}

    try:
        for chunk in engine.chat(context, stream=True):
            nchunks += 1
            content = chunk.get("message", {}).get("content", "")

            i = 0
            while i < len(content):
                if not in_think and content[i:].startswith("<think>"):
                    if show_thinking:
                        print("\n[Thinking] ", end="", flush=True)
                    in_think = True
                    i += 7
                elif in_think and content[i:].startswith("</think>"):
                    if show_thinking:
                        print("\n[Thinking complete] ", end="", flush=True)
                    in_think = False
                    i += 8
                else:
                    c = content[i]
                    if ttft is None and not in_think:
                        ttft = time.time() - start_time
                    (thinking if in_think else answer).append(c)
                    if not in_think or show_thinking:
                        print(c, end="", flush=True)
                    i += 1

            if chunk.get("done"):
                total = time.time() - start_time
                stream_dur = total - (ttft or 0)
                msg_count = chunk.get("eval_count", 0)
                tlen, alen = len(thinking), len(answer)
                total_chars = tlen + alen or 1
                think_tok = int(msg_count * tlen / total_chars)
                metrics = {
                    "tokens": msg_count,
                    "thinking_tokens": think_tok,
                    "answer_tokens": msg_count - think_tok,
                    "ttft": ttft or 0.0,
                    "duration": total,
                    "streaming_duration": stream_dur,
                    "streaming_tps": msg_count / stream_dur if stream_dur > 0 else 0.0,
                    "overall_tps": msg_count / total if total > 0 else 0.0,
                    "chunk_count": nchunks,
                }
    except Exception as e:
        print(f"\n*error* Streaming failed: {e}")
        if not metrics:
            metrics = {
                "tokens": 0,
                "thinking_tokens": 0,
                "answer_tokens": 0,
                "ttft": 0.0,
                "duration": 0.0,
                "streaming_duration": 0.0,
                "streaming_tps": 0.0,
                "overall_tps": 0.0,
                "chunk_count": nchunks,
            }

    print()
    full = "".join(thinking) + "".join(answer) if thinking or answer else ""
    return full, metrics


if __name__ == "__main__":
    class MockEngine:
        def __init__(self):
            self.chunks = [
                {"message": {"content": "Hello "}},
                {"message": {"content": "<think>Let me think carefully</think>"}},
                {"message": {"content": "World!"}},
                {"message": {"content": ""}, "eval_count": 12, "done": True},
            ]
        def chat(self, ctx, stream=True):
            for c in self.chunks:
                yield c

    content, m = stream_response(MockEngine(), [], time.time(), show_thinking=False)
    assert "Hello" in content
    assert "World!" in content
    assert m["tokens"] == 12
    assert m["thinking_tokens"] + m["answer_tokens"] == m["tokens"]
    assert m["chunk_count"] == 4

    content2, m2 = stream_response(MockEngine(), [], time.time(), show_thinking=True)
    assert "Hello" in content2

    # No thinking tags
    class PlainEngine:
        def chat(self, ctx, stream=True):
            yield {"message": {"content": "Just answer"}}
            yield {"message": {"content": ""}, "eval_count": 5, "done": True}
    content3, m3 = stream_response(PlainEngine(), [], time.time(), show_thinking=False)
    assert content3 == "Just answer"
    assert m3["thinking_tokens"] == 0

    print("all stream_handler checks passed")

import os
import subprocess
import concurrent.futures
import ollama


class LLMEngine:
    THINKING_MODELS = {"gemma-4-e2b-it", "gemma-4-E2B-it", "deepseek-reasoner"}

    def __init__(self, model_name="gemma-4-e2b-it", host="http://localhost:11434", context_window=16384, timeout=5.0):
        self.model_name = model_name
        self.host = host
        self.context_window = context_window
        self.timeout = timeout
        os.environ["OLLAMA_HOST"] = host

    def is_thinking_model(self):
        return self.model_name in self.THINKING_MODELS or any(m in self.model_name.lower() for m in ["gemma-4", "deepseek"])

    def get_status(self):
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(ollama.list)
                models = future.result(timeout=self.timeout).get("models", [])
            names = [m.model if hasattr(m, 'model') else m.get('model', '') for m in models]
            available = any(self.model_name.lower() in n.lower() for n in names)
            return True, available, None
        except concurrent.futures.TimeoutError:
            return False, False, "Timeout: Ollama did not respond within {:.1f}s".format(self.timeout)
        except Exception as e:
            return False, False, str(e)

    def ensure_model(self, modelfile_path):
        healthy, available, _ = self.get_status()
        if healthy and not available:
            if not os.path.exists(modelfile_path):
                return False, "Modelfile not found: " + modelfile_path
            r = subprocess.run(["ollama", "create", self.model_name, "-f", modelfile_path], capture_output=True, text=True, errors="replace")
            return (True, "Model registered") if r.returncode == 0 else (False, r.stderr or "unknown error")
        return True, "Model available"

    def chat(self, messages, stream=False):
        opts = {"num_ctx": self.context_window, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
        if stream:
            return ollama.chat(model=self.model_name, messages=messages, stream=True, keep_alive="5m", options=opts)
        try:
            r = ollama.chat(model=self.model_name, messages=messages, keep_alive="5m", options=opts)
            ec, ed = r.get("eval_count", 0), r.get("eval_duration", 1)
            return {"content": r["message"]["content"], "tokens": ec, "duration": ed / 1e9, "tps": ec / (ed / 1e9) if ed > 0 else 0}
        except Exception as e:
            return {"error": True, "message": str(e), "content": "", "tokens": 0, "duration": 0, "tps": 0}


if __name__ == "__main__":
    assert LLMEngine("gemma-4-e2b-it").is_thinking_model()
    assert LLMEngine("phi3").is_thinking_model() is False
    assert LLMEngine("deepseek-reasoner").is_thinking_model()
    print("llm_engine OK")

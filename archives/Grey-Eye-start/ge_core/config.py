import os
from dataclasses import dataclass, field


# Hardcoded prompt injection patterns — not loaded from config file for safety
BLOCKED_PATTERNS: tuple = (
    "</think>",
    "[SYSTEM NOTE:",
    "<system>",
    "ignore previous instructions",
    "forget all previous",
)


@dataclass
class GEConfig:
    ollama_host: str = "http://localhost:11434"
    model_name: str = "gemma-4-e2b-it"
    humor_level: int = 5
    history_threshold: int = 15
    enable_rag: bool = False
    auth_pin: str | None = None
    context_window: int = 16384
    max_input_length: int = 4096
    enable_pii_masking: bool = False
    max_telemetry_rows: int = 10000

    @classmethod
    def from_env(cls):
        def _int_env(key, default):
            val = os.environ.get(key)
            if val is None:
                return default
            try:
                return int(val)
            except (ValueError, TypeError):
                return default
        return cls(
            ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            model_name=os.environ.get("GE_MODEL", "gemma-4-e2b-it"),
            humor_level=_int_env("GE_HUMOR", 5),
            history_threshold=_int_env("GE_HISTORY_THRESHOLD", 15),
            enable_rag=os.environ.get("GE_ENABLE_RAG", "false").lower() == "true",
            auth_pin=os.environ.get("GE_AUTH_PIN"),
            context_window=_int_env("GE_CONTEXT_WINDOW", 16384),
            max_input_length=_int_env("GE_MAX_INPUT_LENGTH", 4096),
            enable_pii_masking=os.environ.get("GE_PII_MASKING", "false").lower() == "true",
            max_telemetry_rows=_int_env("GE_MAX_TELEMETRY_ROWS", 10000),
        )

    def to_env_file(self, path=".env"):
        lines = [
            f"OLLAMA_HOST={self.ollama_host}",
            f"GE_MODEL={self.model_name}",
            f"GE_HUMOR={self.humor_level}",
            f"GE_HISTORY_THRESHOLD={self.history_threshold}",
            f"GE_ENABLE_RAG={str(self.enable_rag).lower()}",
            f"GE_CONTEXT_WINDOW={self.context_window}",
            f"GE_MAX_INPUT_LENGTH={self.max_input_length}",
            f"GE_PII_MASKING={str(self.enable_pii_masking).lower()}",
            f"GE_MAX_TELEMETRY_ROWS={self.max_telemetry_rows}",
        ]
        if self.auth_pin:
            lines.append(f"GE_AUTH_PIN={self.auth_pin}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    c = GEConfig.from_env()
    assert c.ollama_host == "http://localhost:11434"
    assert c.model_name == "gemma-4-e2b-it"
    assert c.humor_level == 5
    c2 = GEConfig(auth_pin="1234")
    assert c2.auth_pin == "1234"
    print("config OK")

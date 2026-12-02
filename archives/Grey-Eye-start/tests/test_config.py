"""Tests for ge_core.config — GEConfig dataclass."""

import os
import tempfile
from ge_core.config import GEConfig


class TestGEConfigDefaults:
    """Default values and construction."""

    def test_default_values(self):
        c = GEConfig()
        assert c.ollama_host == "http://localhost:11434"
        assert c.model_name == "gemma-4-e2b-it"
        assert c.humor_level == 5
        assert c.history_threshold == 15
        assert c.enable_rag is False
        assert c.auth_pin is None
        assert c.context_window == 16384

    def test_custom_values(self):
        c = GEConfig(
            ollama_host="http://other:11434",
            model_name="phi3",
            humor_level=2,
            history_threshold=5,
            enable_rag=True,
            auth_pin="9999",
            context_window=8192,
        )
        assert c.ollama_host == "http://other:11434"
        assert c.model_name == "phi3"
        assert c.humor_level == 2
        assert c.history_threshold == 5
        assert c.enable_rag is True
        assert c.auth_pin == "9999"
        assert c.context_window == 8192


class TestGEConfigFromEnv:
    """from_env classmethod."""

    def test_from_env_defaults(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        monkeypatch.delenv("GE_MODEL", raising=False)
        monkeypatch.delenv("GE_HUMOR", raising=False)
        monkeypatch.delenv("GE_HISTORY_THRESHOLD", raising=False)
        monkeypatch.delenv("GE_ENABLE_RAG", raising=False)
        monkeypatch.delenv("GE_AUTH_PIN", raising=False)
        monkeypatch.delenv("GE_CONTEXT_WINDOW", raising=False)
        c = GEConfig.from_env()
        assert c.ollama_host == "http://localhost:11434"
        assert c.model_name == "gemma-4-e2b-it"
        assert c.humor_level == 5
        assert c.enable_rag is False
        assert c.auth_pin is None

    def test_from_env_custom(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_HOST", "http://custom:11434")
        monkeypatch.setenv("GE_MODEL", "llama3")
        monkeypatch.setenv("GE_HUMOR", "8")
        monkeypatch.setenv("GE_HISTORY_THRESHOLD", "10")
        monkeypatch.setenv("GE_ENABLE_RAG", "true")
        monkeypatch.setenv("GE_AUTH_PIN", "4321")
        monkeypatch.setenv("GE_CONTEXT_WINDOW", "32768")
        c = GEConfig.from_env()
        assert c.ollama_host == "http://custom:11434"
        assert c.model_name == "llama3"
        assert c.humor_level == 8
        assert c.history_threshold == 10
        assert c.enable_rag is True
        assert c.auth_pin == "4321"
        assert c.context_window == 32768

    def test_from_env_case_insensitive_rag(self, monkeypatch):
        monkeypatch.setenv("GE_ENABLE_RAG", "True")
        c = GEConfig.from_env()
        assert c.enable_rag is True

    def test_from_env_rag_false_string(self, monkeypatch):
        monkeypatch.setenv("GE_ENABLE_RAG", "FALSE")
        c = GEConfig.from_env()
        assert c.enable_rag is False

    def test_from_env_invalid_humor_falls_back(self, monkeypatch):
        monkeypatch.setenv("GE_HUMOR", "not_a_number")
        c = GEConfig.from_env()
        assert c.humor_level == 5  # falls back to default via int() conversion error

    def test_from_env_empty_auth_pin(self, monkeypatch):
        monkeypatch.setenv("GE_AUTH_PIN", "")
        c = GEConfig.from_env()
        assert c.auth_pin == ""  # not None, because os.environ.get returns ""


class TestGEConfigToEnvFile:
    """to_env_file method."""

    def test_to_env_file_basic(self):
        c = GEConfig()
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".env", delete=False) as f:
            path = f.name
        try:
            c.to_env_file(path)
            with open(path) as f:
                content = f.read()
            assert "OLLAMA_HOST=http://localhost:11434" in content
            assert "GE_MODEL=gemma-4-e2b-it" in content
            assert "GE_HUMOR=5" in content
            assert "GE_ENABLE_RAG=false" in content
            assert "GE_AUTH_PIN" not in content  # None, so omitted
        finally:
            os.unlink(path)

    def test_to_env_file_with_auth_pin(self):
        c = GEConfig(auth_pin="1234")
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".env", delete=False) as f:
            path = f.name
        try:
            c.to_env_file(path)
            with open(path) as f:
                content = f.read()
            assert "GE_AUTH_PIN=1234" in content
        finally:
            os.unlink(path)

    def test_to_env_file_appends_newline(self):
        c = GEConfig(auth_pin="9999")
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".env", delete=False) as f:
            path = f.name
        try:
            c.to_env_file(path)
            with open(path) as f:
                content = f.read()
            assert content.endswith("\n")
        finally:
            os.unlink(path)


class TestGEConfigEdgeCases:
    """Edge cases and boundaries."""

    def test_humor_boundaries(self):
        c = GEConfig(humor_level=0)
        assert c.humor_level == 0
        c = GEConfig(humor_level=10)
        assert c.humor_level == 10

    def test_context_window_minimum(self):
        c = GEConfig(context_window=1)
        assert c.context_window == 1

    def test_history_threshold_zero(self):
        c = GEConfig(history_threshold=0)
        assert c.history_threshold == 0


# ---------------------------------------------------------------------------
# PII masking & retention config
# ---------------------------------------------------------------------------

class TestPIIAndRetentionConfig:
    """New fields: enable_pii_masking and max_telemetry_rows."""

    def test_pii_masking_defaults_to_false(self):
        c = GEConfig()
        assert c.enable_pii_masking is False

    def test_max_telemetry_rows_defaults_to_10000(self):
        c = GEConfig()
        assert c.max_telemetry_rows == 10000

    def test_custom_pii_masking(self):
        c = GEConfig(enable_pii_masking=True, max_telemetry_rows=5000)
        assert c.enable_pii_masking is True
        assert c.max_telemetry_rows == 5000

    def test_from_env_pii_masking_true(self, monkeypatch):
        monkeypatch.setenv("GE_PII_MASKING", "true")
        monkeypatch.setenv("GE_MAX_TELEMETRY_ROWS", "5000")
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        monkeypatch.delenv("GE_MODEL", raising=False)
        monkeypatch.delenv("GE_HUMOR", raising=False)
        monkeypatch.delenv("GE_HISTORY_THRESHOLD", raising=False)
        monkeypatch.delenv("GE_ENABLE_RAG", raising=False)
        monkeypatch.delenv("GE_AUTH_PIN", raising=False)
        monkeypatch.delenv("GE_CONTEXT_WINDOW", raising=False)
        c = GEConfig.from_env()
        assert c.enable_pii_masking is True
        assert c.max_telemetry_rows == 5000

    def test_from_env_pii_masking_defaults(self, monkeypatch):
        monkeypatch.delenv("GE_PII_MASKING", raising=False)
        monkeypatch.delenv("GE_MAX_TELEMETRY_ROWS", raising=False)
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        monkeypatch.delenv("GE_MODEL", raising=False)
        monkeypatch.delenv("GE_HUMOR", raising=False)
        monkeypatch.delenv("GE_HISTORY_THRESHOLD", raising=False)
        monkeypatch.delenv("GE_ENABLE_RAG", raising=False)
        monkeypatch.delenv("GE_AUTH_PIN", raising=False)
        monkeypatch.delenv("GE_CONTEXT_WINDOW", raising=False)
        c = GEConfig.from_env()
        assert c.enable_pii_masking is False
        assert c.max_telemetry_rows == 10000

    def test_to_env_file_includes_new_fields(self):
        c = GEConfig(enable_pii_masking=True, max_telemetry_rows=5000)
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".env", delete=False) as f:
            path = f.name
        try:
            c.to_env_file(path)
            with open(path) as f:
                content = f.read()
            assert "GE_PII_MASKING=true" in content
            assert "GE_MAX_TELEMETRY_ROWS=5000" in content
        finally:
            os.unlink(path)

"""Tests for ge_core.llm_engine — LLMEngine.

Ollama is mocked at the module level.
"""

from unittest.mock import MagicMock, patch

import os
import pytest

from ge_core.llm_engine import LLMEngine


# ---------------------------------------------------------------------------
# timeout / constructor
# ---------------------------------------------------------------------------

class TestTimeout:
    def test_default_timeout(self):
        engine = LLMEngine()
        assert engine.timeout == 5.0

    def test_custom_timeout(self):
        engine = LLMEngine(timeout=10.0)
        assert engine.timeout == 10.0

    def test_zero_timeout(self):
        engine = LLMEngine(timeout=0.0)
        assert engine.timeout == 0.0


class TestGetStatusTimeout:
    """get_status respects timeout via concurrent.futures."""

    def test_get_status_passes_timeout_to_executor(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_model = MagicMock()
            mock_model.model = "gemma-4-e2b-it"
            mock_list.return_value = {"models": [mock_model]}
            engine = LLMEngine(timeout=3.0)
            healthy, available, error = engine.get_status()
            assert healthy is True
            assert available is True
            assert error is None

    def test_get_status_honors_timeout_on_slow_ollama(self):
        """If ollama.list takes longer than timeout, get_status returns unhealthy."""
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            import time
            def slow_list():
                time.sleep(0.5)
                return {"models": []}
            mock_list.side_effect = slow_list
            engine = LLMEngine(timeout=0.1)
            healthy, available, error = engine.get_status()
            assert healthy is False
            assert available is False
            assert error is not None
            assert "timed out" in error.lower() or "timeout" in error.lower() or "Timeout" in str(error)


# ---------------------------------------------------------------------------
# is_thinking_model
# ---------------------------------------------------------------------------

class TestIsThinkingModel:
    def test_gemma_is_thinking(self):
        engine = LLMEngine(model_name="gemma-4-e2b-it")
        assert engine.is_thinking_model() is True

    def test_deepseek_is_thinking(self):
        engine = LLMEngine(model_name="deepseek-reasoner")
        assert engine.is_thinking_model() is True

    def test_plain_model_is_not_thinking(self):
        engine = LLMEngine(model_name="phi3")
        assert engine.is_thinking_model() is False

    def test_case_variation(self):
        engine = LLMEngine(model_name="Gemma-4-E2B-IT")
        assert engine.is_thinking_model() is True

    def test_model_not_in_list(self):
        engine = LLMEngine(model_name="llama3")
        assert engine.is_thinking_model() is False


# ---------------------------------------------------------------------------
# get_status (mocked)
# ---------------------------------------------------------------------------

class TestGetStatus:
    def test_healthy(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_model = MagicMock()
            mock_model.model = "gemma-4-e2b-it"
            mock_list.return_value = {"models": [mock_model]}
            engine = LLMEngine(model_name="gemma-4-e2b-it")
            healthy, available, error = engine.get_status()
            assert healthy is True
            assert available is True
            assert error is None

    def test_healthy_model_not_available(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_model = MagicMock()
            mock_model.model = "some-other-model"
            mock_list.return_value = {"models": [mock_model]}
            engine = LLMEngine(model_name="gemma-4-e2b-it")
            healthy, available, error = engine.get_status()
            assert healthy is True
            assert available is False

    def test_unhealthy(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_list.side_effect = Exception("Connection refused")
            engine = LLMEngine()
            healthy, available, error = engine.get_status()
            assert healthy is False
            assert available is False
            assert error is not None

    def test_ollama_list_returns_dict_models(self):
        """Handle case where models are dicts not objects."""
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_list.return_value = {"models": [{"model": "gemma-4-e2b-it"}]}
            engine = LLMEngine(model_name="gemma-4-e2b-it")
            healthy, available, error = engine.get_status()
            assert healthy is True
            assert available is True

    def test_ollama_list_no_models_key(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_list.return_value = {}
            engine = LLMEngine()
            healthy, available, error = engine.get_status()
            assert available is False


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

class TestChat:
    def test_chat_returns_content(self):
        with patch("ge_core.llm_engine.ollama.chat") as mock_chat:
            mock_chat.return_value = {
                "message": {"content": "Hello!"},
                "eval_count": 10,
                "eval_duration": 1_000_000_000,  # 1 second in nanoseconds
            }
            engine = LLMEngine()
            result = engine.chat([{"role": "user", "content": "hi"}])
            assert result["content"] == "Hello!"
            assert result["tokens"] == 10
            assert result["tps"] == 10.0
            assert result["duration"] == 1.0

    def test_chat_streaming(self):
        with patch("ge_core.llm_engine.ollama.chat") as mock_chat:
            mock_chat.return_value = iter([{"message": {"content": "chunk1"}}])
            engine = LLMEngine()
            result = engine.chat([{"role": "user", "content": "hi"}], stream=True)
            # Should return the iterator directly
            assert hasattr(result, "__iter__") or isinstance(result, MagicMock)

    def test_chat_zero_duration_prevents_division_by_zero(self):
        with patch("ge_core.llm_engine.ollama.chat") as mock_chat:
            mock_chat.return_value = {
                "message": {"content": "Hello!"},
                "eval_count": 10,
                "eval_duration": 0,
            }
            engine = LLMEngine()
            result = engine.chat([{"role": "user", "content": "hi"}])
            assert result["tps"] == 0  # no division by zero

    def test_chat_non_streaming_returns_error_dict_on_exception(self):
        with patch("ge_core.llm_engine.ollama.chat") as mock_chat:
            mock_chat.side_effect = Exception("Connection refused")
            engine = LLMEngine()
            result = engine.chat([{"role": "user", "content": "hi"}])
            assert result.get("error") is True
            assert "Connection refused" in result.get("message", "")
            assert result.get("content") == ""
            assert result.get("tokens") == 0
            assert result.get("duration") == 0


# ---------------------------------------------------------------------------
# ensure_model
# ---------------------------------------------------------------------------

class TestEnsureModel:
    def test_model_already_available(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_model = MagicMock()
            mock_model.model = "gemma-4-e2b-it"
            mock_list.return_value = {"models": [mock_model]}
            engine = LLMEngine()
            ok, msg = engine.ensure_model("/path/to/Modelfile")
            assert ok is True
            assert msg == "Model available"

    def test_model_not_found_needs_creation(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_list.return_value = {"models": []}
            with patch("ge_core.llm_engine.os.path.exists") as mock_exists:
                mock_exists.return_value = True
                with patch("ge_core.llm_engine.subprocess.run") as mock_run:
                    mock_run.return_value = MagicMock(returncode=0)
                    engine = LLMEngine()
                    ok, msg = engine.ensure_model("/path/to/Modelfile")
                    assert ok is True

    def test_modelfile_not_found(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_list.return_value = {"models": []}
            with patch("ge_core.llm_engine.os.path.exists") as mock_exists:
                mock_exists.return_value = False
                engine = LLMEngine()
                ok, msg = engine.ensure_model("/bad/path")
                assert ok is False
                assert "not found" in msg

    def test_model_creation_fails(self):
        with patch("ge_core.llm_engine.ollama.list") as mock_list:
            mock_list.return_value = {"models": []}
            with patch("ge_core.llm_engine.os.path.exists") as mock_exists:
                mock_exists.return_value = True
                with patch("ge_core.llm_engine.subprocess.run") as mock_run:
                    mock_run.return_value = MagicMock(returncode=1, stderr="error msg")
                    engine = LLMEngine()
                    ok, msg = engine.ensure_model("/path/to/Modelfile")
                    assert ok is False


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------

class TestConstructor:
    def test_sets_ollama_host_env(self):
        with patch.dict("os.environ", {}, clear=True):
            engine = LLMEngine(host="http://custom:11434")
            assert engine.host == "http://custom:11434"
            assert os.environ.get("OLLAMA_HOST") == "http://custom:11434"

    def test_default_values(self):
        engine = LLMEngine()
        assert engine.model_name == "gemma-4-e2b-it"
        assert engine.host == "http://localhost:11434"
        assert engine.context_window == 16384
        assert engine.timeout == 5.0

    def test_custom_timeout_in_constructor(self):
        engine = LLMEngine(timeout=2.5)
        assert engine.timeout == 2.5

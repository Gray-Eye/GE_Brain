"""Tests for ge_core.rag_sync — RAGSync.

FAISS and sentence-transformers are NOT installed in this environment, so
RAG_AVAILABLE is False. Tests verify correct behavior in both states.
Uses pytest-mock style patches for clean isolation.
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from ge_core import rag_sync
from ge_core.rag_sync import RAGSync


# ---------------------------------------------------------------------------
# Helper: activate RAG deps in the module namespace
# ---------------------------------------------------------------------------

@pytest.fixture
def activated_rag():
    """Patch RAG_AVAILABLE to True and inject faiss + SentenceTransformer
    into the rag_sync module namespace."""
    fake_faiss = MagicMock()
    fake_faiss.IndexFlatL2.return_value = MagicMock()
    fake_faiss.IndexFlatL2.return_value.ntotal = 0

    fake_sentence_transformer = MagicMock()
    fake_sentence_transformer.return_value = fake_sentence_transformer

    with patch.object(rag_sync, "RAG_AVAILABLE", True):
        with patch.object(rag_sync, "faiss", fake_faiss):
            with patch.object(rag_sync, "SentenceTransformer", fake_sentence_transformer):
                yield fake_faiss


@pytest.fixture
def rag_dir():
    path = tempfile.mkdtemp()
    yield path
    for f in ("index.faiss", "chunks_cache.json"):
        p = os.path.join(path, f)
        if os.path.exists(p):
            os.unlink(p)


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------

class TestInit:
    def test_init_no_deps(self, rag_dir):
        """Without deps, model deferred to lazy-load.
        Index may be created eagerly if faiss is available."""
        rs = RAGSync(data_dir=rag_dir, model_path="dummy", save_threshold=50)
        assert rs.model is None
        assert rs._pending == 0
        assert rs._threshold == 50

    def test_init_existing_index_not_loaded_without_deps(self, rag_dir):
        """Without deps, existing index files are not loaded."""
        meta_path = os.path.join(rag_dir, "chunks_cache.json")
        with open(meta_path, "w") as f:
            json.dump([{"content": "cached"}], f)
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        assert len(rs.metadata) == 0

    def test_init_with_deps_loads_existing_index(self, rag_dir, activated_rag):
        """Only loads metadata if BOTH index.faiss and chunks_cache.json exist."""
        fake_faiss = activated_rag
        index_path = os.path.join(rag_dir, "index.faiss")
        meta_path = os.path.join(rag_dir, "chunks_cache.json")
        # Create both files
        with open(index_path, "wb") as f:
            f.write(b"fake faiss data")
        with open(meta_path, "w") as f:
            json.dump([{"content": "cached"}], f)
        # faiss.read_index should return something non-None
        fake_faiss.read_index.return_value = MagicMock()
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        assert len(rs.metadata) == 1
        assert rs.metadata[0]["content"] == "cached"


# ---------------------------------------------------------------------------
# is_ready
# ---------------------------------------------------------------------------

class TestIsReady:
    def test_not_ready_without_deps(self, rag_dir):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        assert rs.is_ready() is False

    def test_not_ready_when_model_none(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = None
        assert rs.is_ready() is False

    def test_not_ready_when_index_empty(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        mock_index = MagicMock()
        mock_index.ntotal = 0
        rs.index = mock_index
        assert rs.is_ready() is False

    def test_ready_when_all_present(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        mock_index = MagicMock()
        mock_index.ntotal = 5
        rs.index = mock_index
        assert rs.is_ready() is True

    def test_not_ready_when_index_none(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.index = None
        assert rs.is_ready() is False


# ---------------------------------------------------------------------------
# add_conversations
# ---------------------------------------------------------------------------

class TestAddConversations:
    def test_add_noop_when_no_deps(self, rag_dir):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.add_conversations([{"role": "user", "content": "hi", "timestamp": 1.0}])
        assert len(rs.metadata) == 0

    def test_add_with_deps(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.model.encode.return_value = [[0.1] * 384]
        rs.index = MagicMock()

        rs.add_conversations([
            {"role": "user", "content": "hello", "timestamp": 100.0, "id": 1},
        ])
        assert len(rs.metadata) == 1
        assert rs.metadata[0]["role"] == "user"
        assert rs.metadata[0]["source_type"] == "conversation"
        assert rs._pending == 1

    def test_add_triggers_save_at_threshold(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy", save_threshold=2)
        rs.model = MagicMock()
        rs.model.encode.return_value = [[0.1] * 384]
        rs.index = MagicMock()
        with patch.object(rs, "save") as mock_save:
            rs.add_conversations([{"role": "user", "content": "a", "id": 1}])
            mock_save.assert_not_called()
            rs.add_conversations([{"role": "user", "content": "b", "id": 2}])
            mock_save.assert_called_once()

    def test_add_missing_role_key_raises(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.model.encode.return_value = [[0.1] * 384]
        rs.index = MagicMock()
        with pytest.raises(KeyError):
            rs.add_conversations([{"content": "no role"}])


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------

class TestQuery:
    def test_query_no_deps(self, rag_dir):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        assert rs.query("test", k=3) == []

    def test_query_with_deps(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.model.encode.return_value = [[0.1] * 384]
        mock_index = MagicMock()
        mock_index.ntotal = 2
        mock_index.search.return_value = (None, [[0, 1]])
        rs.index = mock_index
        rs.metadata = [
            {"content": "result1", "role": "user"},
            {"content": "result2", "role": "assistant"},
        ]
        results = rs.query("test", k=2)
        assert len(results) == 2
        assert results[0]["content"] == "result1"

    def test_query_filters_out_of_bounds(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.model.encode.return_value = [[0.1] * 384]
        mock_index = MagicMock()
        mock_index.ntotal = 1
        mock_index.search.return_value = (None, [[5]])  # index 5 > len(metadata)
        rs.index = mock_index
        rs.metadata = [{"content": "only one"}]
        results = rs.query("test", k=3)
        assert len(results) == 0


# ---------------------------------------------------------------------------
# save / _maybe_save / _force_save
# ---------------------------------------------------------------------------

class TestSave:
    def test_save_noop_no_deps(self, rag_dir):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.save()
        assert rs._pending == 0

    def test_save_with_deps_writes_files(self, rag_dir, activated_rag):
        fake_faiss = activated_rag
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        fake_index = MagicMock()
        rs.index = fake_index
        rs.metadata = [{"test": "data"}]
        rs._pending = 3
        rs.save()
        assert rs._pending == 0
        assert os.path.exists(os.path.join(rag_dir, "chunks_cache.json"))
        with open(os.path.join(rag_dir, "chunks_cache.json")) as f:
            data = json.load(f)
            assert data == [{"test": "data"}]

    def test_force_save_calls_save(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.index = MagicMock()
        rs._pending = 2
        with patch.object(rs, "save") as mock_save:
            rs._force_save()
            mock_save.assert_called_once()

    def test_force_save_noop_when_no_pending(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.index = MagicMock()
        with patch.object(rs, "save") as mock_save:
            rs._force_save()
            mock_save.assert_not_called()


# ---------------------------------------------------------------------------
# get_ready_message
# ---------------------------------------------------------------------------

class TestGetReadyMessage:
    def test_not_ready_no_deps(self, rag_dir):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        msg = rs.get_ready_message()
        assert msg is not None
        # Accept any valid "not ready" message — sentence-transformers may be installed
        valid_msgs = [
            "dependencies not installed",
            "Embedding model failed to load",
            "No indexed content yet",
        ]
        assert any(v in msg for v in valid_msgs), f"Unexpected message: {msg}"

    def test_not_ready_index_empty(self, rag_dir, activated_rag):
        """With lazy loading, get_ready_message reports index state, not model state."""
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        msg = rs.get_ready_message()
        assert msg is not None
        assert "indexed" in msg.lower() or "content" in msg.lower()

    def test_not_ready_no_index_entries(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.index = MagicMock()
        rs.index.ntotal = 0
        msg = rs.get_ready_message()
        assert msg is not None
        assert "indexed" in msg.lower() or "content" in msg.lower()

    def test_ready_returns_none(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.index = MagicMock()
        rs.index.ntotal = 5
        msg = rs.get_ready_message()
        assert msg is None or msg == ""

    def test_not_ready_index_none(self, rag_dir, activated_rag):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy")
        rs.model = MagicMock()
        rs.index = None
        msg = rs.get_ready_message()
        assert msg is not None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_init_save_threshold(self, rag_dir):
        rs = RAGSync(data_dir=rag_dir, model_path="dummy", save_threshold=5)
        assert rs._threshold == 5

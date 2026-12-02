import os
import json
import atexit
import time
import numpy as np

RAG_AVAILABLE = False
try:
    import faiss
    from sentence_transformers import SentenceTransformer
    RAG_AVAILABLE = True
except ImportError:
    pass


class RAGSync:
    def __init__(self, data_dir, model_path, save_threshold=50):
        self.index_path = os.path.join(data_dir, "index.faiss")
        self.meta_path = os.path.join(data_dir, "chunks_cache.json")
        self._model_path = model_path
        self.model = None
        self.index = None
        self.metadata = []
        self._pending = 0
        self._threshold = save_threshold
        if RAG_AVAILABLE:
            try:
                if os.path.exists(self.index_path):
                    self.index = faiss.read_index(self.index_path)
                    if os.path.exists(self.meta_path):
                        with open(self.meta_path) as f:
                            self.metadata = json.load(f)
                else:
                    self.index = faiss.IndexFlatL2(384)
                    self.metadata = []
            except Exception:
                self.index = None
            atexit.register(self._force_save)

    def _ensure_model(self):
        if self.model is None and RAG_AVAILABLE:
            try:
                self.model = SentenceTransformer(self._model_path)
            except Exception:
                self.model = None
        return self.model is not None

    def is_ready(self):
        return RAG_AVAILABLE and self.index is not None and self.index.ntotal > 0

    def get_ready_message(self):
        if not RAG_AVAILABLE:
            return "RAG dependencies not installed (sentence-transformers/faiss)"
        if self.index is None:
            return "Embedding index failed to load"
        if self.index.ntotal == 0:
            return "No indexed content yet"
        return None

    def add_conversations(self, messages):
        if not (RAG_AVAILABLE and self.index):
            return
        if not self._ensure_model():
            return
        texts = [f"{m['role'].upper()}: {m['content']}" for m in messages]
        embeddings = self.model.encode(texts)
        self.index.add(np.array(embeddings).astype("float32"))
        for m in messages:
            self.metadata.append({"timestamp": m.get("timestamp", time.time()), "role": m["role"], "content": m["content"], "id": m.get("id"), "source_type": "conversation"})
        self._pending += 1
        self._maybe_save()

    def query(self, text, k=3, embedding=None):
        if not self.is_ready():
            return []
        if embedding is None:
            if not self._ensure_model():
                return []
            emb = self.model.encode([text])
        else:
            emb = embedding
        _, indices = self.index.search(np.array(emb).astype("float32"), k)
        return [self.metadata[idx] for idx in indices[0] if 0 <= idx < len(self.metadata)]

    def _maybe_save(self):
        if self._pending >= self._threshold:
            self.save()

    def save(self):
        if not (RAG_AVAILABLE and self.index):
            return
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w") as f:
            json.dump(self.metadata, f)
        self._pending = 0

    def _force_save(self):
        if self._pending > 0:
            self.save()


if __name__ == "__main__":
    if RAG_AVAILABLE:
        print("RAG dependencies available, skipping runtime test (needs model files)")
    else:
        print("RAG not available (sentence-transformers/faiss not installed)")
    print("rag_sync OK")

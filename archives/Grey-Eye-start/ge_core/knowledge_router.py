"""Knowledge Router — selects the correct domain FAISS index for each query.

Architecture: Separate domain indexes (GRAI directive).
Each channel has its own index.faiss. The router classifies the query,
loads the appropriate RAGSync instance, and returns results.
"""

import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PARENT)

from ge_core.rag_sync import RAGSync
from ge_core.config import GEConfig

# Model path (shared across all channels)
_MODEL_PATH = os.path.join(_PARENT, "models", "all-MiniLM-L6-v2")

# Channel configuration: name → data directory
CHANNEL_DIRS = {
    "workspace_knowledge": os.path.join(_PARENT, "data", "workspace_knowledge"),
    "knowledge_artificial": os.path.join(_PARENT, "data", "knowledge_artificial"),
    "rag_docs": os.path.join(_PARENT, "data", "rag_docs"),
}

# Domain classification rules (from GE-knowledge-architecture-plan §6.4)
# strong=3pts, medium=2pts, weak=1pt
DOMAIN_KEYWORDS = {
    "workspace_knowledge": {
        "strong": [
            "decision", "architecture", "bug", "fix", "refactor",
            "task log", "compaction", "ponytail", "validation",
            "context window", "4096", "16384", "RAG", "FAISS",
            "pytest", "coverage", "test suite",
        ],
        "medium": [
            "project", "engineering", "session", "sprint",
            "milestone", "plan", "doc", "documentation",
            "memory", "database",
        ],
        "weak": ["what", "how", "why", "when", "explain"],
    },
    "knowledge_artificial": {
        "strong": [
            "opencode", "cloud sync", "session transcript",
            "transcript", "sync", "feeding",
        ],
        "medium": [
            "knowledge", "artificial", "import", "AI-fed",
        ],
    },
    "rag_docs": {
        "strong": [
            "book", "chapter", "article", "schema", "diagram",
            "reference", "read", "what does", "define",
            "document", "pdf", "upload",
        ],
        "medium": [
            "knowledge", "import", "file", "rag doc",
        ],
    },
}


class KnowledgeRouter:
    """Routes queries to the correct domain FAISS index."""

    def __init__(self):
        self._instances = {}
        self._config = GEConfig.from_env() if hasattr(GEConfig, 'from_env') else None
        # LLM fallback prompt (used when confidence < threshold)
        self._llm_prompt = (
            "Classify this question into one knowledge domain only.\n"
            "Domains:\n"
            "- workspace_knowledge: engineering, architecture, bugs, task logs, decisions\n"
            "- knowledge_artificial: AI-fed knowledge, session transcripts, sync data\n"
            "- rag_docs: reference books, schemas, articles, uploaded documents\n\n"
            'Question: "{question}"\n'
            "Respond with exactly one domain name: workspace_knowledge, knowledge_artificial, or rag_docs"
        )

    def _get_channel_path(self, channel):
        """Get filesystem path for a channel."""
        return CHANNEL_DIRS.get(channel)

    def _load_instance(self, channel):
        """Lazy-load a RAGSync instance for a channel."""
        if channel not in self._instances:
            channel_dir = self._get_channel_path(channel)
            if channel_dir and os.path.isdir(channel_dir):
                self._instances[channel] = RAGSync(
                    data_dir=channel_dir,
                    model_path=_MODEL_PATH,
                )
        return self._instances.get(channel)

    def classify(self, text):
        """Classify a question into a domain. Returns (channel, confidence)."""
        q_lower = text.lower()
        scores = {ch: 0 for ch in CHANNEL_DIRS}

        for domain, levels in DOMAIN_KEYWORDS.items():
            if domain not in scores:
                continue
            for strength, keywords in levels.items():
                weight = {"strong": 3, "medium": 2, "weak": 1}[strength]
                for kw in keywords:
                    if kw.lower() in q_lower:
                        scores[domain] += weight

        max_score = max(scores.values()) if scores else 0
        confidence = max_score / (max_score + 1) if max_score > 0 else 0

        # Find best domain
        if max_score > 0:
            best = max(scores, key=scores.get)
        else:
            best = "workspace_knowledge"  # default fallback
            confidence = 0.3

        return best, confidence

    def query(self, text, k=5, embedding=None):
        """Auto-route query to the best channel and return results."""
        channel, confidence = self.classify(text)
        instance = self._load_instance(channel)
        if instance and instance.is_ready():
            results = instance.query(text, k=k, embedding=embedding)
            return results, channel, confidence
        return [], channel, confidence

    def query_channel(self, text, channel, k=5, embedding=None):
        """Query a specific channel explicitly."""
        instance = self._load_instance(channel)
        if instance and instance.is_ready():
            return instance.query(text, k=k, embedding=embedding)
        return []

    def is_channel_ready(self, channel):
        """Check if a channel has an index loaded and non-empty."""
        instance = self._load_instance(channel)
        return instance is not None and instance.is_ready()

    def get_channel_stats(self):
        """Return stats for all channels."""
        stats = {}
        for ch in CHANNEL_DIRS:
            instance = self._load_instance(ch)
            stats[ch] = {
                "ready": instance.is_ready() if instance else False,
                "size": instance.index.ntotal if (instance and instance.index) else 0,
            }
        return stats

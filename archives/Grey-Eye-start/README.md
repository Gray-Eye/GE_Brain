# Grey Eye

A local AI assistant that runs on Ollama with RAG (Retrieval-Augmented Generation), memory, session management, and knowledge routing.

## Quick Start

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- An Ollama model (e.g., `gemma-4-e2b-it`, `llama3.2`, `mistral`)

### Setup

```batch
setup.bat
```

Or manually:

```bash
# Clone
git clone https://github.com/GuiRho/Grey-Eye-start.git
cd Grey-Eye-start

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure
copy .env.example .env  # Windows
cp .env.example .env    # Linux/Mac
# Edit .env to set your model preference

# Pull a model (example)
ollama pull gemma-4-e2b-it

# Run
python main.py
```

## Features

- **Conversational AI** — Powered by Ollama, works with any model
- **RAG (Retrieval-Augmented Generation)** — Semantic search over conversations and documents using FAISS + Sentence Transformers
- **Memory** — Tracks interactions, sessions, and performance metrics
- **Knowledge Routing** — Auto-classifies queries into workspace, artificial, or document knowledge domains
- **Session Summaries** — Auto-generates session summaries with topic and sentiment
- **Hardware Monitoring** — Tracks CPU, RAM, temperature during sessions
- **Graceful Degradation** — Falls back to offline/commands-only mode when Ollama is unavailable
- **Prompt Injection Protection** — Sanitizes input to block common injection patterns
- **PII Masking** — Opt-in masking of emails, API keys, bearer tokens (off by default)

## Configuration

Copy `.env.example` to `.env` and edit:

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `GE_MODEL` | Model name in Ollama | `gemma-4-e2b-it` |
| `GE_HUMOR` | Humor level (0-10) | `5` |
| `GE_HISTORY_THRESHOLD` | Summarization threshold | `5` |
| `GE_ENABLE_RAG` | Enable RAG | `true` |
| `GE_CONTEXT_WINDOW` | LLM context window | `4096` |
| `GE_PII_MASKING` | Enable PII masking | `false` |
| `GE_MAX_TELEMETRY_ROWS` | Telemetry retention | `10000` |

## Running Tests

```bash
pytest tests/
```

All 366 tests should pass.

## Architecture

| Module | Purpose |
|--------|---------|
| `ge_core/` | Core engine — session manager, LLM, RAG, router, config |
| `ge_utils/` | Utilities — streaming, aggregation, logging, vision |
| `tools/` | CLI tools — backup, DB inspect, memory management |
| `tests/` | Test suite (366 tests) |

## Brain Protection

Grey Eye never reads or writes its own brain database (`data/memory/ge_memory.db`). This database is session-generated and excluded from version control.

## License

MIT

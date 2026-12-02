import os, csv, json

class DocLoader:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load(self, path, pdf_mode="text"):
        if not os.path.exists(path):
            return []
        ext = os.path.splitext(path)[1].lower()
        meta = {"source": os.path.basename(path)}

        if ext in (".txt", ".md"):
            text = self._read_text(path)
        elif ext == ".csv":
            return self._read_csv(path, meta)
        elif ext == ".json":
            text = self._read_json(path)
        elif ext == ".pdf":
            text = self._read_pdf(path) if pdf_mode == "text" else self._read_vision(path)
        elif ext in (".png", ".jpg", ".jpeg"):
            text = self._read_vision(path)
        else:
            text = self._read_text(path)  # fallback: try as text

        if isinstance(text, str):
            if not text.strip():
                return []
            return self._chunk_for_format(text, meta, ext)
        return text

    def _chunk(self, text, meta, size=None, overlap=None):
        size = size or self.chunk_size
        overlap = overlap or self.chunk_overlap
        step = size - overlap
        if step <= 0:
            step = size
        return [
            {"content": text[i:i + size], "metadata": {**meta, "chunk": i // step}}
            for i in range(0, len(text), step)
        ]

    def _chunk_for_format(self, text, meta, ext):
        size, overlap = {
            ".txt": (512, 50),
            ".md": (512, 50),
            ".pdf": (1024, 200),
            ".json": (512, 50),
        }.get(ext, (self.chunk_size, self.chunk_overlap))
        return self._chunk(text, meta, size, overlap)

    def _read_text(self, path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()

    def _read_json(self, path):
        with open(path, encoding="utf-8") as f:
            return json.dumps(json.load(f), indent=2)

    def _read_csv(self, path, meta):
        with open(path, newline="", encoding="utf-8") as f:
            return [
                {"content": ", ".join(f"{k}: {v}" for k, v in row.items()),
                 "metadata": {**meta, "row": i}}
                for i, row in enumerate(csv.DictReader(f))
            ]

    def _read_pdf(self, path):
        import pypdf
        pages = pypdf.PdfReader(path).pages
        return "".join(p.extract_text() or "" for p in pages)

    def _read_vision(self, path):
        from ge_utils.vision_provider import VisionLoader
        return VisionLoader().transcribe_image(path)


if __name__ == "__main__":
    import tempfile
    dl = DocLoader(chunk_size=50, chunk_overlap=10)

    # Text file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Hello world. " * 20)
        tp = f.name
    chunks = dl.load(tp)
    assert len(chunks) > 1
    assert all("content" in c and "metadata" in c for c in chunks)
    os.unlink(tp)

    # CSV
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("name,age\nAlice,30\nBob,25\n")
        cp = f.name
    csv_chunks = dl.load(cp)
    assert len(csv_chunks) == 2
    assert "Alice" in csv_chunks[0]["content"]
    os.unlink(cp)

    # JSON
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write('{"key": "value", "nums": [1,2,3]}')
        jp = f.name
    json_chunks = dl.load(jp)
    assert len(json_chunks) >= 1
    assert "value" in json_chunks[0]["content"]
    os.unlink(jp)

    # Missing file
    assert dl.load("/nonexistent/file.txt") == []

    print("all doc_loader checks passed")

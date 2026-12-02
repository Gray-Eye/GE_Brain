"""Tests for ge_utils.doc_loader — DocLoader."""

import json
import os
import tempfile

import pytest

from unittest.mock import MagicMock, patch
from ge_utils.doc_loader import DocLoader


class TestDocLoaderText:
    """DocLoader loads .txt files correctly."""

    def test_load_text_file(self):
        dl = DocLoader(chunk_size=500, chunk_overlap=50)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello world. " * 30)
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) >= 1
            assert all("content" in c and "metadata" in c for c in chunks)
            assert chunks[0]["metadata"]["source"] == os.path.basename(path)
        finally:
            os.unlink(path)

    def test_load_empty_text_file(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            chunks = dl.load(path)
            assert chunks == []
        finally:
            os.unlink(path)

    def test_load_text_whitespace_only(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("   \n  \n  ")
            path = f.name
        try:
            chunks = dl.load(path)
            assert chunks == []
        finally:
            os.unlink(path)


class TestDocLoaderMarkdown:
    """DocLoader loads .md files correctly."""

    def test_load_markdown(self):
        dl = DocLoader(chunk_size=500, chunk_overlap=50)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("# Title\n\nSome *markdown* content.\n\n## Section 2\n\nMore text.")
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) >= 1
            assert "Title" in chunks[0]["content"]
        finally:
            os.unlink(path)


class TestDocLoaderCSV:
    """DocLoader loads .csv files correctly."""

    def test_load_csv(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("name,age,city\nAlice,30,NYC\nBob,25,LA\n")
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) == 2
            assert "Alice" in chunks[0]["content"]
            assert "Bob" in chunks[1]["content"]
            assert chunks[0]["metadata"]["row"] == 0
            assert chunks[1]["metadata"]["row"] == 1
            assert chunks[0]["metadata"]["source"] == os.path.basename(path)
        finally:
            os.unlink(path)

    def test_load_csv_single_row(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("name,age\nAlice,30\n")
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) == 1
        finally:
            os.unlink(path)

    def test_load_csv_empty(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("name,age\n")
            path = f.name
        try:
            chunks = dl.load(path)
            assert chunks == []  # header only, no data rows
        finally:
            os.unlink(path)

    def test_load_csv_with_extra_spaces(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("name, age, city\nAlice, 30, NYC\n")
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) == 1
            assert "Alice" in chunks[0]["content"]
        finally:
            os.unlink(path)


class TestDocLoaderJSON:
    """DocLoader loads .json files correctly."""

    def test_load_json_object(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"key": "value", "nums": [1, 2, 3]}, f)
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) >= 1
            assert "value" in chunks[0]["content"]
        finally:
            os.unlink(path)

    def test_load_json_array(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([{"id": 1}, {"id": 2}], f)
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) >= 1
        finally:
            os.unlink(path)

    def test_load_json_invalid_syntax(self):
        dl = DocLoader()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{invalid json}")
            path = f.name
        try:
            # Should raise JSONDecodeError
            with pytest.raises(json.JSONDecodeError):
                dl.load(path)
        finally:
            os.unlink(path)


class TestDocLoaderEdgeCases:
    """DocLoader edge cases: missing files, unknown extensions."""

    def test_load_missing_file(self):
        dl = DocLoader()
        chunks = dl.load("/nonexistent/file/path.txt")
        assert chunks == []

    def test_load_missing_file_unknown_ext(self):
        dl = DocLoader()
        chunks = dl.load("/nonexistent/file.xyz")
        assert chunks == []

    def test_load_unknown_extension_falls_back_to_text(self):
        dl = DocLoader(chunk_size=500, chunk_overlap=50)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            f.write("Some fallback text content.")
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) >= 1
            assert "fallback" in chunks[0]["content"]
        finally:
            os.unlink(path)


class TestDocLoaderChunking:
    """DocLoader chunk size and overlap behavior.

    NOTE: For known extensions (.txt, .md, etc.) the _chunk_for_format method
    overrides the constructor defaults with format-specific sizes. Use unknown
    extensions (.xyz) to test constructor defaults.
    """

    def test_chunk_size_respected_for_unknown_ext(self):
        """Unknown extensions use the constructor defaults."""
        dl = DocLoader(chunk_size=20, chunk_overlap=0)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            f.write("A" * 100)
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) == 5
            for c in chunks:
                assert len(c["content"]) <= 20
        finally:
            os.unlink(path)

    def test_txt_uses_512_chunk_size(self):
        """Known .txt files use format-specific chunk size of 512."""
        dl = DocLoader(chunk_size=50, chunk_overlap=10)
        # 512*3 = 1536 chars to produce >1 chunk
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("X" * 1200)
            path = f.name
        try:
            chunks = dl.load(path)
            # 1200 / (512 - 50) = 1200/462 = 2.59 -> 3 chunks
            assert len(chunks) >= 2
            assert all(len(c["content"]) <= 512 for c in chunks)
        finally:
            os.unlink(path)

    def test_overlap_not_exceeding_size_unknown_ext(self):
        """When overlap > size for unknown ext, step defaults to size."""
        dl = DocLoader(chunk_size=20, chunk_overlap=50)  # overlap > size
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            f.write("C" * 60)
            path = f.name
        try:
            chunks = dl.load(path)
            # step = max(20-50, 20) = 20, so 3 chunks
            assert len(chunks) == 3
        finally:
            os.unlink(path)

    def test_small_text_no_chunking(self):
        dl = DocLoader(chunk_size=1000, chunk_overlap=200)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Short text.")
            path = f.name
        try:
            chunks = dl.load(path)
            assert len(chunks) == 1
            assert chunks[0]["content"] == "Short text."
        finally:
            os.unlink(path)


class TestDocLoaderPdf:
    """DocLoader PDF handling (pypdf integration)."""

    def test_load_missing_pdf(self):
        dl = DocLoader()
        chunks = dl.load("/nonexistent/file.pdf")
        assert chunks == []

    def test_pdf_mode_unknown(self):
        """If pdf_mode is not 'text' but 'vision', and no vision file, should still handle."""
        dl = DocLoader()
        chunks = dl.load("/nonexistent/file.pdf", pdf_mode="vision")
        assert chunks == []

    def test_load_pdf_text_mode_with_pypdf(self):
        """PDF with pdf_mode='text' uses _read_pdf (pypdf)."""
        mock_pypdf = MagicMock()
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "PDF text content"
        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]
        mock_pypdf.PdfReader.return_value = mock_reader

        with patch.dict("sys.modules", {"pypdf": mock_pypdf}):
            dl = DocLoader()
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(b"dummy pdf content")
                path = f.name
            try:
                chunks = dl.load(path, pdf_mode="text")
                assert len(chunks) >= 1
                assert "PDF text content" in chunks[0]["content"]
            finally:
                os.unlink(path)

    def test_load_pdf_with_vision_mode(self):
        """PDF with pdf_mode='vision' calls VisionLoader."""
        with patch("ge_utils.vision_provider.VisionLoader.transcribe_image",
                   return_value="Vision transcribed text"):
            dl = DocLoader()
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(b"dummy")
                path = f.name
            try:
                chunks = dl.load(path, pdf_mode="vision")
                assert len(chunks) >= 1
                assert "Vision transcribed text" in chunks[0]["content"]
            finally:
                os.unlink(path)

    def test_load_png_image(self):
        """PNG file calls VisionLoader via _read_vision."""
        with patch("ge_utils.vision_provider.VisionLoader.transcribe_image",
                   return_value="PNG text extracted"):
            dl = DocLoader()
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                f.write(b"dummy png content")
                path = f.name
            try:
                chunks = dl.load(path)
                assert len(chunks) >= 1
                assert "PNG text extracted" in chunks[0]["content"]
            finally:
                os.unlink(path)

    def test_load_jpg_image(self):
        """JPG file calls VisionLoader via _read_vision."""
        with patch("ge_utils.vision_provider.VisionLoader.transcribe_image",
                   return_value="JPG text"):
            dl = DocLoader()
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                f.write(b"dummy jpg content")
                path = f.name
            try:
                chunks = dl.load(path)
                assert len(chunks) >= 1
                assert "JPG text" in chunks[0]["content"]
            finally:
                os.unlink(path)

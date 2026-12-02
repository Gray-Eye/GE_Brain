"""Tests for ge_utils.vision_provider — VisionLoader.

Ollama is mocked. No real image files needed.
"""

from unittest.mock import MagicMock, patch, mock_open

import pytest

from ge_utils.vision_provider import VisionLoader


class TestTranscribeImage:
    def test_missing_file_returns_empty(self):
        v = VisionLoader()
        result = v.transcribe_image("/nonexistent/image.png")
        assert result == ""

    def test_successful_transcribe(self):
        with patch("ge_utils.vision_provider.ollama.generate") as mock_gen:
            mock_gen.return_value = {"response": "Extracted text"}
            with patch("builtins.open", mock_open(read_data=b"fake_image_data")):
                with patch("os.path.exists", return_value=True):
                    v = VisionLoader()
                    result = v.transcribe_image("/fake/image.png")
                    assert result == "Extracted text"

    def test_custom_prompt(self):
        with patch("ge_utils.vision_provider.ollama.generate") as mock_gen:
            mock_gen.return_value = {"response": "Custom result"}
            with patch("builtins.open", mock_open(read_data=b"data")):
                with patch("os.path.exists", return_value=True):
                    v = VisionLoader()
                    result = v.transcribe_image("/fake/img.jpg", prompt="Describe this")
                    assert result == "Custom result"
                    # Check the prompt was passed
                    call_kwargs = mock_gen.call_args.kwargs
                    assert call_kwargs["prompt"] == "Describe this"

    def test_default_model(self):
        v = VisionLoader()
        assert v.model_name == "moondream"

    def test_custom_model(self):
        v = VisionLoader(model_name="llava")
        assert v.model_name == "llava"

    def test_ollama_error_returns_empty(self):
        with patch("ge_utils.vision_provider.ollama.generate") as mock_gen:
            mock_gen.side_effect = Exception("Ollama error")
            with patch("builtins.open", mock_open(read_data=b"data")):
                with patch("os.path.exists", return_value=True):
                    v = VisionLoader()
                    result = v.transcribe_image("/fake/image.png")
                    assert result == ""


class TestProcessPdfAsImages:
    def test_missing_pdf_returns_empty(self):
        v = VisionLoader()
        result = v.process_pdf_as_images("/nonexistent/file.pdf")
        assert result == ""

    def test_process_pdf_with_fitz(self):
        """Core PDF→image pipeline with fitz mocked."""
        mock_fitz = MagicMock()
        mock_page = MagicMock()
        mock_page.get_pixmap.return_value.tobytes.return_value = b"png_bytes"
        mock_doc = MagicMock()
        mock_doc.__iter__.return_value = iter([mock_page, mock_page])
        mock_fitz.open.return_value = mock_doc

        with patch.dict("sys.modules", {"fitz": mock_fitz}):
            with patch("ge_utils.vision_provider.ollama.generate") as mock_gen:
                mock_gen.return_value = {"response": "Extracted page text"}
                with patch("os.path.exists", return_value=True):
                    v = VisionLoader()
                    result = v.process_pdf_as_images("/fake/file.pdf")
                    assert "--- Page 1 ---" in result
                    assert "--- Page 2 ---" in result
                    assert "Extracted page text" in result

    def test_process_pdf_with_glm_ocr_model(self):
        """When model name contains 'glm-ocr', uses OCR prompt."""
        mock_fitz = MagicMock()
        mock_page = MagicMock()
        mock_page.get_pixmap.return_value.tobytes.return_value = b"png"
        mock_doc = MagicMock()
        mock_doc.__iter__.return_value = iter([mock_page])
        mock_fitz.open.return_value = mock_doc

        with patch.dict("sys.modules", {"fitz": mock_fitz}):
            with patch("ge_utils.vision_provider.ollama.generate") as mock_gen:
                mock_gen.return_value = {"response": "OCR text"}
                with patch("os.path.exists", return_value=True):
                    v = VisionLoader(model_name="glm-ocr-v1")
                    v.process_pdf_as_images("/fake/file.pdf")
                    # The prompt for glm-ocr should contain "OCR"
                    call_kwargs = mock_gen.call_args.kwargs
                    assert "OCR" in call_kwargs["prompt"]

    def test_process_pdf_ollama_error(self):
        """When ollama.generate raises, page shows [error]."""
        mock_fitz = MagicMock()
        mock_page = MagicMock()
        mock_page.get_pixmap.return_value.tobytes.return_value = b"png"
        mock_doc = MagicMock()
        mock_doc.__iter__.return_value = iter([mock_page])
        mock_fitz.open.return_value = mock_doc

        with patch.dict("sys.modules", {"fitz": mock_fitz}):
            with patch("ge_utils.vision_provider.ollama.generate") as mock_gen:
                mock_gen.side_effect = Exception("Ollama fail")
                with patch("os.path.exists", return_value=True):
                    v = VisionLoader()
                    result = v.process_pdf_as_images("/fake/file.pdf")
                    assert "[error]" in result
                    assert "--- Page 1 ---" in result

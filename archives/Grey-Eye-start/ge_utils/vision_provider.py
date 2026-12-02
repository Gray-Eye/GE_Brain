import os
import ollama


class VisionLoader:
    def __init__(self, model_name="moondream"):
        self.model_name = model_name

    def transcribe_image(self, image_path, prompt=None):
        if not os.path.exists(image_path):
            return ""
        prompt = prompt or "Transcribe all text in this image verbatim."
        try:
            with open(image_path, "rb") as f:
                data = f.read()
            resp = ollama.generate(model=self.model_name, prompt=prompt, images=[data])
            return resp.get("response", "")
        except Exception:
            return ""

    def process_pdf_as_images(self, pdf_path, prompt=None):
        if not os.path.exists(pdf_path):
            return ""
        import fitz
        doc = fitz.open(pdf_path)
        prompt = prompt or ("OCR the following page into markdown."
                            if "glm-ocr" in self.model_name
                            else "Describe this page. Transcribe all text verbatim.")
        out = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            try:
                resp = ollama.generate(model=self.model_name, prompt=prompt,
                                       images=[pix.tobytes("png")])
                text = resp.get("response", "")
                out.append(f"--- Page {i + 1} ---\n{text}")
            except Exception:
                out.append(f"--- Page {i + 1} ---\n[error]")
        return "\n".join(out)


if __name__ == "__main__":
    v = VisionLoader()
    assert v.transcribe_image("/nonexistent/image.png") == ""

    # Test process_pdf_as_images fails gracefully for missing PDF
    assert v.process_pdf_as_images("/nonexistent/file.pdf") == ""

    print("all vision checks passed")

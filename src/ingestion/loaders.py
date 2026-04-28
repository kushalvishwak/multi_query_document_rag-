from pathlib import Path
import re
import base64
import io
import os
import fitz  # PyMuPDF
from groq import Groq

# Tesseract as fallback
try:
    import pytesseract
    from PIL import Image as PILImage
    if os.name == 'nt':
        for _path in [
            r'C:\Users\16733\AppData\Local\Programs\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        ]:
            if os.path.exists(_path):
                pytesseract.pytesseract.tesseract_cmd = _path
                break
    HAS_TESSERACT = True
    print("✓ Tesseract available as fallback OCR")
except ImportError:
    HAS_TESSERACT = False
    print("✗ Tesseract not available")


class Document:
    """Simple document class compatible with LangChain"""
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class PDFLoaderService:
    def __init__(self):
        from src.config.settings import settings
        self.api_key = settings.groq_api_key or os.getenv('GROQ_API_KEY')
        self.vision_model = settings.groq_vision_model
        self.groq_client = Groq(api_key=self.api_key) if self.api_key else None
        if self.groq_client:
            print(f"✓ Groq Vision OCR ready (model={self.vision_model})")
        else:
            print("✗ Groq API key not found - will use Tesseract fallback")

    def load_pdf(self, pdf_path: str | Path):
        """Load PDF using Groq Vision OCR for each page"""
        documents = []
        pdf_path = Path(pdf_path)

        print(f"\n[Loader] Loading PDF: {pdf_path.name}")

        try:
            doc = fitz.open(str(pdf_path))
            print(f"[Loader] PDF has {len(doc)} pages")

            for page_num in range(len(doc)):
                page = doc[page_num]

                # First try direct text extraction (fast, works for text-based PDFs)
                text = page.get_text()
                ocr_engine = 'direct'

                if not text.strip():
                    print(f"[Loader] Page {page_num}: No direct text → using OCR")
                    # Render page as high-res image
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    img_bytes = pix.tobytes("png")

                    if self.groq_client:
                        text = self._ocr_with_groq_vision(img_bytes, page_num)
                        ocr_engine = 'groq_vision'

                    if not text.strip() and HAS_TESSERACT:
                        print(f"[Loader] Page {page_num}: Groq Vision failed → Tesseract fallback")
                        text = self._ocr_with_tesseract(img_bytes)
                        text = self._clean_text(text)
                        ocr_engine = 'tesseract'

                print(f"[Loader] Page {page_num}: {len(text)} chars (engine={ocr_engine})")

                documents.append(Document(
                    page_content=text,
                    metadata={
                        'source': str(pdf_path),
                        'source_file': pdf_path.name,
                        'page': page_num,
                        'file_type': 'pdf',
                        'ocr_engine': ocr_engine,
                    }
                ))

            doc.close()
            total_chars = sum(len(d.page_content) for d in documents)
            print(f"[Loader] ✓ Done: {len(documents)} pages, {total_chars} total chars")

        except Exception as e:
            raise ValueError(f"Failed to load PDF {pdf_path}: {str(e)}")

        return documents

    def _ocr_with_groq_vision(self, img_bytes: bytes, page_num: int) -> str:
        """Use Groq Vision LLM to extract text from a page image"""
        try:
            print(f"[Loader]   → Groq Vision extracting text from page {page_num}...")
            img_b64 = base64.standard_b64encode(img_bytes).decode('utf-8')

            response = self.groq_client.chat.completions.create(
                model=self.vision_model,
                messages=[{
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image_url',
                            'image_url': {
                                'url': f'data:image/png;base64,{img_b64}'
                            }
                        },
                        {
                            'type': 'text',
                            'text': (
                                'Extract ALL text from this document page exactly as it appears. '
                                'Include EVERYTHING: letterheads, headers, footers, addresses, logos text, '
                                'watermarks, section headings, bullet points, tables, and body text. '
                                'Preserve the original structure and order from top to bottom. '
                                'Do not summarize, skip, or add anything. Output only the extracted text.'
                            )
                        }
                    ]
                }],
                max_tokens=4096,
            )
            text = response.choices[0].message.content.strip()
            print(f"[Loader]   → Groq Vision extracted {len(text)} chars")
            return text
        except Exception as e:
            print(f"[Loader]   → Groq Vision error: {e}")
            return ""

    def _ocr_with_tesseract(self, img_bytes: bytes) -> str:
        """Fallback: use Tesseract OCR"""
        try:
            img = PILImage.open(io.BytesIO(img_bytes))
            return pytesseract.image_to_string(img)
        except Exception as e:
            print(f"[Loader]   → Tesseract error: {e}")
            return ""

    def _clean_text(self, text: str) -> str:
        """Clean noisy Tesseract OCR output"""
        text = text.replace('\f', '\n').replace('\r', '\n')
        text = re.sub(r'[^\x20-\x7E\n\t]', ' ', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        lines = [l for l in text.split('\n') if len(l.strip()) > 2 or l.strip() == '']
        return '\n'.join(lines).strip()

    def load_directory(self, pdf_directory: str | Path):
        all_documents = []
        pdf_files = list(Path(pdf_directory).glob('**/*.pdf'))
        for pdf_file in pdf_files:
            docs = self.load_pdf(pdf_file)
            all_documents.extend(docs)
        return all_documents

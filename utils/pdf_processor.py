import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import io


class PDFProcessor:
    @staticmethod
    def extract_text_with_ocr(pdf_path):
        """Extract text from PDF using OCR"""
        doc = fitz.open(pdf_path)
        text = ""

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix = page.get_pixmap()

            # Convert to PIL Image
            img_data = pix.tobytes("ppm")
            img = Image.open(io.BytesIO(img_data))

            # Perform OCR
            text += pytesseract.image_to_string(img)

        return text

    @staticmethod
    def extract_direct_text(pdf_path):
        """Extract text directly from PDF if it contains text layers"""
        doc = fitz.open(pdf_path)
        text = ""

        for page in doc:
            text += page.get_text()

        return text
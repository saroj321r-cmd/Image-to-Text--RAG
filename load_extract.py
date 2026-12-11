import fitz
import pytesseract
from PIL import Image
from io import BytesIO
from config import PDF_PATH

def extract_pdf(pdf_path=PDF_PATH, dpi=220):
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}\n"
            "Put your scanned/image PDF inside data/ and update PDF_PATH in .env."
        )
    doc = fitz.open(pdf_path)
    pages = []
    print(f"PDF: {pdf_path.name} | Total pages: {len(doc)}")
    for page_no, page in enumerate(doc, start=1):
        native_text = page.get_text("text").strip()
        # Image-first workflow: OCR scanned pages; use native text if already text-based.
        if len(native_text) >= 40:
            text, method = native_text, "native text"
        else:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            image = Image.open(BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(image, config="--psm 6")
            method = "OCR"
        pages.append({"page": page_no, "text": text, "method": method})
        print(f"  Page {page_no:>2}: {method:<11} | {len(text):>5} characters")
    doc.close()
    return pages

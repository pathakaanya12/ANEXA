import os
import shutil
import pdfplumber
import pytesseract

from pdf2image import convert_from_bytes

# Configure Tesseract path on Windows if not already in PATH
if os.name == 'nt':
    if not shutil.which("tesseract"):
        standard_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Tesseract-OCR\tesseract.exe")
        ]
        for path in standard_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break


def extract_text_from_pdf(pdf_file):

    text = ""

    # TRY NORMAL PDF EXTRACTION
    try:

        with pdfplumber.open(pdf_file) as pdf:

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + "\n"

    except Exception as e:

        print("PDF Text Extraction Error:", e)


    # OCR FALLBACK
    if text.strip() == "":

        try:

            pdf_file.seek(0)

            images = convert_from_bytes(
                pdf_file.read()
            )

            for image in images:

                ocr_text = pytesseract.image_to_string(image)

                text += ocr_text + "\n"

        except Exception as e:

            text = f"OCR Extraction Failed: {str(e)}"


    return text
"""Extract text from uploaded images using OCR (pytesseract)."""

import os
import shutil
from PIL import Image
import pytesseract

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


def extract_text_from_image(image_file):
    """Extract text from an uploaded image file using Tesseract OCR.

    Args:
        image_file: A file-like object (e.g. Streamlit UploadedFile) containing
                    an image in a format supported by PIL (JPEG, PNG, BMP, GIF, etc.).

    Returns:
        Extracted text as a string, or an error message if OCR fails.
    """
    try:
        image = Image.open(image_file)

        # Convert to RGB if necessary (e.g. RGBA PNGs, palette images)
        if image.mode not in ("L", "RGB"):
            image = image.convert("RGB")

        text = pytesseract.image_to_string(image)

        return text.strip()

    except Exception as e:
        return f"Image OCR failed: {str(e)}"

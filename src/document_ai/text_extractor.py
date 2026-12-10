
from pathlib import Path
from io import BytesIO
import os


def _get_ocr_config():
    """Return the Tesseract configuration and tessdata directory."""

    tessdata_dir = Path(
        os.environ.get(
            "VERICLAIM_TESSDATA_DIR",
            str(
                Path.home()
                / "AppData"
                / "Local"
                / "Tesseract-OCR"
                / "tessdata"
            )
        )
    )

    if not tessdata_dir.is_dir():
        raise FileNotFoundError(
            f"Tesseract tessdata directory not found: {tessdata_dir}"
        )

    required_languages = ["eng", "fra"]

    missing_languages = [
        lang for lang in required_languages
        if not (tessdata_dir / f"{lang}.traineddata").is_file()
    ]

    if missing_languages:
        raise FileNotFoundError(
            f"Missing Tesseract language files: {missing_languages}"
        )

    # Do not add quotes here: pytesseract passes this configuration
    # to Tesseract as command-line arguments.
    return f'--tessdata-dir {tessdata_dir}'


def _run_ocr(image, languages="fra+eng"):
    """Extract text from a PIL image using Tesseract."""

    import pytesseract

    config = _get_ocr_config()

    try:
        return pytesseract.image_to_string(
            image,
            lang=languages,
            config=config
        )

    except Exception as error:
        raise RuntimeError(f"OCR failed: {error}") from error


def _extract_image_text(path):
    """Extract text from PNG, JPG, JPEG or WEBP images."""

    from PIL import Image

    with Image.open(path) as image:
        return _run_ocr(image)


def _extract_pdf_text(path):
    """
    Extract selectable PDF text using PyMuPDF.
    If no selectable text is found, apply Tesseract OCR page by page.
    """

    import pymupdf

    with pymupdf.open(path) as document:

        # First attempt: native PDF text extraction.
        pages_text = [
            page.get_text("text").strip()
            for page in document
        ]

        text = "\n".join(
            page_text for page_text in pages_text if page_text
        )

        if text.strip():
            return text, "pymupdf"

        # Second attempt: OCR for scanned PDFs.
        from PIL import Image

        ocr_pages = []

        for page in document:
            pixmap = page.get_pixmap(dpi=200)
            image_bytes = pixmap.tobytes("png")

            with Image.open(BytesIO(image_bytes)) as image:
                page_text = _run_ocr(image)

            ocr_pages.append(page_text)

        return "\n".join(ocr_pages), "tesseract"


def extract_text(file_path: str) -> dict:
    """
    Extract text from TXT, Markdown, PDF and image documents.

    Supported formats:
    - TXT / MD: direct extraction
    - PDF: PyMuPDF, then Tesseract OCR if scanned
    - PNG / JPG / JPEG / WEBP: Tesseract OCR
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        return {
            "status": "error",
            "message": f"File not found: {file_path}"
        }

    extension = path.suffix.lower()
    extraction_method = "direct"

    # TXT and Markdown.
    if extension in {".txt", ".md"}:
        try:
            text = path.read_text(encoding="utf-8")

        except UnicodeDecodeError:
            return {
                "status": "error",
                "message": "Unable to decode file using UTF-8."
            }

    # PDF documents.
    elif extension == ".pdf":
        try:
            text, extraction_method = _extract_pdf_text(path)

        except ImportError as error:
            return {
                "status": "error",
                "message": f"Missing dependency: {error}"
            }

        except Exception as error:
            return {
                "status": "error",
                "message": f"PDF extraction failed: {error}"
            }

        if not text.strip():
            return {
                "status": "error",
                "message": (
                    "No text could be extracted from PDF, "
                    "even with OCR."
                )
            }

    # Image documents.
    elif extension in {".png", ".jpg", ".jpeg", ".webp"}:
        try:
            text = _extract_image_text(path)
            extraction_method = "tesseract"

        except ImportError as error:
            return {
                "status": "error",
                "message": f"Missing dependency: {error}"
            }

        except Exception as error:
            return {
                "status": "error",
                "message": f"Image OCR failed: {error}"
            }

        if not text.strip():
            return {
                "status": "error",
                "message": "No text detected in image."
            }

    else:
        return {
            "status": "error",
            "message": f"Unsupported text format: {extension}"
        }

    return {
        "status": "success",
        "file_name": path.name,
        "content": text,
        "extraction_method": extraction_method
    }


if __name__ == "__main__":

    result = extract_text(
        "data/sample-claim/repair-estimate.pdf"
    )

    print(result)

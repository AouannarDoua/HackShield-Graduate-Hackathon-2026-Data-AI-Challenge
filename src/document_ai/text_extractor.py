
from pathlib import Path


def extract_text(file_path: str) -> dict:
    """Extract text from TXT, Markdown and PDF documents."""

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        return {
            "status": "error",
            "message": f"File not found: {file_path}"
        }

    extension = path.suffix.lower()

    if extension in {".txt", ".md"}:
        try:
            text = path.read_text(encoding="utf-8")

        except UnicodeDecodeError:
            return {
                "status": "error",
                "message": "Unable to decode file using UTF-8."
            }

    elif extension == ".pdf":
        try:
            import pymupdf

            with pymupdf.open(path) as document:
                text = "\n".join(
                    page.get_text("text")
                    for page in document
                )

        except ImportError:
            return {
                "status": "error",
                "message": "PyMuPDF is not installed. Run: python -m pip install pymupdf"
            }

        except Exception as error:
            return {
                "status": "error",
                "message": f"PDF extraction failed: {error}"
            }

        if not text.strip():
            return {
                "status": "error",
                "message": "No selectable text found in PDF. OCR may be required."
            }

    else:
        return {
            "status": "error",
            "message": f"Unsupported text format: {extension}"
        }

    return {
        "status": "success",
        "file_name": path.name,
        "content": text
    }


if __name__ == "__main__":
    result = extract_text(
        "data/sample-claim/repair-estimate.pdf"
    )

    print(result)

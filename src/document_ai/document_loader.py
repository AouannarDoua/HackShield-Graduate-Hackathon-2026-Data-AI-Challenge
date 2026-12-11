
from pathlib import Path


# Supported document formats
SUPPORTED_FORMATS = {
    ".json": "json",
    ".txt": "text",
    ".md": "markdown",
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".svg": "image",
    ".webp": "image",
    ".wav": "audio",
    ".mp3": "audio",
    ".m4a": "audio",
    ".flac": "audio",
    ".ogg": "audio"
}


# Processing route for each document type
PROCESSING_ROUTES = {
    "json": "json_extraction",
    "text": "text_extraction",
    "markdown": "text_extraction",
    "pdf": "pdf_processing",
    "image": "image_processing",
    "audio": "audio_processing"
}


def identify_document(file_path: str) -> dict:
    """
    Identify a document format and determine its processing route.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "error",
            "message": f"File not found: {file_path}"
        }

    if not path.is_file():
        return {
            "status": "error",
            "message": f"Not a file: {file_path}"
        }

    extension = path.suffix.lower()
    file_type = SUPPORTED_FORMATS.get(extension)

    if file_type is None:
        return {
            "status": "error",
            "message": f"Unsupported file format: {extension}"
        }

    return {
        "status": "ready",
        "file_name": path.name,
        "file_path": str(path),
        "extension": extension,
        "file_type": file_type,
        "processing_route": PROCESSING_ROUTES[file_type]
    }


if __name__ == "__main__":

    test_files = [
        "data/sample-claim/claim.json",
        "data/sample-claim/repair-estimate.pdf",
        "data/sample-claim/damage-left-side.svg",
        "data/sample-claim/damage-front-bumper.svg"
    ]

    for file_path in test_files:

        result = identify_document(file_path)

        print(f"\nFile: {file_path}")
        print(result)

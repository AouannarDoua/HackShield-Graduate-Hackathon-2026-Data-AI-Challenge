
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from src.document_ai import text_extractor


def test_image_ocr(tmp_path, monkeypatch):
    """Image files should be processed through the OCR function."""

    image_path = tmp_path / "test.png"
    Image.new("RGB", (400, 200), "white").save(image_path)

    monkeypatch.setattr(
        text_extractor,
        "_run_ocr",
        lambda image: "Reference: OCR-TEST-001"
    )

    result = text_extractor.extract_text(str(image_path))

    assert result["status"] == "success"
    assert result["extraction_method"] == "tesseract"
    assert "OCR-TEST-001" in result["content"]


def test_scanned_pdf_uses_ocr(tmp_path, monkeypatch):
    """PDFs without selectable text should use OCR."""

    pdf_path = tmp_path / "scanned.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    monkeypatch.setattr(
        text_extractor,
        "_run_ocr",
        lambda image: "Scanned document content"
    )

    result = text_extractor.extract_text(str(pdf_path))

    assert result["status"] == "success"
    assert result["extraction_method"] == "tesseract"
    assert result["content"] == "Scanned document content"


def test_digital_pdf_uses_pymupdf(tmp_path):
    """PDFs with selectable text should not trigger OCR."""

    pdf_path = tmp_path / "digital.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 50), "Digital PDF test")
    document.save(pdf_path)
    document.close()

    result = text_extractor.extract_text(str(pdf_path))

    assert result["status"] == "success"
    assert result["extraction_method"] == "pymupdf"
    assert "Digital PDF test" in result["content"]


def test_missing_file_returns_error(tmp_path):
    """Missing files should return a structured error."""

    missing_path = tmp_path / "missing.png"

    result = text_extractor.extract_text(str(missing_path))

    assert result["status"] == "error"
    assert "File not found" in result["message"]

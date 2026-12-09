"""Run from repo root: python -m pytest -q tests/test_document_provenance.py"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "document_ai"))
from consistency_checker import build_test_evidence, check_consistency
from claim_pipeline import build_schema_compliant_evidence


def _claim(attachment):
    return {"claim_id": "CLM-TEST", "incident": {"type": "collision", "date": "2026-11-17"},
            "estimated_amount_eur": 1850, "attachments": [attachment]}


def _fake_extraction(monkeypatch, text_by_suffix):
    import consistency_checker
    monkeypatch.setattr(consistency_checker, "extract_text", lambda path: {
        "status": "success", "content": text_by_suffix[Path(path).suffix]
    })
    monkeypatch.setattr(consistency_checker, "extract_information", lambda text: {
        "total_amount_eur": 1850, "document_date": "2026-11-18"
    })


def test_matching_pdf_conversion_preserves_provenance(tmp_path, monkeypatch):
    (tmp_path / "estimate.txt").write_text("Amount 1850\nDate 2026-11-18", encoding="utf-8")
    (tmp_path / "estimate.pdf").write_bytes(b"mock pdf: extraction is monkeypatched")
    _fake_extraction(monkeypatch, {".txt": "Amount 1850\nDate 2026-11-18",
                                   ".pdf": "Amount 1850 Date 2026-11-18"})
    import claim_pipeline
    monkeypatch.setattr(claim_pipeline, "ROOT", tmp_path)
    result = build_test_evidence(_claim("estimate.txt"), tmp_path)
    evidences = build_schema_compliant_evidence(result["evidences"], result["attachment_report"], 0)
    docs = [e for e in evidences if e["source_type"] == "pdf"]
    assert len(docs) == 2
    assert all(e["attributes"]["original_attachment"] == "estimate.txt" for e in docs)
    assert all(e["attributes"]["conversion_verified"] is True for e in docs)
    assert not result["attachment_report"]["processing_errors"]


def test_mismatched_conversion_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "estimate.txt").write_text("1850", encoding="utf-8")
    (tmp_path / "estimate.pdf").write_bytes(b"mock")
    _fake_extraction(monkeypatch, {".txt": "1850", ".pdf": "9800"})
    result = build_test_evidence(_claim("estimate.txt"), tmp_path)
    assert not any(e["evidence_id"].startswith("ev-document-") for e in result["evidences"])
    assert result["attachment_report"]["processing_errors"]
    assert result["attachment_report"]["missing_required_documents"] == ["repair_estimate"]


def test_missing_conversion_is_not_faked(tmp_path, monkeypatch):
    (tmp_path / "estimate.txt").write_text("1850", encoding="utf-8")
    _fake_extraction(monkeypatch, {".txt": "1850"})
    result = build_test_evidence(_claim("estimate.txt"), tmp_path)
    assert not any(e["evidence_id"].startswith("ev-document-") for e in result["evidences"])
    assert result["attachment_report"]["missing_required_documents"] == ["repair_estimate"]


def test_multiple_document_values_are_not_overwritten():
    store = {"evidences": [
        {"evidence_id": "ev-form-amount", "attributes": {"field": "estimated_amount_eur", "value": 1850}},
        {"evidence_id": "ev-document-one", "attributes": {"field": "total_amount_eur", "value": 1850}},
        {"evidence_id": "ev-document-two", "attributes": {"field": "total_amount_eur", "value": 9800}},
        {"evidence_id": "ev-form-date", "attributes": {"field": "incident_date", "value": "2026-11-17"}},
        {"evidence_id": "ev-document-date", "attributes": {"field": "document_date", "value": "2026-11-18"}},
    ]}
    result = check_consistency(store)
    assert result["status"] == "inconsistent"
    assert any("ev-document-two" in issue for issue in result["issues"])

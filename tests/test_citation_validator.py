import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_AI_DIR = ROOT / "src" / "document_ai"

# The application modules live in src/document_ai, not in the repository root.
# Add that directory so pytest can import the modules when run from the repo root.
sys.path.insert(0, str(DOCUMENT_AI_DIR))

from citation_validator import validate_citations  # noqa: E402
from contract_rag import build_contract_evidence, load_clauses  # noqa: E402


CONTRACT_TEXT = """# Synthetic Auto Policy

## Clause C-01 - Collision damage

Collision damage is covered when the incident occurs between the policy effective dates and the reported damage is consistent with the declared event.

## Clause C-02 - Mechanical failure

Mechanical failure without an insured collision is excluded from `collision_damage` coverage.

## Clause C-03 - Evidence requirement

The claimant must provide a description of the incident and reasonable evidence of the damage. Missing evidence does not prove fraud; it requires human review.

## Clause C-04 - Fraud review

Material contradictions between the declared date, the damage description, the repair estimate and available history require a fraud review. A fraud signal is not, by itself, proof of fraud.

## Clause C-05 - Deductible

When a covered claim is accepted, the deductible stated in the policy is subtracted from the eligible repair amount.
"""


@pytest.fixture
def contract_path(tmp_path):
    path = tmp_path / "auto-policy-synthetic.md"
    path.write_text(CONTRACT_TEXT, encoding="utf-8")
    return path


@pytest.fixture
def evidence_store(contract_path):
    clauses = load_clauses(contract_path)
    contract_evidence = build_contract_evidence(clauses, contract_path)
    return {
        "claim_id": "CLM-TEST-001",
        "domain": "auto",
        "evidences": [
            {
                "evidence_id": "ev-form-incident-date",
                "source_type": "form",
                "source_ref": "claims.json#/incident/date",
                "claim": "Incident date: 2026-11-10",
                "confidence": 1.0,
                "attributes": {"field": "incident_date"},
            },
            *contract_evidence,
        ],
        "fraud": {"score": 0.1, "signals": []},
        "consistency": {"status": "consistent", "issues": []},
    }


def test_valid_form_and_clause_citations_pass_all_levels(evidence_store, contract_path):
    result = validate_citations(
        evidence_store,
        ["ev-form-incident-date", "C-01", "C-05"],
        str(contract_path),
    )

    assert result["valid"] is True
    assert result["errors"] == []
    assert result["checked_evidence_ids"] == ["ev-form-incident-date"]
    assert result["checked_clause_ids"] == ["C-01", "C-05"]
    assert all(level["passed"] for level in result["levels"].values())


def test_nonexistent_evidence_and_clause_are_rejected(evidence_store, contract_path):
    result = validate_citations(
        evidence_store,
        ["ev-not-present", "C-99"],
        str(contract_path),
    )

    assert result["valid"] is False
    assert any("Evidence ID does not exist" in error for error in result["errors"])
    assert any("Contract clause does not exist" in error for error in result["errors"])
    assert result["levels"]["reference_integrity"]["passed"] is False


def test_clause_without_retrieved_contract_evidence_is_rejected(contract_path):
    empty_store = {"evidences": []}
    result = validate_citations(empty_store, ["C-01"], str(contract_path))

    assert result["valid"] is False
    assert any("is missing from the EvidenceStore" in error for error in result["errors"])
    assert result["levels"]["provenance_integrity"]["passed"] is False


def test_tampered_clause_text_is_rejected(evidence_store, contract_path):
    contract_item = next(
        item for item in evidence_store["evidences"]
        if item["evidence_id"] == "ev-contract-c-01"
    )
    contract_item["claim"] = "C-01 - Collision damage: This claim is always covered."

    result = validate_citations(evidence_store, ["C-01"], str(contract_path))

    assert result["valid"] is False
    assert any("does not match the canonical text" in error for error in result["errors"])
    assert result["levels"]["content_integrity"]["passed"] is False


def test_wrong_clause_metadata_is_rejected(evidence_store, contract_path):
    contract_item = next(
        item for item in evidence_store["evidences"]
        if item["evidence_id"] == "ev-contract-c-01"
    )
    contract_item["attributes"]["clause_id"] = "C-02"

    result = validate_citations(evidence_store, ["C-01"], str(contract_path))

    assert result["valid"] is False
    assert any("mismatched clause_id metadata" in error for error in result["errors"])


def test_wrong_source_reference_is_rejected(evidence_store, contract_path):
    contract_item = next(
        item for item in evidence_store["evidences"]
        if item["evidence_id"] == "ev-contract-c-01"
    )
    contract_item["source_ref"] = "another-contract.md#C-01"

    result = validate_citations(evidence_store, ["C-01"], str(contract_path))

    assert result["valid"] is False
    assert any("source_ref" in error for error in result["errors"])


def test_duplicate_citations_are_rejected(evidence_store, contract_path):
    result = validate_citations(
        evidence_store,
        ["C-01", "C-01"],
        str(contract_path),
    )

    assert result["valid"] is False
    assert any("Duplicate citation" in error for error in result["errors"])


def test_cited_record_with_invalid_confidence_is_rejected(evidence_store, contract_path):
    form_item = next(
        item for item in evidence_store["evidences"]
        if item["evidence_id"] == "ev-form-incident-date"
    )
    form_item["confidence"] = 1.5

    result = validate_citations(
        evidence_store,
        ["ev-form-incident-date"],
        str(contract_path),
    )

    assert result["valid"] is False
    assert any("invalid confidence" in error for error in result["errors"])
    assert result["levels"]["content_integrity"]["passed"] is False


def test_unknown_citation_format_is_rejected(evidence_store, contract_path):
    result = validate_citations(evidence_store, ["clause-01"], str(contract_path))

    assert result["valid"] is False
    assert any("Unknown citation format" in error for error in result["errors"])


def test_direct_contract_evidence_id_is_validated(evidence_store, contract_path):
    result = validate_citations(
        evidence_store,
        ["ev-contract-c-03"],
        str(contract_path),
    )

    assert result["valid"] is True
    assert result["checked_evidence_ids"] == ["ev-contract-c-03"]
    assert all(level["passed"] for level in result["levels"].values())


def test_empty_citation_list_is_rejected(evidence_store, contract_path):
    result = validate_citations(evidence_store, [], str(contract_path))

    assert result["valid"] is False
    assert any("At least one citation is required" in error for error in result["errors"])


def test_unhashable_source_type_is_rejected_safely(evidence_store, contract_path):
    form_item = next(
        item for item in evidence_store["evidences"]
        if item["evidence_id"] == "ev-form-incident-date"
    )
    form_item["source_type"] = {"unexpected": "object"}

    result = validate_citations(
        evidence_store, ["ev-form-incident-date"], str(contract_path)
    )

    assert result["valid"] is False
    assert any("invalid source_type" in error for error in result["errors"])

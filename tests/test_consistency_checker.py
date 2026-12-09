
import json
import sys
from pathlib import Path

import pytest


# Locate project directories
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src" / "document_ai")
)

from consistency_checker import (
    build_test_evidence,
    check_consistency
)


DATA_DIR = ROOT / "data" / "synthetic-dataset"

CLAIMS = json.loads(
    (DATA_DIR / "claims.json").read_text(encoding="utf-8")
)

CLAIMS_BY_ID = {
    claim["claim_id"]: claim
    for claim in CLAIMS
}


def analyze_claim(claim_id: str) -> tuple:
    """Build evidence and run the consistency checker."""

    claim = CLAIMS_BY_ID[claim_id]

    evidence_store = build_test_evidence(
        claim,
        DATA_DIR
    )

    result = check_consistency(evidence_store)

    return result, evidence_store


@pytest.mark.parametrize(
    "claim_id, expected_status",
    [
        ("CLM-SYN-001", "consistent"),
        ("CLM-SYN-002", "ambiguous"),
        ("CLM-SYN-003", "inconsistent"),
        ("CLM-SYN-004", "inconsistent")
    ]
)
def test_consistency_status(claim_id, expected_status):
    """Check the expected consistency status for each claim."""

    result, _ = analyze_claim(claim_id)

    assert result["status"] == expected_status


def test_claim_001_has_no_inconsistencies():
    result, _ = analyze_claim("CLM-SYN-001")

    assert result["status"] == "consistent"
    assert result["issues"] == []
    assert result["missing_checks"] == []


def test_claim_002_requires_repair_estimate():
    """Missing repair evidence must not be interpreted as fraud."""

    result, evidence_store = analyze_claim("CLM-SYN-002")

    report = evidence_store["attachment_report"]

    assert result["status"] == "ambiguous"

    assert "repair_estimate" in (
        report["missing_required_documents"]
    )

    assert "amount_comparison_unavailable" in (
        result["missing_checks"]
    )


def test_claim_003_detects_amount_and_date_contradictions():
    result, _ = analyze_claim("CLM-SYN-003")

    assert result["status"] == "inconsistent"

    assert any(
        "Amount mismatch" in issue
        for issue in result["issues"]
    )

    assert any(
        "precedes incident date" in issue
        for issue in result["issues"]
    )


def test_claim_004_inconsistency_is_not_automatically_fraud():
    """A mechanical failure must not become a fraud conclusion."""

    result, evidence_store = analyze_claim("CLM-SYN-004")

    incident_type = next(
        evidence["attributes"]["value"]
        for evidence in evidence_store["evidences"]
        if evidence["attributes"]["field"] == "incident_type"
    )

    assert incident_type == "mechanical_failure"
    assert result["status"] == "inconsistent"

    # The consistency checker does not calculate a fraud score.
    assert "fraud" not in str(result).lower()

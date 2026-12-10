import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

from decision_support_validator import validate_decision_support


CONTRACT = """# Test contract

## Clause C-01 - Collision
Collision damage is covered during the policy period.

## Clause C-02 - Mechanical
Mechanical failure is excluded.

## Clause C-03 - Evidence
Missing evidence requires human review.

## Clause C-04 - Fraud
Material contradictions require fraud review.

## Clause C-05 - Deductible
The deductible is subtracted from the repair amount.
"""


def make_store(*clause_ids):
    return {
        "evidences": [
            {
                "evidence_id": f"ev-contract-{cid.lower()}",
                "source_type": "contract",
                "source_ref": f"test.md#{cid}",
                "claim": f"{cid} clause text",
                "confidence": 1.0,
                "attributes": {"clause_id": cid},
            }
            for cid in clause_ids
        ]
    }


def test_covered_decision_requires_coverage_and_deductible(tmp_path):
    path = tmp_path / "test.md"
    path.write_text(CONTRACT, encoding="utf-8")
    result = validate_decision_support(
        decision="covered", route="automatic",
        explanation="Collision damage is covered after deductible.",
        citations=["C-01", "C-05"], evidence_store=make_store("C-01", "C-05"),
        contract_path=path,
    )
    assert result["valid"] is True
    assert result["required_clause_ids"] == ["C-01", "C-05"]


def test_missing_required_clause_fails(tmp_path):
    path = tmp_path / "test.md"
    path.write_text(CONTRACT, encoding="utf-8")
    result = validate_decision_support(
        decision="covered", route="automatic",
        explanation="Collision damage is covered.",
        citations=["C-01"], evidence_store=make_store("C-01"),
        contract_path=path,
    )
    assert result["valid"] is False
    assert any("C-05" in error for error in result["errors"])


def test_fraud_review_requires_fraud_clause(tmp_path):
    path = tmp_path / "test.md"
    path.write_text(CONTRACT, encoding="utf-8")
    result = validate_decision_support(
        decision="undetermined", route="fraud_review",
        explanation="Contradictions require fraud review, not proof of fraud.",
        citations=["C-04"], evidence_store=make_store("C-04"),
        contract_path=path,
    )
    assert result["valid"] is True


def test_unknown_route_has_no_implicit_support_policy(tmp_path):
    path = tmp_path / "test.md"
    path.write_text(CONTRACT, encoding="utf-8")
    result = validate_decision_support(
        decision="covered", route="fraud_review",
        explanation="Some explanation.",
        citations=["C-01"], evidence_store=make_store("C-01"),
        contract_path=path,
    )
    assert result["valid"] is False
    assert result["semantic_entailment_performed"] is False


def test_required_clause_must_exist_in_evidence_store(tmp_path):
    path = tmp_path / "test.md"
    path.write_text(CONTRACT, encoding="utf-8")
    result = validate_decision_support(
        decision="not_covered", route="automatic",
        explanation="Mechanical failure is excluded.",
        citations=["C-02"], evidence_store=make_store(),
        contract_path=path,
    )
    assert result["valid"] is False
    assert any("EvidenceStore" in error for error in result["errors"])

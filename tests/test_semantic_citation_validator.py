import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

from semantic_citation_validator import validate_semantic_support


def store():
    return {"evidences": [
        {
            "evidence_id": "ev-contract-c-01",
            "source_type": "contract",
            "source_ref": "policy.md#C-01",
            "claim": "C-01 - Collision: Collision damage is covered during the policy period.",
            "confidence": 1.0,
            "attributes": {"clause_id": "C-01"},
        },
        {
            "evidence_id": "ev-contract-c-02",
            "source_type": "contract",
            "source_ref": "policy.md#C-02",
            "claim": "C-02 - Exclusion: Mechanical failure without an insured collision is excluded.",
            "confidence": 1.0,
            "attributes": {"clause_id": "C-02"},
        },
    ]}


def test_entailing_citation_passes():
    def predictor(premise, hypothesis):
        return {"entailment": 0.93, "contradiction": 0.02, "neutral": 0.05}

    result = validate_semantic_support(
        assertions=[{
            "assertion_id": "coverage",
            "text": "Collision damage is covered during the policy period.",
            "citation_ids": ["C-01"],
        }],
        evidence_store=store(),
        predictor=predictor,
    )
    assert result["valid"] is True
    assert result["assertions"][0]["comparisons"][0]["status"] == "entails"


def test_neutral_citation_routes_to_human_review():
    def predictor(premise, hypothesis):
        return {"entailment": 0.10, "contradiction": 0.05, "neutral": 0.85}

    result = validate_semantic_support(
        assertions=[{
            "assertion_id": "coverage",
            "text": "The claimant is entitled to a 90% bonus.",
            "citation_ids": ["C-01"],
        }],
        evidence_store=store(),
        predictor=predictor,
    )
    assert result["valid"] is False
    assert result["status"] == "human_review"


def test_contradicting_citation_does_not_pass():
    def predictor(premise, hypothesis):
        return {"entailment": 0.02, "contradiction": 0.94, "neutral": 0.04}

    result = validate_semantic_support(
        assertions=[{
            "assertion_id": "mechanical",
            "text": "Mechanical failure is covered.",
            "citation_ids": ["C-02"],
        }],
        evidence_store=store(),
        predictor=predictor,
    )
    assert result["valid"] is False
    assert result["assertions"][0]["comparisons"][0]["status"] == "contradicts"


def test_missing_evidence_fails_closed():
    result = validate_semantic_support(
        assertions=[{
            "assertion_id": "missing",
            "text": "This statement has support.",
            "citation_ids": ["ev-does-not-exist"],
        }],
        evidence_store=store(),
        predictor=lambda premise, hypothesis: {"entailment": 1.0},
    )
    assert result["valid"] is False
    assert result["status"] == "human_review"


def test_empty_assertions_fail_closed():
    result = validate_semantic_support(
        assertions=[], evidence_store=store(),
        predictor=lambda premise, hypothesis: {"entailment": 1.0},
    )
    assert result["valid"] is False

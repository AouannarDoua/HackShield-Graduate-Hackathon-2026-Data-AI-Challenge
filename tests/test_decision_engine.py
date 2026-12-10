
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_AI_DIR = ROOT / "src" / "document_ai"
if DOCUMENT_AI_DIR.is_dir():
    sys.path.insert(0, str(DOCUMENT_AI_DIR))
else:
    sys.path.insert(0, str(ROOT))

from contract_rag import build_contract_evidence, load_clauses
from decision_engine import build_policy_evidence, decide_claim

REPOSITORY_CONTRACT = (
    ROOT / "data" / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md"
)
CONTRACT_PATH = (
    REPOSITORY_CONTRACT
    if REPOSITORY_CONTRACT.is_file()
    else ROOT / "auto-policy-synthetic.md"
)


def field_evidence(field, value):
    return {
        "evidence_id": f"ev-form-{field.replace('_', '-')}",
        "source_type": "form",
        "source_ref": f"claims.json#/{field}",
        "claim": f"{field}: {value}",
        "confidence": 1.0,
        "attributes": {"field": field, "value": value},
    }


def contract_evidence(*clause_ids):
    clauses = load_clauses(CONTRACT_PATH)
    selected = [
        clause for clause in clauses
        if clause["clause_id"] in clause_ids
    ]
    return build_contract_evidence(selected, CONTRACT_PATH)


def make_store(
    claim_id,
    fields,
    clause_ids,
    consistency_status="consistent",
    issues=None,
):
    evidences = [
        field_evidence(field, value)
        for field, value in fields.items()
    ]

    if fields.get("incident_type") == "collision":
        evidences.extend(
            build_policy_evidence(
                {
                    "policy_id": "POL-SYN-001",
                    "effective_from": "2026-01-01",
                    "effective_to": "2026-12-31",
                    "coverage": ["collision_damage"],
                    "deductible_eur": 300,
                }
            )
        )

    evidences.extend(contract_evidence(*clause_ids))

    return {
        "claim_id": claim_id,
        "domain": "auto",
        "evidences": evidences,
        "fraud": {"score": 0.0, "signals": []},
        "consistency": {
            "status": consistency_status,
            "issues": issues or [],
        },
    }


def test_syn_001_is_covered_and_deductible_is_applied():
    store = make_store(
        "CLM-SYN-001",
        {
            "incident_type": "collision",
            "incident_date": "2026-11-10",
            "estimated_amount_eur": 1850,
            "total_amount_eur": 1850,
            "document_date": "2026-11-18",
        },
        ["C-01", "C-05"],
    )

    result = decide_claim(store, str(CONTRACT_PATH))

    assert result["decision"] == "covered"
    assert result["route"] == "automatic"
    assert result["eligible_amount_eur"] == 1550.0
    assert result["citations_valid"] is True
    assert {"C-01", "C-05"}.issubset(result["citations"])


def test_syn_002_missing_repair_evidence_requires_human_review():
    store = make_store(
        "CLM-SYN-002",
        {
            "incident_type": "collision",
            "incident_date": "2026-11-12",
            "estimated_amount_eur": 1200,
        },
        ["C-03"],
        consistency_status="ambiguous",
    )

    result = decide_claim(store, str(CONTRACT_PATH))

    assert result["decision"] == "undetermined"
    assert result["route"] == "human_review"
    assert result["needs_human_review"] is True
    assert result["citations_valid"] is True
    assert "C-03" in result["citations"]


def test_syn_003_material_contradictions_trigger_fraud_review():
    store = make_store(
        "CLM-SYN-003",
        {
            "incident_type": "collision",
            "incident_date": "2026-11-10",
            "estimated_amount_eur": 1850,
            "total_amount_eur": 2350,
            "document_date": "2026-11-18",
        },
        ["C-01", "C-04"],
        consistency_status="inconsistent",
        issues=["Declared amount differs from repair estimate"],
    )

    result = decide_claim(store, str(CONTRACT_PATH))

    assert result["decision"] == "undetermined"
    assert result["route"] == "fraud_review"
    assert result["fraud_risk"] == "high"
    assert result["citations_valid"] is True
    assert {"C-01", "C-04"}.issubset(result["citations"])
    assert "This is not proof of fraud." in result["explanation"]


def test_syn_004_mechanical_failure_is_not_covered():
    evidences = [
        field_evidence("incident_type", "mechanical_failure"),
        field_evidence("incident_date", "2026-11-10"),
    ]

    evidences.extend(
        build_policy_evidence(
            {
                "policy_id": "POL-SYN-004",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["third_party_liability"],
                "deductible_eur": 0,
            }
        )
    )

    evidences.extend(contract_evidence("C-02"))

    store = {
        "claim_id": "CLM-SYN-004",
        "domain": "auto",
        "evidences": evidences,
        "fraud": {"score": 0.0, "signals": []},
        "consistency": {
            "status": "consistent",
            "issues": [],
        },
    }

    result = decide_claim(store, str(CONTRACT_PATH))

    assert result["decision"] == "not_covered"
    assert result["route"] == "automatic"
    assert result["citations_valid"] is True
    assert "C-02" in result["citations"]


def test_invalid_citation_withholds_an_otherwise_automatic_decision():
    store = make_store(
        "CLM-SYN-001",
        {
            "incident_type": "collision",
            "incident_date": "2026-11-10",
            "estimated_amount_eur": 1850,
            "total_amount_eur": 1850,
            "document_date": "2026-11-18",
        },
        ["C-01"],
    )

    result = decide_claim(store, str(CONTRACT_PATH))

    assert result["decision"] == "undetermined"
    assert result["route"] == "human_review"
    assert result["needs_human_review"] is True
    assert result["eligible_amount_eur"] is None
    assert result["citations_valid"] is False
    assert result["citation_errors"]


def test_fraud_agent_high_risk_includes_c04_semantic_assertion(
    monkeypatch,
):
    # This test isolates decision-engine routing and assertion construction.
    # NLI behavior is tested separately.
    monkeypatch.setenv("RAG_ENABLE_NLI", "false")

    store = make_store(
        "CLM-SYN-003",
        {
            "incident_type": "collision",
            "incident_date": "2026-11-10",
            "estimated_amount_eur": 1850,
            "total_amount_eur": 2350,
            "document_date": "2026-11-18",
        },
        ["C-01", "C-04"],
        consistency_status="inconsistent",
        issues=["Declared amount differs from repair estimate"],
    )

    store["fraud"] = {
        "risk_level": "high",
        "score": 0.65,
        "signals": ["Material amount discrepancy"],
        "signal_details": [
            {
                "evidence_ids": [
                    "ev-form-estimated-amount-eur",
                    "ev-form-total-amount-eur",
                ],
                "clause": "C-04",
            }
        ],
    }

    result = decide_claim(store, str(CONTRACT_PATH))

    assert result["route"] == "fraud_review"
    assert result["fraud_score"] == 0.65
    assert result["citations_valid"] is True

    assert {
        "ev-form-estimated-amount-eur",
        "ev-form-total-amount-eur",
        "C-01",
        "C-04",
    }.issubset(result["citations"])

    assert any(
        assertion["assertion_id"] == "A-FRAUD-REVIEW-RULE"
        and assertion["citation_ids"] == ["C-04"]
        for assertion in result["decision_assertions"]
    )

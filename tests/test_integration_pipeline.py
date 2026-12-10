"""Tests de bout en bout : Document Agent + RAG + Vision Agent + Fraud Agent + moteur de decision.

Les resultats attendus (expected-results.json) servent uniquement a comparer, jamais pendant l'inference."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

from claim_pipeline import (CLAIMS_PATH, CONTRACT_PATH, EXPECTED_PATH,  # noqa: E402
                            build_claim_evidence_store, compare_with_expected)
from decision_engine import decide_claim  # noqa: E402

CLAIMS = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
EXPECTED = {e["claim_id"]: e for e in json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))}


def run(index: int):
    store, report, _ = build_claim_evidence_store(CLAIMS[index], index)
    return store, report, decide_claim(evidence_store=store, contract_path=str(CONTRACT_PATH))


@pytest.mark.parametrize("index", range(len(CLAIMS)))
def test_end_to_end_matches_expected_results(index):
    store, _, decision = run(index)
    comparison = compare_with_expected(decision, EXPECTED[store["claim_id"]])
    assert comparison["passed"], comparison


@pytest.mark.parametrize("index", range(len(CLAIMS)))
def test_vision_and_fraud_agents_feed_the_evidence_store(index):
    store, report, _ = run(index)
    images = [e for e in store["evidences"] if e["source_type"] == "image"]
    image_refs = [a for a in CLAIMS[index]["attachments"] if a.endswith(".svg")]
    assert len(images) == len(image_refs)
    assert all(e["attributes"]["model_prediction"] is False for e in images)   # SVG : metadonnees, pas de YOLO
    assert report["vision_errors"] == []
    assert "fraud_scoring_pending" not in store["fraud"]["signals"]
    assert store["fraud"]["risk_level"] == EXPECTED[store["claim_id"]]["fraud_risk"]


def test_fraud_review_cites_the_agent_evidence():
    store, _, decision = run(2)                                     # CLM-SYN-003
    assert decision["route"] == "fraud_review" and decision["fraud_score"] == store["fraud"]["score"]
    for detail in store["fraud"]["signal_details"]:
        assert set(detail["evidence_ids"]) <= set(decision["citations"])
    assert decision["citations_valid"]


def test_medium_fraud_risk_goes_to_human_review():
    store, _, _ = run(0)                                            # CLM-SYN-001, propre
    store = copy.deepcopy(store)
    store["fraud"].update({"risk_level": "medium", "score": 0.4})
    decision = decide_claim(evidence_store=store, contract_path=str(CONTRACT_PATH))
    assert decision["route"] == "human_review" and decision["decision"] == "undetermined"


def test_without_fraud_agent_block_the_historical_rules_still_apply():
    store, _, _ = run(2)
    store = copy.deepcopy(store)
    store["fraud"] = {"score": 0.0, "signals": ["fraud_scoring_pending"]}
    decision = decide_claim(evidence_store=store, contract_path=str(CONTRACT_PATH))
    assert decision["route"] == "fraud_review"

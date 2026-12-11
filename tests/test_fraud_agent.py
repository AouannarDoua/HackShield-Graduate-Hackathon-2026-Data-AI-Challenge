"""Tests du Fraud Agent sur les 4 cas officiels et sur des perturbations.

Les fixtures tests/fixtures/evidence_store_CLM-SYN-00X.json representent l'EvidenceStore attendu en entree
(preuves formulaire, devis, contrat, images) selon le contrat d'interface de docs/fraud_agent.md.
Les resultats attendus viennent de data/synthetic-dataset/expected-results.json : ils servent ici
uniquement a l'evaluation, jamais pendant l'inference."""
import copy
import json
from pathlib import Path

import jsonschema
import pytest

from src.agents.fraud_agent import REPO_ROOT, SCHEMA_PATH, FraudAgent

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = {e["claim_id"]: e for e in json.loads(
    (REPO_ROOT / "data" / "synthetic-dataset" / "expected-results.json").read_text(encoding="utf-8"))}
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
agent = FraudAgent()


def load(claim_id: str) -> dict:
    return json.loads((FIXTURES / f"evidence_store_{claim_id}.json").read_text(encoding="utf-8"))


def rules(out: dict) -> set[str]:
    return {d["rule_id"] for d in out["fraud"]["signal_details"]}


@pytest.mark.parametrize("claim_id", ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"])
def test_fraud_risk_matches_expected_results(claim_id):
    out = agent.apply(load(claim_id))
    jsonschema.validate(out, SCHEMA)
    assert out["fraud"]["risk_level"] == EXPECTED[claim_id]["fraud_risk"]


def test_syn001_clean_case():
    out = agent.apply(load("CLM-SYN-001"))
    assert out["fraud"]["score"] == 0 and out["fraud"]["signals"] == []
    assert out["consistency"]["status"] == "consistent"


def test_syn002_missing_estimate_is_not_fraud():
    out = agent.apply(load("CLM-SYN-002"))
    assert out["fraud"]["assessable"] is False and out["fraud"]["score"] == 0
    assert out["consistency"]["status"] == "ambiguous"
    assert any("C-03" in issue for issue in out["consistency"]["issues"])
    assert any("damage-front-bumper.svg" in issue for issue in out["consistency"]["issues"])


def test_syn003_contradictions_are_cited():
    out = agent.apply(load("CLM-SYN-003"))
    assert rules(out) == {"R1-DEVIS-AVANT-SINISTRE", "R2-ECART-MONTANT"}
    assert out["consistency"]["status"] == "inconsistent"
    ids = {e["evidence_id"] for e in out["evidences"]}
    for d in out["fraud"]["signal_details"]:
        assert set(d["evidence_ids"]) <= ids and d["clause"] == "C-04"
    assert "pas une preuve" in out["fraud"]["disclaimer"]


def test_syn004_signals_kept_but_not_escalated_without_coverage():
    out = agent.apply(load("CLM-SYN-004"))
    assert rules(out) == {"R1-DEVIS-AVANT-SINISTRE", "R2-ECART-MONTANT", "R3-NATURE-INCOHERENTE"}
    assert out["fraud"]["raw_score"] >= 0.6 and out["fraud"]["score"] < 0.3
    assert any("non escaladees" in s for s in out["fraud"]["signals"])


# ------------------------------------------------------------ perturbations
def test_perturbation_estimate_date_after_incident_removes_r1():
    store = load("CLM-SYN-003")
    for e in store["evidences"]:
        if "estimate_date" in e["attributes"]:
            e["attributes"]["estimate_date"] = "2026-11-26"
    out = agent.apply(store)
    assert "R1-DEVIS-AVANT-SINISTRE" not in rules(out)
    assert out["fraud"]["risk_level"] == "medium"


def test_perturbation_unreadable_date_is_reported_not_crashing():
    store = load("CLM-SYN-001")
    for e in store["evidences"]:
        if "estimate_date" in e["attributes"]:
            e["attributes"]["estimate_date"] = "18/11/26??"
    out = agent.apply(store)
    assert out["fraud"]["risk_level"] == "unknown"
    assert any("illisible" in issue for issue in out["consistency"]["issues"])


def test_perturbation_incident_on_policy_start_day():
    store = load("CLM-SYN-001")
    for e in store["evidences"]:
        if "incident_date" in e["attributes"]:
            e["attributes"]["incident_date"] = "2026-01-01"
        if "estimate_date" in e["attributes"]:
            e["attributes"]["estimate_date"] = "2026-01-02"
    out = agent.apply(store)
    assert rules(out) == {"R4-SINISTRE-JOUR-SOUSCRIPTION"}
    assert out["fraud"]["risk_level"] == "low"
    # R4 est un indicateur de risque, pas une contradiction entre pieces
    assert out["consistency"]["status"] == "consistent"


def test_perturbation_unreadable_image_makes_case_ambiguous():
    store = load("CLM-SYN-001")
    store["evidences"].append({"evidence_id": "ev-image-photo", "source_type": "image", "source_ref": "photo.jpg",
                               "claim": "L'image photo.jpg est illisible ou corrompue.", "confidence": 1.0,
                               "attributes": {"status": "low_quality", "model_prediction": False}})
    out = agent.apply(store)
    assert out["consistency"]["status"] == "ambiguous"


def test_invalid_output_is_rejected():
    store = copy.deepcopy(load("CLM-SYN-001"))
    store["domain"] = "habitation"            # hors enum du schema
    with pytest.raises(jsonschema.ValidationError):
        agent.apply(store)

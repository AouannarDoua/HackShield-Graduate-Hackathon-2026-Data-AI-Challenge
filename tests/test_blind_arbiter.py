"""Arbitre aveugle (ARCHITECTURE.md) : le moteur de decision ne lit que l'EvidenceStore.

Test minimal demande par le kit : executer l'arbitre avec les pieces brutes indisponibles.
1. On construit les EvidenceStores des 4 cas officiels (les specialistes lisent les pieces).
2. On rend ensuite INACCESSIBLES toute lecture de data/sample-claim/ (photos, devis) et de
   data/synthetic-dataset/claims.json et policies.json : toute tentative leve PermissionError.
3. decide_claim doit produire la meme decision, sans erreur.
Seul le contrat (data/synthetic-dataset/contracts/) reste lisible : il sert a valider les clauses citees.
"""
from __future__ import annotations

import builtins
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

import claim_pipeline as cp  # noqa: E402
from decision_engine import decide_claim  # noqa: E402

RAW_DIRS = [(ROOT / "data" / "sample-claim").resolve()]
RAW_FILES = {(cp.DATA_DIR / "claims.json").resolve(), (cp.DATA_DIR / "policies.json").resolve()}


def _is_raw(path) -> bool:
    try:
        p = Path(path).resolve()
    except (TypeError, ValueError, OSError):
        return False
    return p in RAW_FILES or any(p == d or d in p.parents for d in RAW_DIRS)


def _official_cases():
    claims = json.loads((cp.DATA_DIR / "claims.json").read_text(encoding="utf-8"))
    expected = {e["claim_id"]: e for e in json.loads(
        (cp.DATA_DIR / "expected-results.json").read_text(encoding="utf-8"))}
    stores = []
    for index, claim in enumerate(claims):
        store, _report, _clauses = cp.build_claim_evidence_store(claim, index)
        stores.append((json.loads(json.dumps(store)), expected[claim["claim_id"]]))
    return stores


def test_arbiter_blind_end_to_end(monkeypatch):
    cases = _official_cases()          # specialistes : lecture des pieces autorisee
    attempts: list[str] = []
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, bytes, Path)) and _is_raw(file):
            attempts.append(str(file))
            raise PermissionError(f"piece brute interdite a l'arbitre : {file}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)

    # Controle du dispositif : une piece brute est bien illisible a ce stade
    with pytest.raises(PermissionError):
        (ROOT / "data" / "sample-claim" / "repair-estimate.txt").read_text(encoding="utf-8")
    attempts.clear()

    for store, expected in cases:
        decision = decide_claim(evidence_store=store, contract_path=str(cp.CONTRACT_PATH))
        assert decision["decision"] == expected["coverage_decision"], store["claim_id"]
        assert decision["route"] == expected["route"], store["claim_id"]
        assert decision["citations_valid"], (store["claim_id"], decision.get("citation_errors"))
    assert attempts == [], f"l'arbitre a tente de lire des pieces brutes : {attempts}"

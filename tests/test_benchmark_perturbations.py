"""Garde-fou de regression : les 4 cas officiels et les 12 perturbations du benchmark doivent rester corrects,
sans exception ni citation invalide. Les attendus sont definis dans src/evaluation/benchmark.py."""
import json

import pytest

from src.evaluation import benchmark as bm

CLAIMS = json.loads(bm.cp.CLAIMS_PATH.read_text(encoding="utf-8"))
CLAUSES = bm.clause_ids(bm.cp.CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("item", bm.perturbations(CLAIMS), ids=lambda i: i["case_id"])
def test_perturbation_is_handled(item):
    row = bm.run_case(item, CLAUSES)
    assert row["status"] == "ok", row.get("error")
    assert row["correct"], (row["decision"], row["route"], row["rule"])
    assert row["citations_valid"] and row["citations_existing"] == row["n_citations"]

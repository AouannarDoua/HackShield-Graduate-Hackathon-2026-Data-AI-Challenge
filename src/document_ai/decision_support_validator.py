"""Deterministic decision-to-clause support checks for VeriClaim.

This is a rule-alignment validator, NOT a machine-learned entailment model.
It checks whether the decision route is backed by the contract clause IDs
required by the current deterministic decision policy, and whether those
clauses exist in the canonical contract and EvidenceStore.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from .contract_rag import load_clauses
except ImportError:  # direct script execution
    from contract_rag import load_clauses


# Keep this mapping aligned with decision_engine.decide_claim().
REQUIRED_CLAUSES = {
    ("covered", "automatic"): {"C-01", "C-05"},
    ("not_covered", "automatic"): {"C-02"},  # mechanical-failure exclusion
    ("undetermined", "fraud_review"): {"C-04"},
    ("undetermined", "human_review"): {"C-03"},
}


def validate_decision_support(
    *,
    decision: str,
    route: str,
    explanation: str,
    citations: list[str],
    evidence_store: dict[str, Any],
    contract_path: str | Path,
) -> dict[str, Any]:
    """Check deterministic policy-to-citation alignment; fail closed."""
    errors: list[str] = []
    key = (decision, route)
    required = REQUIRED_CLAUSES.get(key)

    if required is None:
        errors.append(f"No support policy is configured for decision/route: {key!r}.")

    if not isinstance(explanation, str) or not explanation.strip():
        errors.append("Decision explanation is empty.")

    if not isinstance(citations, list):
        errors.append("Citations must be a list.")
        citations = []

    cited_clause_ids = {
        item for item in citations
        if isinstance(item, str) and item.startswith("C-")
    }

    if required:
        missing = sorted(required - cited_clause_ids)
        if missing:
            errors.append(
                "Decision is missing required contract citations: "
                + ", ".join(missing)
            )

    try:
        canonical_ids = {
            clause["clause_id"] for clause in load_clauses(contract_path)
        }
    except (OSError, ValueError, UnicodeError) as exc:
        canonical_ids = set()
        errors.append(f"Cannot load canonical contract for support check: {exc}")

    unknown = sorted(cited_clause_ids - canonical_ids)
    if unknown:
        errors.append(
            "Decision cites clauses absent from the canonical contract: "
            + ", ".join(unknown)
        )

    evidence_items = evidence_store.get("evidences", [])
    evidence_clause_ids = {
        item.get("attributes", {}).get("clause_id")
        for item in evidence_items
        if isinstance(item, dict)
        and isinstance(item.get("attributes"), dict)
        and isinstance(item.get("attributes", {}).get("clause_id"), str)
    } if isinstance(evidence_items, list) else set()

    if required:
        missing_evidence = sorted(required - evidence_clause_ids)
        if missing_evidence:
            errors.append(
                "Required clauses have no matching EvidenceStore records: "
                + ", ".join(missing_evidence)
            )

    return {
        "valid": not errors,
        "method": "deterministic_decision_clause_alignment",
        "required_clause_ids": sorted(required) if required else [],
        "cited_clause_ids": sorted(cited_clause_ids),
        "errors": errors,
        "semantic_entailment_performed": False,
    }

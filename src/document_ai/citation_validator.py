"""Three-level citation validation for the OUTLYNX EvidenceStore.

Levels:
1. Reference integrity: citation syntax and referenced IDs exist.
2. Provenance integrity: contract citations map to the correct canonical
   clause and its corresponding contract evidence record.
3. Content integrity: contract evidence matches the source clause exactly;
   all cited EvidenceStore records also satisfy basic schema-level checks.

This module deliberately does not claim to prove semantic entailment between
an arbitrary decision sentence and its citations. That requires claim-level
assertions and a dedicated entailment/relevance check.

The public validate_citations(evidence_store, citations, contract_path)
interface and its original return keys are preserved.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

try:  # Supports both package imports and direct script execution.
    from .contract_rag import load_clauses
except ImportError:  # pragma: no cover - exercised by direct execution
    from contract_rag import load_clauses


CLAUSE_CITATION_PATTERN = re.compile(r"C-\d+\Z")
EVIDENCE_CITATION_PATTERN = re.compile(r"ev-[a-z0-9-]+\Z")
CONTRACT_EVIDENCE_PATTERN = re.compile(r"ev-contract-(c-\d+)\Z")
ALLOWED_SOURCE_TYPES = {"form", "image", "pdf", "audio", "contract"}


def _normalize_text(value: str) -> str:
    """Normalize Unicode and whitespace without changing substantive text."""
    normalized = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", normalized).strip()


def _level_result(errors: list[str]) -> dict[str, Any]:
    return {"passed": not errors, "errors": errors}


def _record_errors(evidence: Any, evidence_id: str) -> list[str]:
    """Check the basic EvidenceStore shape for one cited record."""
    errors: list[str] = []

    if not isinstance(evidence, dict):
        return [f"Evidence record is not an object: {evidence_id}"]

    source_type = evidence.get("source_type")
    if not isinstance(source_type, str) or source_type not in ALLOWED_SOURCE_TYPES:
        errors.append(
            f"Evidence {evidence_id} has an invalid source_type: {source_type!r}"
        )

    claim = evidence.get("claim")
    if not isinstance(claim, str) or not claim.strip():
        errors.append(f"Evidence {evidence_id} has an empty or invalid claim.")

    confidence = evidence.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        errors.append(
            f"Evidence {evidence_id} has an invalid confidence value: {confidence!r}"
        )

    attributes = evidence.get("attributes", {})
    if not isinstance(attributes, dict):
        errors.append(f"Evidence {evidence_id} has invalid attributes; expected an object.")

    return errors


def _canonical_contract_claim(clause: dict[str, Any]) -> str:
    return (
        f"{clause['clause_id']} - {clause['title']}: "
        f"{clause['content']}"
    )


def _contract_source_matches(
    evidence: dict[str, Any],
    clause_id: str,
    contract_path: Path,
) -> bool:
    """Check the source_ref anchor and contract filename."""
    source_ref = evidence.get("source_ref")
    if not isinstance(source_ref, str) or "#" not in source_ref:
        return False

    source_name, source_anchor = source_ref.rsplit("#", 1)
    normalized_source_name = source_name.replace("\\", "/")
    return (
        source_anchor == clause_id
        and Path(normalized_source_name).name == contract_path.name
    )


def validate_citations(
    evidence_store: dict,
    citations: list,
    contract_path: str,
) -> dict:
    """Validate citation references through three integrity levels.

    Args:
        evidence_store: EvidenceStore dictionary containing an ``evidences`` list.
        citations: List of ``ev-*`` evidence IDs and/or ``C-XX`` clause IDs.
        contract_path: Path to the canonical Markdown contract.

    Returns:
        A dictionary retaining the original keys (``valid``, ``errors``,
        ``checked_evidence_ids``, ``checked_clause_ids``) and adding detailed
        results for the three validation levels.
    """
    level1_errors: list[str] = []
    level2_errors: list[str] = []
    level3_errors: list[str] = []
    checked_evidence_ids: list[str] = []
    checked_clause_ids: list[str] = []

    # Basic input validation. Fail closed when the EvidenceStore is malformed.
    if not isinstance(evidence_store, dict):
        level1_errors.append("EvidenceStore must be a JSON object.")
        evidence_store = {}

    evidences = evidence_store.get("evidences", [])
    if not isinstance(evidences, list):
        level1_errors.append("EvidenceStore 'evidences' must be a list.")
        evidences = []

    evidence_by_id: dict[str, dict[str, Any]] = {}
    duplicate_evidence_ids: set[str] = set()

    for index, evidence in enumerate(evidences):
        if not isinstance(evidence, dict):
            level1_errors.append(f"Evidence at index {index} is not an object.")
            continue

        evidence_id = evidence.get("evidence_id")
        if not isinstance(evidence_id, str) or not EVIDENCE_CITATION_PATTERN.fullmatch(evidence_id):
            level1_errors.append(
                f"Evidence at index {index} has an invalid evidence_id: {evidence_id!r}"
            )
            continue

        if evidence_id in evidence_by_id:
            duplicate_evidence_ids.add(evidence_id)
            level1_errors.append(f"Duplicate EvidenceStore ID: {evidence_id}")
        else:
            evidence_by_id[evidence_id] = evidence

    # Load canonical clauses. A missing/invalid contract makes clause checks fail.
    canonical_path = Path(contract_path)
    clause_by_id: dict[str, dict[str, Any]] = {}
    try:
        clauses = load_clauses(canonical_path)
        clause_by_id = {clause["clause_id"]: clause for clause in clauses}
    except (OSError, ValueError, UnicodeError) as exc:
        level1_errors.append(f"Unable to load canonical contract: {exc}")

    if not isinstance(citations, list):
        level1_errors.append("Citations must be provided as a list.")
        citations = []

    seen_citations: set[str] = set()
    normalized_citations: list[str] = []
    if not citations:
        level1_errors.append("At least one citation is required for a traceable decision.")

    # LEVEL 1 — syntax and existence of references.
    for citation in citations:
        if not isinstance(citation, str) or not citation.strip():
            level1_errors.append(f"Invalid citation format: {citation!r}")
            continue

        citation = citation.strip()
        if citation in seen_citations:
            level1_errors.append(f"Duplicate citation supplied: {citation}")
            continue
        seen_citations.add(citation)
        normalized_citations.append(citation)

        if EVIDENCE_CITATION_PATTERN.fullmatch(citation):
            if citation not in evidence_by_id:
                level1_errors.append(f"Evidence ID does not exist: {citation}")
            else:
                checked_evidence_ids.append(citation)
        elif CLAUSE_CITATION_PATTERN.fullmatch(citation):
            if citation not in clause_by_id:
                level1_errors.append(f"Contract clause does not exist: {citation}")
            else:
                checked_clause_ids.append(citation)
        else:
            level1_errors.append(f"Unknown citation format: {citation}")

    # LEVEL 2 — provenance and linkage to the canonical contract.
    clauses_to_check: set[str] = set(checked_clause_ids)

    for citation in normalized_citations:
        if not EVIDENCE_CITATION_PATTERN.fullmatch(citation):
            continue
        match = CONTRACT_EVIDENCE_PATTERN.fullmatch(citation)
        if match:
            clause_id = match.group(1).upper()
            clauses_to_check.add(clause_id)
            if clause_id not in clause_by_id:
                level2_errors.append(
                    f"Contract evidence {citation} refers to unknown clause {clause_id}."
                )

    for clause_id in sorted(clauses_to_check):
        expected_evidence_id = f"ev-contract-{clause_id.lower()}"
        contract_evidence = evidence_by_id.get(expected_evidence_id)

        if contract_evidence is None:
            level2_errors.append(
                f"Clause {clause_id} exists in the contract but its evidence "
                f"{expected_evidence_id} is missing from the EvidenceStore."
            )
            continue

        if contract_evidence.get("source_type") != "contract":
            level2_errors.append(
                f"Evidence {expected_evidence_id} must have source_type='contract'."
            )

        attributes = contract_evidence.get("attributes", {})
        if not isinstance(attributes, dict) or attributes.get("clause_id") != clause_id:
            level2_errors.append(
                f"Evidence {expected_evidence_id} has missing or mismatched clause_id metadata."
            )

        if not _contract_source_matches(contract_evidence, clause_id, canonical_path):
            level2_errors.append(
                f"Evidence {expected_evidence_id} has a source_ref that does not point "
                f"to {canonical_path.name}#{clause_id}."
            )

    # LEVEL 3 — content integrity against the canonical clause text.
    # Also validate basic schema-level quality for every cited EvidenceStore item.
    cited_ids_to_check = set(checked_evidence_ids)
    for clause_id in clauses_to_check:
        cited_ids_to_check.add(f"ev-contract-{clause_id.lower()}")

    for evidence_id in sorted(cited_ids_to_check):
        evidence = evidence_by_id.get(evidence_id)
        if evidence is None:
            continue

        level3_errors.extend(_record_errors(evidence, evidence_id))

        match = CONTRACT_EVIDENCE_PATTERN.fullmatch(evidence_id)
        if not match:
            continue

        clause_id = match.group(1).upper()
        canonical_clause = clause_by_id.get(clause_id)
        if canonical_clause is None:
            continue

        actual_claim = evidence.get("claim")
        expected_claim = _canonical_contract_claim(canonical_clause)
        if not isinstance(actual_claim, str) or (
            _normalize_text(actual_claim) != _normalize_text(expected_claim)
        ):
            level3_errors.append(
                f"Evidence {evidence_id} content does not match the canonical text "
                f"of {clause_id}."
            )

        attributes = evidence.get("attributes", {})
        if isinstance(attributes, dict) and attributes.get("title") != canonical_clause["title"]:
            level3_errors.append(
                f"Evidence {evidence_id} title does not match the canonical title "
                f"of {clause_id}."
            )

    levels = {
        "reference_integrity": _level_result(level1_errors),
        "provenance_integrity": _level_result(level2_errors),
        "content_integrity": _level_result(level3_errors),
    }
    all_errors = level1_errors + level2_errors + level3_errors

    return {
        "valid": not all_errors,
        "errors": all_errors,
        "checked_evidence_ids": checked_evidence_ids,
        "checked_clause_ids": checked_clause_ids,
        "levels": levels,
    }


if __name__ == "__main__":
    import json

    evidence_path = Path("results/evidence-store-demo.json")
    contract_file = Path(
        "data/synthetic-dataset/contracts/auto-policy-synthetic.md"
    )

    if not evidence_path.is_file():
        raise FileNotFoundError(f"EvidenceStore not found: {evidence_path}")

    evidence_store = json.loads(evidence_path.read_text(encoding="utf-8"))

    test_cases = {
        "Valid citations": [
            "ev-form-incident-date",
            "ev-total-amount-eur",
            "C-01",
            "C-05",
        ],
        "Invalid citations": [
            "ev-does-not-exist",
            "C-99",
            "unknown-reference",
        ],
    }

    for label, citations in test_cases.items():
        result = validate_citations(evidence_store, citations, str(contract_file))
        print(f"\n{label.upper()}:")
        print(json.dumps(result, indent=4, ensure_ascii=False))

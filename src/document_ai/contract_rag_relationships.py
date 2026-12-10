"""Relationship-aware retrieval and EvidenceStore conversion for VeriClaim.

The original hybrid retriever and evidence builder remain the source of truth.
This module adds explicit relationship provenance to the resulting records.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from .contract_rag import load_clauses, retrieve_clauses, build_contract_evidence
    from .clause_relationships import extract_relationships, expand_related_clauses
except ImportError:  # direct script execution from src/document_ai
    from contract_rag import load_clauses, retrieve_clauses, build_contract_evidence
    from clause_relationships import extract_relationships, expand_related_clauses


def retrieve_clauses_with_relationships(
    query: str,
    contract_path: str | Path,
    top_k: int = 3,
    *,
    relationship_depth: int = 1,
    use_dense: bool | None = None,
    use_reranker: bool | None = None,
    strict_neural: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve direct clauses, then add only explicitly linked clauses."""
    if relationship_depth < 0:
        raise ValueError("relationship_depth must be >= 0")

    direct = retrieve_clauses(
        query=query,
        contract_path=contract_path,
        top_k=top_k,
        use_dense=use_dense,
        use_reranker=use_reranker,
        strict_neural=strict_neural,
    )
    if not direct:
        return []

    clauses = load_clauses(contract_path)
    relationships = extract_relationships(clauses)
    direct_ids = [item["clause_id"] for item in direct]
    expanded = (
        expand_related_clauses(direct_ids, clauses, relationships, max_depth=relationship_depth)
        if relationship_depth
        else [next(c for c in clauses if c["clause_id"] == cid) for cid in direct_ids]
    )
    direct_by_id = {item["clause_id"]: item for item in direct}
    relationship_by_id: dict[str, list[dict[str, str]]] = {}
    for edge in relationships:
        relationship_by_id.setdefault(edge["source_id"], []).append(edge)
        relationship_by_id.setdefault(edge["target_id"], []).append(edge)

    result: list[dict[str, Any]] = []
    for clause in expanded:
        clause_id = clause["clause_id"]
        links = relationship_by_id.get(clause_id, [])
        if clause_id in direct_by_id:
            item = dict(direct_by_id[clause_id])
            item["relationship_metadata"] = {
                "retrieval_role": "direct",
                "depth": 0,
                "links": links,
            }
        else:
            item = {
                "clause_id": clause_id,
                "title": clause["title"],
                "content": clause["content"],
                "section_path": clause.get("section_path", []),
                "source_start_line": clause.get("source_start_line"),
                "source_end_line": clause.get("source_end_line"),
                "score": 0.0,
                "bm25_score": 0.0,
                "bm25_rank": None,
                "dense_score": None,
                "dense_rank": None,
                "hybrid_score": 0.0,
                "reranker_score": None,
                "retrieval_metadata": {
                    "bm25": "not_scored", "dense": "not_scored",
                    "reranker": "not_scored", "fusion": "relationship_expansion",
                },
                "relationship_metadata": {
                    "retrieval_role": "linked_context",
                    "depth": 1,
                    "links": links,
                },
            }
        result.append(item)
    return result


def build_relationship_aware_contract_evidence(
    retrieved_clauses: list[dict[str, Any]],
    contract_path: str | Path,
) -> list[dict[str, Any]]:
    """Build canonical contract evidence and retain retrieval relationship provenance."""
    evidence_items = build_contract_evidence(retrieved_clauses, contract_path)
    clause_by_id = {item["clause_id"]: item for item in retrieved_clauses}
    for evidence in evidence_items:
        clause_id = evidence["attributes"]["clause_id"]
        clause = clause_by_id[clause_id]
        relationship = clause.get("relationship_metadata", {})
        evidence["attributes"].update({
            "retrieval_role": relationship.get("retrieval_role", "direct"),
            "relationship_depth": int(relationship.get("depth", 0)),
            "relationship_links": list(relationship.get("links", [])),
        })
    return evidence_items

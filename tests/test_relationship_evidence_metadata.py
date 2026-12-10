from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DOC_AI = ROOT / "src" / "document_ai"
sys.path.insert(0, str(DOC_AI))

from contract_rag_relationships import (  # noqa: E402
    build_relationship_aware_contract_evidence,
    retrieve_clauses_with_relationships,
)

CONTRACT = """# Test policy

## Clause C-01 - Main cover

Collision is covered subject to Clause C-02.

## Clause C-02 - Exception

Notwithstanding Clause C-01, mechanical failure is excluded.

## Clause C-03 - Unrelated

The claimant must provide a receipt.
"""


def test_evidence_keeps_direct_vs_linked_role_and_relationship(tmp_path, monkeypatch):
    path = tmp_path / "policy.md"
    path.write_text(CONTRACT, encoding="utf-8")

    # Make retrieval deterministic: the hybrid retriever returns C-01 only.
    import contract_rag_relationships as module
    monkeypatch.setattr(module, "retrieve_clauses", lambda **kwargs: [{
        "clause_id": "C-01", "title": "Main cover", "content": "Collision is covered subject to Clause C-02.",
        "section_path": ["Test policy"], "source_start_line": 3, "source_end_line": 5,
        "score": 0.02, "bm25_score": 1.0, "bm25_rank": 1, "dense_score": None,
        "dense_rank": None, "hybrid_score": 0.02, "reranker_score": None,
        "retrieval_metadata": {"fusion": "bm25_ranked"},
    }])

    retrieved = retrieve_clauses_with_relationships("collision", path, top_k=1)
    evidence = build_relationship_aware_contract_evidence(retrieved, path)
    by_clause = {item["attributes"]["clause_id"]: item for item in evidence}

    assert by_clause["C-01"]["attributes"]["retrieval_role"] == "direct"
    assert by_clause["C-02"]["attributes"]["retrieval_role"] == "linked_context"
    assert by_clause["C-02"]["attributes"]["relationship_depth"] == 1
    assert any(link["relation"] in {"exception_to", "overrides", "references"}
               for link in by_clause["C-02"]["attributes"]["relationship_links"])
    assert "C-03" not in by_clause

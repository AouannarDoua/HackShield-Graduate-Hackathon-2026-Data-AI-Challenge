from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = ROOT / "src" / "document_ai"
sys.path.insert(0, str(MODULE_DIR))

# The patch test is intentionally standalone: the real contract_rag.py remains
# in the user's repository and is replaced here with a tiny import stub.
import types
contract_rag_stub = types.ModuleType("contract_rag")
def _stub_load_clauses(path):
    import re
    content = Path(path).read_text(encoding="utf-8")
    matches = list(re.finditer(r"^## Clause (C-\d+) - (.+)$", content, re.M))
    parsed = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        parsed.append({"clause_id": match.group(1), "title": match.group(2), "content": content[match.end():end].strip(), "section_path": []})
    return parsed
contract_rag_stub.load_clauses = _stub_load_clauses
contract_rag_stub.retrieve_clauses = lambda **kwargs: []
sys.modules.setdefault("contract_rag", contract_rag_stub)
import contract_rag_relationships as wrapper


CONTRACT = """# Policy

## Clause C-01 - Base coverage
Collision damage is covered.

## Clause C-02 - Exception
Except as provided in Clause C-01, mechanical failure is excluded.

## Clause C-03 - General
General conditions apply.
"""


def test_wrapper_appends_explicitly_linked_clause(monkeypatch, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(CONTRACT, encoding="utf-8")
    monkeypatch.setattr(wrapper, "retrieve_clauses", lambda **kwargs: [{
        "clause_id": "C-02", "title": "Exception", "content": "Except as provided in Clause C-01, mechanical failure is excluded.",
        "section_path": [], "source_start_line": 8, "source_end_line": 8,
        "score": 0.7, "bm25_score": 0.7, "bm25_rank": 1, "dense_score": None,
        "dense_rank": None, "hybrid_score": 0.01, "reranker_score": None,
        "retrieval_metadata": {"fusion": "bm25_ranked"}
    }])

    results = wrapper.retrieve_clauses_with_relationships("mechanical failure", path, top_k=1)
    assert [item["clause_id"] for item in results] == ["C-01", "C-02"]
    direct = next(item for item in results if item["clause_id"] == "C-02")
    linked = next(item for item in results if item["clause_id"] == "C-01")
    assert direct["relationship_metadata"]["retrieval_role"] == "direct"
    assert linked["relationship_metadata"]["retrieval_role"] == "linked_context"
    assert linked["retrieval_metadata"]["fusion"] == "relationship_expansion"


def test_wrapper_does_not_add_unrelated_clause(monkeypatch, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(CONTRACT, encoding="utf-8")
    monkeypatch.setattr(wrapper, "retrieve_clauses", lambda **kwargs: [{
        "clause_id": "C-03", "title": "General", "content": "General conditions apply.",
        "section_path": [], "source_start_line": 10, "source_end_line": 10,
        "score": 0.5, "bm25_score": 0.5, "bm25_rank": 1, "dense_score": None,
        "dense_rank": None, "hybrid_score": 0.01, "reranker_score": None,
        "retrieval_metadata": {"fusion": "bm25_ranked"}
    }])
    results = wrapper.retrieve_clauses_with_relationships("general", path, top_k=1)
    assert [item["clause_id"] for item in results] == ["C-03"]


def test_wrapper_rejects_negative_relationship_depth(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(CONTRACT, encoding="utf-8")
    try:
        wrapper.retrieve_clauses_with_relationships("query", path, relationship_depth=-1)
    except ValueError as exc:
        assert "relationship_depth" in str(exc)
    else:
        raise AssertionError("negative relationship depth must fail")

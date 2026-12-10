import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "document_ai"))
from clause_relationships import extract_relationships, expand_related_clauses


def _clauses():
    return [
        {"clause_id": "C-01", "title": "Base", "content": "Collision is covered."},
        {"clause_id": "C-02", "title": "Exception", "content": "Except as provided in Clause C-01, mechanical failure is excluded."},
        {"clause_id": "C-03", "title": "Override", "content": "Notwithstanding Clause C-01, this endorsement shall prevail."},
        {"clause_id": "C-04", "title": "Unlinked", "content": "General conditions apply."},
    ]


def test_extracts_explicit_exception_and_override_links():
    links = extract_relationships(_clauses())
    assert {("C-02", "C-01", "exception_to"), ("C-03", "C-01", "overrides")} <= {
        (x["source_id"], x["target_id"], x["relation"]) for x in links
    }


def test_expansion_adds_linked_clauses_without_unrelated_ones():
    result = expand_related_clauses(["C-03"], _clauses(), max_depth=1)
    assert [x["clause_id"] for x in result] == ["C-01", "C-03"]
    assert all(x["clause_id"] != "C-04" for x in result)


def test_expansion_is_bounded_and_validates_depth():
    clauses = _clauses()
    assert [x["clause_id"] for x in expand_related_clauses(["C-03"], clauses, max_depth=0)] == ["C-03"]
    try:
        expand_related_clauses(["C-01"], clauses, max_depth=-1)
    except ValueError as exc:
        assert "max_depth" in str(exc)
    else:
        raise AssertionError("negative depth must fail")


def test_expansion_from_base_clause_also_finds_exception_and_override():
    clauses = _clauses()
    result = expand_related_clauses(["C-01"], clauses, max_depth=1)
    assert {item["clause_id"] for item in result} == {"C-01", "C-02", "C-03"}

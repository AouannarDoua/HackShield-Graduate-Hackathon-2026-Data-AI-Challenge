from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

from contract_rag import load_clauses


def test_load_clauses_supports_clauses_and_endorsements(tmp_path):
    contract = tmp_path / "policy.md"
    contract.write_text(
        """# Policy

## Clause C-01 - Base coverage

Collision damage is covered.

## Endorsement E-01 - Extended coverage

This endorsement modifies the collision coverage.
""",
        encoding="utf-8",
    )

    parsed = load_clauses(contract)

    assert [item["clause_id"] for item in parsed] == ["C-01", "E-01"]
    assert parsed[0]["title"] == "Base coverage"
    assert parsed[1]["title"] == "Extended coverage"
    assert "modifies the collision coverage" in parsed[1]["content"]


import json
from pathlib import Path

from jsonschema import Draft202012Validator


def validate_evidence_store(
    evidence_path: str,
    schema_path: str
) -> dict:
    """Validate an EvidenceStore against the AXA JSON schema."""

    evidence_file = Path(evidence_path)
    schema_file = Path(schema_path)

    try:
        evidence_store = json.loads(
            evidence_file.read_text(encoding="utf-8")
        )

        schema = json.loads(
            schema_file.read_text(encoding="utf-8")
        )

    except FileNotFoundError as error:
        return {
            "valid": False,
            "errors": [f"File not found: {error.filename}"]
        }

    except json.JSONDecodeError as error:
        return {
            "valid": False,
            "errors": [f"Invalid JSON: {error}"]
        }

    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(evidence_store),
        key=lambda error: list(error.absolute_path)
    )

    if errors:
        return {
            "valid": False,
            "errors": [
                f"{list(error.absolute_path)}: {error.message}"
                for error in errors
            ]
        }

    return {
        "valid": True,
        "errors": [],
        "claim_id": evidence_store["claim_id"],
        "evidence_count": len(evidence_store["evidences"])
    }


if __name__ == "__main__":

    result = validate_evidence_store(
        evidence_path="results/evidence-store-demo.json",
        schema_path="contracts/evidence-store.schema.json"
    )

    print("\nEVIDENCE STORE VALIDATION:")
    print(json.dumps(result, indent=4, ensure_ascii=False))

    if result["valid"]:
        print("\nSUCCESS: EvidenceStore respects the AXA schema.")
    else:
        print("\nVALIDATION FAILED:")
        for error in result["errors"]:
            print("-", error)

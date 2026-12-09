
import json
from pathlib import Path


def extract_form_information(file_path: str) -> dict:
    """Extract structured information from a claim JSON form."""

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        return {
            "status": "error",
            "message": f"File not found: {file_path}"
        }

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

    except (json.JSONDecodeError, UnicodeDecodeError):
        return {
            "status": "error",
            "message": "Invalid or unreadable JSON file."
        }

    if not isinstance(data, dict):
        return {
            "status": "error",
            "message": "JSON document must contain an object."
        }

    incident = data.get("incident") or {}
    policy = data.get("policy") or {}

    information = {
        "claim_id": data.get("claim_id"),
        "declared_at": data.get("declared_at"),
        "incident_date": incident.get("date"),
        "incident_location": incident.get("location"),
        "incident_description": incident.get("description"),
        "estimated_amount_eur": incident.get("estimated_amount_eur"),
        "policy_id": policy.get("policy_id"),
        "coverage": policy.get("coverage"),
        "deductible_eur": policy.get("deductible_eur")
    }

    missing_fields = [
        field
        for field, value in information.items()
        if value is None or value == ""
    ]

    information["missing_fields"] = missing_fields
    information["extraction_status"] = (
        "success" if not missing_fields else "partial"
    )

    return information


def build_form_evidence(information: dict) -> list:
    """Convert extracted form fields into traceable evidence."""

    if information.get("status") == "error":
        return []

    evidences = []

    source_paths = {
        "claim_id": "/claim_id",
        "declared_at": "/declared_at",
        "incident_date": "/incident/date",
        "incident_location": "/incident/location",
        "incident_description": "/incident/description",
        "estimated_amount_eur": "/incident/estimated_amount_eur",
        "policy_id": "/policy/policy_id",
        "coverage": "/policy/coverage",
        "deductible_eur": "/policy/deductible_eur"
    }

    for field, value in information.items():

        if field not in source_paths:
            continue

        if value is None or value == "":
            continue

        evidence = {
            "evidence_id": f"ev-form-{field.replace('_', '-')}",
            "source_type": "form",
            "source_ref": f"claim.json#{source_paths[field]}",
            "claim": f"{field}: {value}",
            "confidence": 1.0,
            "attributes": {
                "field": field,
                "value": value
            }
        }

        evidences.append(evidence)

    return evidences


if __name__ == "__main__":

    file_path = "data/sample-claim/claim.json"

    information = extract_form_information(file_path)

    if information.get("status") == "error":
        print(information["message"])

    else:
        print("EXTRACTED INFORMATION:")
        print(information)

        evidences = build_form_evidence(information)

        print("\nGENERATED EVIDENCES:")
        for evidence in evidences:
            print(evidence)

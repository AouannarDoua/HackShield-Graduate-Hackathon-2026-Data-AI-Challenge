
import json
from pathlib import Path

from document_loader import identify_document


def load_policy_information(
    file_path: str,
    policy_id: str
) -> dict:
    """Retrieve the insurance policy corresponding to a claim."""

    path = Path(file_path)

    # 1. Validate the policy file
    document = identify_document(str(path))

    if document["status"] != "ready":
        return {
            "status": "error",
            "message": document["message"]
        }

    if document["processing_route"] != "json_extraction":
        return {
            "status": "error",
            "message": "Policy file must be JSON."
        }

    # 2. Load policies
    try:
        policies = json.loads(
            path.read_text(encoding="utf-8")
        )

    except (json.JSONDecodeError, UnicodeDecodeError):
        return {
            "status": "error",
            "message": "Invalid or unreadable policies JSON."
        }

    # 3. Find the matching policy
    for index, policy in enumerate(policies):

        if policy.get("policy_id") == policy_id:

            return {
                "status": "success",
                "policy_index": index,
                "policy_id": policy.get("policy_id"),
                "effective_from": policy.get("effective_from"),
                "effective_to": policy.get("effective_to"),
                "coverage": policy.get("coverage"),
                "deductible_eur": policy.get("deductible_eur")
            }

    return {
        "status": "error",
        "message": f"Policy not found: {policy_id}"
    }



def build_policy_evidence(
    policy_information: dict,
    file_path: str
) -> list:
    """Convert policy information into traceable evidence."""

    if policy_information.get("status") != "success":
        return []

    path = Path(file_path)
    policy_index = policy_information["policy_index"]

    field_mapping = {
        "policy_id": "policy_id",
        "policy_effective_from": "effective_from",
        "policy_effective_to": "effective_to",
        "policy_coverages": "coverage",
        "policy_deductible_eur": "deductible_eur"
    }

    evidences = []

    for field, source_field in field_mapping.items():
        value = policy_information.get(source_field)

        if value is None or value == "":
            continue

        if field == "policy_id":
            claim_text = f"The policy identifier is {value}."

        elif field == "policy_effective_from":
            claim_text = f"The policy becomes effective on {value}."

        elif field == "policy_effective_to":
            claim_text = f"The policy expires on {value}."

        elif field == "policy_coverages":
            coverage_text = (
                ", ".join(str(item) for item in value)
                if isinstance(value, list)
                else str(value)
            )
            claim_text = (
                f"The policy includes the following coverages: "
                f"{coverage_text}."
            )

        elif field == "policy_deductible_eur":
            claim_text = f"The policy deductible is {value} EUR."

        else:
            claim_text = f"{field.replace('_', ' ').capitalize()}: {value}."

        evidences.append({
            "evidence_id": f"ev-policy-{field.replace('_', '-')}",
            "source_type": "contract",
            "source_ref": (
                f"{path.name}#/{policy_index}/{source_field}"
            ),
            "claim": claim_text,
            "confidence": 1.0,
            "attributes": {
                "field": field,
                "value": value
            }
        })

    return evidences

    evidences = []

    for field, source_field in field_mapping.items():

        value = policy_information.get(source_field)

        if value is None or value == "":
            continue

        evidences.append({
            "evidence_id": f"ev-policy-{field.replace('_', '-')}",
            "source_type": "contract",
            "source_ref": (
                f"{path.name}#/{policy_index}/{source_field}"
            ),
            "claim": f"{field}: {value}",
            "confidence": 1.0,
            "attributes": {
                "field": field,
                "value": value
            }
        })

    return evidences


if __name__ == "__main__":

    policy_path = "data/synthetic-dataset/policies.json"

    test_policy_ids = [
        "POL-SYN-AUTO-001",
        "POL-SYN-AUTO-002",
        "POL-SYN-AUTO-003",
        "POL-SYN-AUTO-004"
    ]

    for policy_id in test_policy_ids:

        information = load_policy_information(
            policy_path,
            policy_id
        )

        print(f"\nPolicy: {policy_id}")
        print("Information:", information)

        if information["status"] == "success":

            evidences = build_policy_evidence(
                information,
                policy_path
            )

            print("Generated policy evidences:")

            for evidence in evidences:
                print(evidence["evidence_id"])

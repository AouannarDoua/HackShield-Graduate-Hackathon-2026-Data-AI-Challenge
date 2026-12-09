
import json
from pathlib import Path

from document_loader import identify_document
from text_extractor import extract_text
from information_extractor import extract_information

from form_extractor import (
    extract_form_information,
    build_form_evidence
)

from contract_rag import (
    retrieve_clauses,
    build_contract_evidence
)

from consistency_checker import check_consistency


ALLOWED_SOURCE_TYPES = {
    "form", "image", "pdf", "audio", "contract"
}


def build_document_evidence(
    information: dict,
    file_path: str,
    source_type: str = "pdf"
) -> list:
    """Build traceable evidence items from extracted document information."""

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        return []

    if source_type not in ALLOWED_SOURCE_TYPES:
        raise ValueError(f"Unsupported source type: {source_type}")

    if information.get("extraction_status") == "error":
        return []

    field_labels = {
        "reference": "Document reference",
        "vehicle": "Vehicle model",
        "damaged_areas": "Reported damaged areas",
        "total_amount_eur": "Repair estimate amount",
        "document_date": "Repair estimate date"
    }

    evidences = []

    for field, label in field_labels.items():

        if field not in information:
            continue

        value = information[field]

        if value is None or value == "":
            continue

        evidence = {
            "evidence_id": f"ev-{field.replace('_', '-')}",
            "source_type": source_type,
            "source_ref": f"{path.name}#{field}",
            "claim": f"{label}: {value}",
            "confidence": 0.95,
            "attributes": {
                "field": field,
                "value": value
            }
        }

        evidences.append(evidence)

    return evidences


def build_evidence_store(
    claim_id: str,
    form_evidences: list,
    document_evidences: list,
    contract_evidences: list
) -> dict:
    """Combine form, document and contract evidence."""

    all_evidences = (
        form_evidences
        + document_evidences
        + contract_evidences
    )

    evidence_ids = [
        evidence["evidence_id"]
        for evidence in all_evidences
    ]

    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Duplicate evidence IDs detected.")

    return {
        "claim_id": claim_id,
        "domain": "auto",
        "evidences": all_evidences,
        "fraud": {
            "score": 0.0,
            "signals": ["fraud_scoring_pending"]
        },
        "consistency": {
            "status": "ambiguous",
            "issues": ["consistency_check_pending"]
        }
    }


if __name__ == "__main__":

    form_path = "data/sample-claim/claim.json"
    document_path = "data/sample-claim/repair-estimate.pdf"

    contract_path = (
        "data/synthetic-dataset/contracts/"
        "auto-policy-synthetic.md"
    )

    # 1. Identify and validate the form file
    form_document = identify_document(form_path)

    if form_document["status"] != "ready":
        raise RuntimeError(form_document["message"])

    if form_document["processing_route"] != "json_extraction":
        raise RuntimeError(
            "Invalid processing route for claim form."
        )

    print("Form file identified successfully.")

    # 2. Extract form information
    form_information = extract_form_information(form_path)

    if form_information.get("status") == "error":
        raise RuntimeError(form_information["message"])

    form_evidences = build_form_evidence(form_information)

    # 3. Identify and validate the PDF file
    pdf_document = identify_document(document_path)

    if pdf_document["status"] != "ready":
        raise RuntimeError(pdf_document["message"])

    if pdf_document["processing_route"] != "pdf_processing":
        raise RuntimeError(
            "Invalid processing route for repair estimate."
        )

    print("PDF file identified successfully.")

    # 4. Extract PDF text
    text_result = extract_text(document_path)

    if text_result["status"] != "success":
        raise RuntimeError(text_result["message"])

    # 5. Extract structured document information
    document_information = extract_information(
        text_result["content"]
    )

    # 6. Build PDF evidence
    document_evidences = build_document_evidence(
        information=document_information,
        file_path=document_path,
        source_type="pdf"
    )

    # 7. Retrieve relevant contract clauses
    contract_query = (
        f"{form_information.get('coverage', '')} franchise"
    )

    retrieved_clauses = retrieve_clauses(
        query=contract_query,
        contract_path=contract_path,
        top_k=2
    )

    # 8. Convert clauses into contract evidence
    contract_evidences = build_contract_evidence(
        retrieved_clauses=retrieved_clauses,
        contract_path=contract_path
    )

    # 9. Combine all evidence
    evidence_store = build_evidence_store(
        claim_id=form_information["claim_id"],
        form_evidences=form_evidences,
        document_evidences=document_evidences,
        contract_evidences=contract_evidences
    )

    # 10. Run consistency check
    evidence_store["consistency"] = check_consistency(
        evidence_store
    )

    # 11. Save EvidenceStore as JSON
    output_path = Path("results/evidence-store-demo.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(
            evidence_store,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # 12. Display summary
    print("\nEVIDENCE STORE SUMMARY")
    print(f"Claim ID: {evidence_store['claim_id']}")
    print(f"Form evidence: {len(form_evidences)}")
    print(f"PDF evidence: {len(document_evidences)}")
    print(f"Contract evidence: {len(contract_evidences)}")
    print(f"Total evidence: {len(evidence_store['evidences'])}")

    print(
        f"Consistency status: "
        f"{evidence_store['consistency']['status']}"
    )

    print(
        f"Consistency issues: "
        f"{evidence_store['consistency']['issues']}"
    )

    print(f"\nEvidenceStore saved to: {output_path}")

    print("\nFINAL EVIDENCE STORE:")
    print(
        json.dumps(
            evidence_store,
            indent=4,
            ensure_ascii=False
        )
    )

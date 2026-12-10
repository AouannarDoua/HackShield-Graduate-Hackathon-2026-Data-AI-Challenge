import json
import sys
from pathlib import Path

# Agents Vision et Fraude (src/agents) : la racine du depot doit etre importable.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from src.agents.fraud_agent import FraudAgent  # noqa: E402
from src.agents.vision_agent import VisionAgent  # noqa: E402

from consistency_checker import build_test_evidence, check_consistency
from policy_extractor import load_policy_information, build_policy_evidence
from contract_rag import retrieve_clauses, build_contract_evidence
from evidence_validator import validate_evidence_store
from decision_engine import decide_claim

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "synthetic-dataset"
CLAIMS_PATH = DATA_DIR / "claims.json"
POLICIES_PATH = DATA_DIR / "policies.json"
CONTRACT_PATH = DATA_DIR / "contracts" / "auto-policy-synthetic.md"
SCHEMA_PATH = ROOT / "contracts" / "evidence-store.schema.json"
EXPECTED_PATH = DATA_DIR / "expected-results.json"

FORM_LABELS = {
    "incident_date": "Incident date",
    "estimated_amount_eur": "Declared amount",
    "incident_type": "Incident type",
}
FORM_POINTERS = {
    "incident_date": "incident/date",
    "estimated_amount_eur": "estimated_amount_eur",
    "incident_type": "incident/type",
}
DOCUMENT_LABELS = {
    "total_amount_eur": "Repair estimate amount",
    "document_date": "Repair estimate date",
}


def build_schema_compliant_evidence(raw_evidences: list, attachment_report: dict, claim_index: int) -> list:
    """Map extractor observations to typed, traceable AXA-schema evidence."""
    result = []
    sources = attachment_report.get("document_sources", {})
    for item in raw_evidences:
        evidence_id = item["evidence_id"]
        attributes = item["attributes"]
        field, value = attributes["field"], attributes["value"]
        if evidence_id.startswith("ev-form-"):
            if field not in FORM_POINTERS:
                raise ValueError(f"Unknown form field: {field}")
            result.append({
                "evidence_id": evidence_id,
                "source_type": "form",
                "source_ref": f"claims.json#/{claim_index}/{FORM_POINTERS[field]}",
                "claim": f"{FORM_LABELS[field]}: {value}",
                "confidence": 1.0,
                "attributes": {"field": field, "value": value},
            })
        elif evidence_id.startswith("ev-document-"):
            source = sources.get(evidence_id)
            if source is None:
                raise ValueError(f"No provenance record for {evidence_id}")
            path = Path(source["processed_path"]).resolve()
            if path.suffix.lower() != ".pdf" or not path.is_file():
                raise ValueError(f"Not an available PDF source: {path}")
            if field not in DOCUMENT_LABELS:
                raise ValueError(f"Unknown document field: {field}")
            try:
                relative_path = path.relative_to(ROOT).as_posix()
            except ValueError as exc:
                raise ValueError(f"Document outside repository: {path}") from exc
            metadata = {"field": field, "value": value,
                        "original_attachment": source["original_attachment"]}
            if source.get("converted_from"):
                metadata["converted_from"] = source["converted_from"]
                metadata["conversion_verified"] = True
            result.append({
                "evidence_id": evidence_id,
                "source_type": "pdf",
                "source_ref": f"{relative_path}#{field}",
                "claim": f"{DOCUMENT_LABELS[field]}: {value}",
                "confidence": 0.95,  # Heuristic placeholder, not calibrated.
                "attributes": metadata,
            })
        else:
            raise ValueError(f"Unrecognized evidence ID: {evidence_id}")
    return result


def build_claim_evidence_store(claim: dict, claim_index: int) -> tuple:
    base = build_test_evidence(claim, DATA_DIR)
    report = base["attachment_report"]
    claim_evidences = build_schema_compliant_evidence(base["evidences"], report, claim_index)

    policy_information = load_policy_information(str(POLICIES_PATH), claim["policy_id"])
    if policy_information.get("status") != "success":
        raise RuntimeError(f"Policy retrieval failed for {claim['claim_id']}: {policy_information.get('message')}")
    policy_evidences = build_policy_evidence(policy_information, str(POLICIES_PATH))

    temporary_store = {
        "claim_id": claim["claim_id"], "domain": "auto",
        "evidences": claim_evidences + policy_evidences,
        "attachment_report": report,
    }
    consistency = check_consistency(temporary_store)
    incident_type = (claim.get("incident") or {}).get("type")
    if incident_type == "mechanical_failure":
        query = "mechanical failure"
    elif report["missing_required_documents"]:
        query = "missing evidence"
    elif consistency["status"] == "inconsistent":
        query = "collision fraud contradictions"
    elif incident_type == "collision":
        query = "collision deductible"
    else:
        query = str((claim.get("incident") or {}).get("description", ""))

    clauses = retrieve_clauses(query=query, contract_path=str(CONTRACT_PATH), top_k=2)
    if not clauses:
        raise RuntimeError(f"No contract clauses retrieved for {claim['claim_id']}")
    contract_evidences = build_contract_evidence(
        retrieved_clauses=clauses, contract_path=str(CONTRACT_PATH)
    )
    # Vision Agent : une preuve par image jointe (photo -> YOLO, SVG synthetique -> metadonnees).
    vision = get_vision_agent().analyze(claim["claim_id"], report.get("image_attachments", []))
    report["vision_errors"] = vision.errors
    report["vision_latency_ms"] = vision.latency_ms
    image_evidences = vision.evidences

    all_evidences = claim_evidences + policy_evidences + contract_evidences + image_evidences
    ids = [item["evidence_id"] for item in all_evidences]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate evidence IDs in {claim['claim_id']}")

    store = {
        "claim_id": claim["claim_id"],
        "domain": "auto",
        "evidences": all_evidences,
        "fraud": {"score": 0.0, "signals": ["fraud_scoring_pending"]},
        "consistency": consistency,
    }
    # Fraud Agent : score explicable calcule uniquement a partir de l'EvidenceStore.
    store["fraud"] = FraudAgent().fraud_block(store)
    return store, report, clauses


_VISION_AGENT = None


def get_vision_agent() -> VisionAgent:
    """Un seul Vision Agent par execution : le modele YOLO n'est charge qu'une fois."""
    global _VISION_AGENT
    if _VISION_AGENT is None:
        _VISION_AGENT = VisionAgent()
    return _VISION_AGENT


def save_json(data: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")


def compare_with_expected(decision: dict, expected: dict) -> dict:
    missing = set(expected["required_citations"]) - set(decision["citations"])
    checks = {
        "decision": decision["decision"] == expected["coverage_decision"],
        "route": decision["route"] == expected["route"],
        "fraud_risk": decision["fraud_risk"] == expected["fraud_risk"],
        "citations": not missing,
        "citation_validation": decision["citations_valid"],
    }
    return {"passed": all(checks.values()), "checks": checks,
            "missing_citations": sorted(missing)}


def run_pipeline() -> None:
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    expected = {
        item["claim_id"]: item
        for item in json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    }
    all_passed = True
    print("\nVERICLAIM - SYNTHETIC CLAIM PIPELINE")
    for index, claim in enumerate(claims):
        claim_id = claim["claim_id"]
        print(f"\nPROCESSING: {claim_id}")
        try:
            store, report, clauses = build_claim_evidence_store(claim, index)
            # Validate before saving or invoking the decision engine.
            # The existing validator takes file paths, so use a temporary
            # output under our results directory and remove on failure.
            evidence_path = ROOT / "results" / "evidence-stores" / f"{claim_id}-evidence-store.json"
            save_json(store, evidence_path)
            validation = validate_evidence_store(str(evidence_path), str(SCHEMA_PATH))
            if not validation["valid"]:
                print("EvidenceStore INVALID:", validation["errors"])
                all_passed = False
                continue
            if report["processing_errors"] or report["missing_attachments"]:
                print("ATTACHMENT WARNINGS:", report["processing_errors"], report["missing_attachments"])
            decision = decide_claim(evidence_store=store, contract_path=str(CONTRACT_PATH))
            # A valid schema does not mean a complete claim. Never publish an
            # automatic decision when required documentary evidence is missing
            # or extraction failed. Avoid inventing a fraud classification.
            if (report["missing_required_documents"] or report["processing_errors"]
                    or report["missing_attachments"]):
                if decision.get("route") == "automatic":
                    print("SAFETY HOLD: incomplete input; automatic decision withheld")
                    all_passed = False
                    continue
            decision_path = ROOT / "results" / "decisions" / f"{claim_id}-decision.json"
            save_json(decision, decision_path)
            comparison = compare_with_expected(decision, expected[claim_id])
            print("Decision:", decision["decision"], "Route:", decision["route"])
            print("Fraud:", store["fraud"].get("risk_level"), store["fraud"]["score"],
                  "| images:", sum(e["source_type"] == "image" for e in store["evidences"]))
            print("Consistency:", store["consistency"]["status"])
            print("Clauses:", [clause["clause_id"] for clause in clauses])
            print("Checks:", comparison["checks"])
            if not comparison["passed"]:
                all_passed = False
        except (KeyError, ValueError, TypeError, RuntimeError, OSError) as exc:
            print(f"PROCESSING FAILED for {claim_id}: {exc}")
            all_passed = False
    print("\nALL CLAIMS MATCH EXPECTED RESULTS." if all_passed
          else "SOME CLAIMS NEED ATTENTION; SEE DETAILS ABOVE.")


if __name__ == "__main__":
    run_pipeline()


import json
import sys
from pathlib import Path

# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.audio_agent import AudioAgent, audio_refs_from_claim
from src.agents.fraud_agent import FraudAgent
from src.agents.vision_agent import (
    VisionAgent,
    image_refs_from_claim,
)

from consistency_checker import (
    build_test_evidence,
    check_consistency,
)

from policy_extractor import (
    load_policy_information,
    build_policy_evidence,
)
from contract_rag_relationships import (
    retrieve_clauses_with_relationships,
    build_relationship_aware_contract_evidence,
)




from evidence_validator import validate_evidence_store
from decision_engine import decide_claim


DATA_DIR = ROOT / "data" / "synthetic-dataset"
CLAIMS_PATH = DATA_DIR / "claims.json"
POLICIES_PATH = DATA_DIR / "policies.json"

CONTRACT_PATH = (
    DATA_DIR / "contracts" / "auto-policy-synthetic.md"
)

SCHEMA_PATH = ROOT / "contracts" / "evidence-store.schema.json"

EXPECTED_PATH = DATA_DIR / "expected-results.json"


# ============================================================
# EVIDENCE MAPPING
# ============================================================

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
    "damaged_areas": "Repair estimate damaged areas",
}


def build_schema_compliant_evidence(
    raw_evidences: list,
    attachment_report: dict,
    claim_index: int,
) -> list:
    """
    Map extracted observations to AXA EvidenceStore evidence.

    Preserve field/value attributes for Document AI and Decision Engine.
    Add direct aliases required by FraudAgent.
    """

    result = []
    sources = attachment_report.get("document_sources", {})

    for item in raw_evidences:

        evidence_id = item["evidence_id"]
        attributes = item["attributes"]

        field = attributes["field"]
        value = attributes["value"]

        # ----------------------------------------------------
        # FORM EVIDENCE
        # ----------------------------------------------------

        if evidence_id.startswith("ev-form-"):

            if field not in FORM_POINTERS:
                raise ValueError(
                    f"Unknown form field: {field}"
                )

            form_attributes = {
                "field": field,
                "value": value,
                field: value,
            }

            # FraudAgent expects declared_amount_eur.
            if field == "estimated_amount_eur":
                form_attributes["declared_amount_eur"] = value

            result.append({
                "evidence_id": evidence_id,
                "source_type": "form",
                "source_ref": (
                    f"claims.json#/{claim_index}/"
                    f"{FORM_POINTERS[field]}"
                ),
                "claim": f"{FORM_LABELS[field]}: {value}",
                "confidence": 1.0,
                "attributes": form_attributes,
            })

        # ----------------------------------------------------
        # PDF EVIDENCE
        # ----------------------------------------------------

        elif evidence_id.startswith("ev-document-"):

            source = sources.get(evidence_id)

            if source is None:
                raise ValueError(
                    f"No provenance record for {evidence_id}"
                )

            path = Path(source["processed_path"]).resolve()

            if path.suffix.lower() != ".pdf" or not path.is_file():
                raise ValueError(
                    f"Not an available PDF source: {path}"
                )

            if field not in DOCUMENT_LABELS:
                raise ValueError(
                    f"Unknown document field: {field}"
                )

            try:
                relative_path = path.relative_to(ROOT).as_posix()
            except ValueError as exc:
                raise ValueError(
                    f"Document outside repository: {path}"
                ) from exc

            metadata = {
                "field": field,
                "value": value,
                "original_attachment": source["original_attachment"],
            }

            # Direct aliases required by FraudAgent.
            if field == "total_amount_eur":

                metadata["estimate_amount_eur"] = value

            elif field == "document_date":

                metadata["estimate_date"] = value

            elif field == "damaged_areas":

                metadata["estimate_zone"] = (
                    ", ".join(value)
                    if isinstance(value, list)
                    else str(value)
                )

            if source.get("converted_from"):

                metadata["converted_from"] = source["converted_from"]
                metadata["conversion_verified"] = True

            result.append({
                "evidence_id": evidence_id,
                "source_type": "pdf",
                "source_ref": f"{relative_path}#{field}",
                "claim": f"{DOCUMENT_LABELS[field]}: {value}",
                "confidence": 0.95,
                "attributes": metadata,
            })

        else:

            raise ValueError(
                f"Unrecognized evidence ID: {evidence_id}"
            )

    return result


# ============================================================
# CONSISTENCY MERGING
# ============================================================

def merge_consistency_results(
    document_consistency: dict,
    fraud_consistency: dict,
) -> dict:
    """
    Merge Document AI and FraudAgent consistency findings.

    Priority:
        inconsistent > ambiguous > consistent
    """

    document_issues = document_consistency.get("issues", [])
    fraud_issues = fraud_consistency.get("issues", [])

    merged_issues = list(dict.fromkeys(
        document_issues + fraud_issues
    ))

    statuses = [
        document_consistency.get("status", "consistent"),
        fraud_consistency.get("status", "consistent"),
    ]

    if "inconsistent" in statuses:
        merged_status = "inconsistent"

    elif "ambiguous" in statuses:
        merged_status = "ambiguous"

    else:
        merged_status = "consistent"

    missing_checks = document_consistency.get(
        "missing_checks", []
    )

    return {
        "status": merged_status,
        "issues": merged_issues,
        "missing_checks": missing_checks,
    }


# ============================================================
# CLAIM EVIDENCE STORE CONSTRUCTION
# ============================================================

def build_claim_evidence_store(
    claim: dict,
    claim_index: int,
) -> tuple:

    # --------------------------------------------------------
    # 1. EXTRACT CLAIM AND DOCUMENT EVIDENCE
    # --------------------------------------------------------

    base = build_test_evidence(claim, DATA_DIR)

    report = base["attachment_report"]

    claim_evidences = build_schema_compliant_evidence(
        base["evidences"],
        report,
        claim_index,
    )

    # --------------------------------------------------------
    # 2. VISION AGENT: IMAGE ANALYSIS
    # --------------------------------------------------------

    image_refs = image_refs_from_claim(claim)

    report["vision"] = {
        "images": image_refs,
        "latency_ms": 0,
        "errors": [],
    }

    if image_refs:

        try:
            vision_agent = VisionAgent()

            vision_result = vision_agent.analyze(
                claim_id=claim["claim_id"],
                image_refs=image_refs,
                base_dir=DATA_DIR,
            )

            # VisionAgent already returns schema-compliant evidence.
            claim_evidences.extend(
                vision_result.evidences
            )

            report["vision"]["latency_ms"] = (
                vision_result.latency_ms
            )

            report["vision"]["errors"] = (
                vision_result.errors
            )

            # Keep image-processing errors visible.
            # The safety hold below prevents automatic decisions
            # when image processing is incomplete.
            for error in vision_result.errors:

                report["processing_errors"].append({
                    "file": error.get(
                        "source_ref",
                        "image",
                    ),
                    "code": error.get(
                        "code",
                        "vision_error",
                    ),
                    "message": error.get(
                        "detail",
                        "Vision analysis failed",
                    ),
                })

        except Exception as exc:

            error = {
                "file": "vision_agent",
                "code": "vision_agent_failure",
                "message": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }

            report["vision"]["errors"].append(error)
            report["processing_errors"].append(error)
    # Backward-compatible aliases: available even when there are no images.
    report["vision_errors"] = report["vision"]["errors"]
    report["vision_latency_ms"] = report["vision"]["latency_ms"]

    # --------------------------------------------------------
    # 2b. AUDIO AGENT: SPOKEN STATEMENT (content of the words only)
    # --------------------------------------------------------

    audio_refs = audio_refs_from_claim(claim)
    report["audio"] = {"files": audio_refs, "latency_ms": 0, "errors": []}

    if audio_refs:
        try:
            audio_result = AudioAgent().analyze(
                claim_id=claim["claim_id"],
                audio_refs=audio_refs,
                base_dir=DATA_DIR,
            )
            claim_evidences.extend(audio_result.evidences)
            report["audio"]["latency_ms"] = audio_result.latency_ms
            report["audio"]["errors"] = audio_result.errors
            for error in audio_result.errors:
                report["processing_errors"].append({
                    "file": error.get("source_ref", "audio"),
                    "code": error.get("code", "audio_error"),
                    "message": error.get("detail", "Audio analysis failed"),
                })
        except Exception as exc:
            error = {"file": "audio_agent", "code": "audio_agent_failure", "message": f"{type(exc).__name__}: {exc}"}
            report["audio"]["errors"].append(error)
            report["processing_errors"].append(error)


    # --------------------------------------------------------
    # 3. LOAD POLICY INFORMATION
    # --------------------------------------------------------

    policy_information = load_policy_information(
        str(POLICIES_PATH),
        claim["policy_id"],
    )

    if policy_information.get("status") != "success":

        raise RuntimeError(
            f"Policy retrieval failed for {claim['claim_id']}: "
            f"{policy_information.get('message')}"
        )

    policy_evidences = build_policy_evidence(
        policy_information,
        str(POLICIES_PATH),
    )

    # --------------------------------------------------------
    # 4. ADD FRAUD AGENT POLICY ALIASES
    # --------------------------------------------------------

    policy_aliases = {
        "policy_effective_from": "effective_from",
        "policy_effective_to": "effective_to",
        "policy_coverages": "coverage",
        "policy_deductible_eur": "deductible_eur",
    }

    for evidence in policy_evidences:

        field = evidence["attributes"]["field"]

        if field in policy_aliases:

            evidence["attributes"][
                policy_aliases[field]
            ] = evidence["attributes"]["value"]

    # --------------------------------------------------------
    # 5. DETERMINE WHETHER THE INCIDENT IS COVERED
    # --------------------------------------------------------

    coverage = policy_information.get("coverage") or []

    incident_type = (
        claim.get("incident") or {}
    ).get("type")

    incident_covered = None

    if incident_type == "collision":

        incident_covered = (
            "collision_damage" in coverage
        )

    elif incident_type == "mechanical_failure":

        # C-02 excludes mechanical failure without
        # an insured collision in this synthetic contract.
        incident_covered = False

    if incident_covered is not None:

        policy_evidences.append({
            "evidence_id": "ev-policy-incident-covered",
            "source_type": "contract",
            "source_ref": (
                f"{POLICIES_PATH.name}#/"
                f"{policy_information['policy_index']}/coverage"
            ),
            "claim": f"Incident covered: {incident_covered}",
            "confidence": 1.0,
            "attributes": {
                "incident_covered": incident_covered,
            },
        })

    # --------------------------------------------------------
    # 6. INITIAL EVIDENCE STORE
    # --------------------------------------------------------

    temporary_store = {
        "claim_id": claim["claim_id"],
        "domain": "auto",
        "evidences": (
            claim_evidences + policy_evidences
        ),
        "attachment_report": report,
    }

    document_consistency = check_consistency(
        temporary_store
    )

    # --------------------------------------------------------
    # 7. SELECT CONTRACT RETRIEVAL QUERY
    # --------------------------------------------------------

    incident_type = (
        claim.get("incident") or {}
    ).get("type")

    if incident_type == "mechanical_failure":

        query = "mechanical failure"

    elif (
        report["missing_required_documents"]
        or report.get("missing_attachments")
        or report.get("processing_errors")
        or report.get("vision_errors")
    ):

        # Piece manquante, illisible ou image inexploitable : la clause
        # applicable est C-03 (revue humaine), quel que soit le type de piece.
        query = "missing evidence"

    elif document_consistency["status"] == "inconsistent":

        query = "collision fraud contradictions"

    elif incident_type == "collision":

        query = "collision deductible"

    else:

        query = str(
            (claim.get("incident") or {}).get(
                "description",
                "",
            )
        )

    # --------------------------------------------------------
    # 8. RETRIEVE CONTRACT CLAUSES
    # --------------------------------------------------------

    retrieved_clauses = retrieve_clauses_with_relationships(
        query=query,
        contract_path=str(CONTRACT_PATH),
        top_k=2,
    )

    if not retrieved_clauses:
        # Aucun passage pertinent (ex. type d'incident hors contrat) : on ne
        # plante pas, on se replie sur la clause de revue humaine (C-03) et
        # l'echec reste observable dans le rapport.
        report.setdefault("processing_errors", []).append({
            "code": "extraction_failed",
            "stage": "contract_rag",
            "detail": f"No clause retrieved for query {query!r}; fallback to 'missing evidence' (C-03).",
        })
        query = "missing evidence"
        retrieved_clauses = retrieve_clauses_with_relationships(
            query=query,
            contract_path=str(CONTRACT_PATH),
            top_k=2,
        )

    if not retrieved_clauses:
        raise RuntimeError(
            f"No contract clauses retrieved for {claim['claim_id']}"
        )

    contract_evidences = build_relationship_aware_contract_evidence(
        retrieved_clauses,
        str(CONTRACT_PATH),
    )


    # --------------------------------------------------------
    # 9. COMBINE ALL EVIDENCE
    # --------------------------------------------------------

    all_evidences = (
        claim_evidences
        + policy_evidences
        + contract_evidences
    )

    evidence_ids = [
        evidence["evidence_id"]
        for evidence in all_evidences
    ]

    if len(evidence_ids) != len(set(evidence_ids)):

        raise ValueError(
            f"Duplicate evidence IDs in {claim['claim_id']}"
        )

    # --------------------------------------------------------
    # 10. BUILD INITIAL EVIDENCE STORE
    # --------------------------------------------------------

    store = {
        "claim_id": claim["claim_id"],
        "domain": "auto",
        "evidences": all_evidences,
        "fraud": {
            "score": 0.0,
            "signals": [],
        },
        "consistency": document_consistency,
    }

    # --------------------------------------------------------
    # 11. RUN FRAUD AGENT
    # --------------------------------------------------------

    fraud_agent = FraudAgent()

    store = fraud_agent.apply(store)

    # --------------------------------------------------------
    # 12. MERGE DOCUMENT AI AND FRAUD AGENT RESULTS
    # --------------------------------------------------------

    fraud_consistency = store["consistency"]

    store["consistency"] = merge_consistency_results(
        document_consistency,
        fraud_consistency,
    )

    # --------------------------------------------------------
    # 13. CONTRADICTIONS FOUND ONLY BY THE FRAUD AGENT
    # --------------------------------------------------------
    # A contradiction seen by the Fraud Agent but not by the document
    # checks (e.g. the audio statement against the form) leads the
    # decision engine to cite C-04: retrieve it so the citation is valid.

    present = {e["evidence_id"] for e in store["evidences"]}
    fraud_contradiction = (
        store["fraud"].get("risk_level") in {"medium", "high"}
        or store["consistency"].get("status") == "inconsistent"
    )
    if fraud_contradiction and "ev-contract-c-04" not in present:
        extra_clauses = retrieve_clauses_with_relationships(
            query="collision fraud contradictions",
            contract_path=str(CONTRACT_PATH),
            top_k=2,
        )
        for evidence in build_relationship_aware_contract_evidence(extra_clauses, str(CONTRACT_PATH)):
            if evidence["evidence_id"] not in present:
                store["evidences"].append(evidence)
                present.add(evidence["evidence_id"])
        retrieved_clauses = list(retrieved_clauses) + [
            c for c in extra_clauses if c not in retrieved_clauses
        ]

    return store, report, retrieved_clauses

# ============================================================
# JSON UTILITIES
# ============================================================

def save_json(data: dict, output_path: Path) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# EXPECTED RESULTS VALIDATION
# ============================================================

def compare_with_expected(
    decision: dict,
    expected: dict,
) -> dict:

    missing = (
        set(expected["required_citations"])
        - set(decision["citations"])
    )

    checks = {
        "decision": (
            decision["decision"]
            == expected["coverage_decision"]
        ),

        "route": (
            decision["route"]
            == expected["route"]
        ),

        "fraud_risk": (
            decision["fraud_risk"]
            == expected["fraud_risk"]
        ),

        "citations": not missing,

        "citation_validation": (
            decision["citations_valid"]
        ),
    }

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "missing_citations": sorted(missing),
    }


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline() -> None:

    claims = json.loads(
        CLAIMS_PATH.read_text(encoding="utf-8")
    )

    expected = {
        item["claim_id"]: item
        for item in json.loads(
            EXPECTED_PATH.read_text(encoding="utf-8")
        )
    }

    all_passed = True

    print("\nVERICLAIM - SYNTHETIC CLAIM PIPELINE")

    for index, claim in enumerate(claims):

        claim_id = claim["claim_id"]

        print(f"\nPROCESSING: {claim_id}")

        try:

            # ------------------------------------------------
            # 1. BUILD EVIDENCE STORE
            # ------------------------------------------------

            store, report, clauses = (
                build_claim_evidence_store(
                    claim,
                    index,
                )
            )

            # ------------------------------------------------
            # 2. SAVE EVIDENCE STORE
            # ------------------------------------------------

            evidence_path = (
                ROOT
                / "results"
                / "evidence-stores"
                / f"{claim_id}-evidence-store.json"
            )

            save_json(
                store,
                evidence_path,
            )

            # ------------------------------------------------
            # 3. VALIDATE EVIDENCE STORE
            # ------------------------------------------------

            validation = validate_evidence_store(
                str(evidence_path),
                str(SCHEMA_PATH),
            )

            if not validation["valid"]:

                print(
                    "EvidenceStore INVALID:",
                    validation["errors"],
                )

                all_passed = False
                continue

            # ------------------------------------------------
            # 4. DISPLAY ATTACHMENT WARNINGS
            # ------------------------------------------------

            if (
                report["processing_errors"]
                or report["missing_attachments"]
            ):

                print(
                    "ATTACHMENT WARNINGS:",
                    report["processing_errors"],
                    report["missing_attachments"],
                )

            # ------------------------------------------------
            # 5. RUN DECISION ENGINE
            # ------------------------------------------------

            decision = decide_claim(
                evidence_store=store,
                contract_path=str(CONTRACT_PATH),
            )

            # ------------------------------------------------
            # 6. SAFETY HOLD
            # ------------------------------------------------

            if (
                report["missing_required_documents"]
                or report["processing_errors"]
                or report["missing_attachments"]
            ):

                if decision.get("route") == "automatic":

                    print(
                        "SAFETY HOLD: incomplete input; "
                        "automatic decision withheld"
                    )

                    all_passed = False
                    continue

            # ------------------------------------------------
            # 7. SAVE DECISION
            # ------------------------------------------------

            decision_path = (
                ROOT
                / "results"
                / "decisions"
                / f"{claim_id}-decision.json"
            )

            save_json(
                decision,
                decision_path,
            )

            # ------------------------------------------------
            # 8. COMPARE WITH EXPECTED RESULTS
            # ------------------------------------------------

            comparison = compare_with_expected(
                decision,
                expected[claim_id],
            )

            # ------------------------------------------------
            # 9. DISPLAY RESULTS
            # ------------------------------------------------

            print(
                "Decision:",
                decision["decision"],
                "Route:",
                decision["route"],
            )

            print(
                "Fraud score:",
                store["fraud"]["score"],
            )

            print(
                "Fraud risk:",
                store["fraud"].get("risk_level"),
            )

            print(
                "Fraud signals:",
                store["fraud"]["signals"],
            )

            print(
                "Vision images:",
                len(report["vision"]["images"]),
            )

            print(
                "Vision latency:",
                report["vision"]["latency_ms"],
                "ms",
            )

            print(
                "Vision errors:",
                report["vision"]["errors"],
            )

            print(
                "Consistency:",
                store["consistency"]["status"],
            )

            print(
                "Clauses:",
                [
                    clause["clause_id"]
                    for clause in clauses
                ],
            )

            print(
                "Checks:",
                comparison["checks"],
            )

            if not comparison["passed"]:
                all_passed = False

        except (
            KeyError,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
        ) as exc:

            print(
                f"PROCESSING FAILED for {claim_id}: {exc}"
            )

            all_passed = False

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print(
        "\nALL CLAIMS MATCH EXPECTED RESULTS."
        if all_passed
        else "\nSOME CLAIMS NEED ATTENTION; SEE DETAILS ABOVE."
    )


if __name__ == "__main__":
    run_pipeline()

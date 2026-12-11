
import hashlib
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from document_loader import identify_document
from text_extractor import extract_text
from information_extractor import extract_information


def _normalize_text(text: str) -> str:
    """Ignore whitespace differences, not differences in actual words/numbers."""
    return re.sub(r"\s+", " ", text).strip()


def _evidence_id(path: Path, field: str) -> str:
    # Include resolved path to avoid collisions between same-stem attachments.
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
    safe_field = re.sub(r"[^a-z0-9-]+", "-", field.lower().replace("_", "-"))
    return f"ev-document-{digest}-{safe_field}"


def extract_evidence_values(evidence_store: dict) -> dict:
    """Return all observations per field; never overwrite contradictory evidence."""
    values = defaultdict(list)

    for evidence in evidence_store.get("evidences", []):
        attributes = evidence.get("attributes") or {}
        field = attributes.get("field")

        if field:
            values[field].append({
                "value": attributes.get("value"),
                "evidence_id": evidence.get("evidence_id"),
            })

    return dict(values)


def check_consistency(evidence_store: dict) -> dict:
    """Compare form observations with all documentary observations."""
    values = extract_evidence_values(evidence_store)

    issues = []
    missing_checks = []

    def compare(field_a, field_b, converter, mismatch, invalid_label):
        a_items = values.get(field_a, [])
        b_items = values.get(field_b, [])

        if not a_items or not b_items:
            missing_checks.append(f"{mismatch}_unavailable")
            return

        for a in a_items:
            for b in b_items:
                try:
                    av = converter(a["value"])
                    bv = converter(b["value"])
                except (ValueError, TypeError, OverflowError):
                    if invalid_label not in missing_checks:
                        missing_checks.append(invalid_label)
                    continue

                is_mismatch = (
                    abs(av - bv) > 0.01
                    if mismatch == "amount_comparison"
                    else bv < av
                )

                if is_mismatch:
                    issues.append(
                        f"{'Amount mismatch' if mismatch == 'amount_comparison' else 'Repair estimate date precedes incident date'}: "
                        f"{a['value']} vs {b['value']}. "
                        f"Evidence: {a['evidence_id']}, {b['evidence_id']}."
                    )

    compare(
        "estimated_amount_eur",
        "total_amount_eur",
        float,
        "amount_comparison",
        "invalid_amount_format",
    )

    compare(
        "incident_date",
        "document_date",
        lambda v: date.fromisoformat(str(v)),
        "date_comparison",
        "invalid_date_format",
    )

    # Conflicting documentary observations are also contradictions,
    # even when neither is the form's declared value.
    for field in ("total_amount_eur", "document_date"):
        observations = values.get(field, [])

        for index, left in enumerate(observations):
            for right in observations[index + 1:]:
                if str(left["value"]) != str(right["value"]):
                    issues.append(
                        f"Conflicting {field}: {left['value']} vs {right['value']}. "
                        f"Evidence: {left['evidence_id']}, {right['evidence_id']}."
                    )

    report = evidence_store.get("attachment_report") or {}

    if report.get("missing_required_documents"):
        missing_checks.append("required_document_unavailable")

    if report.get("missing_attachments") or report.get("processing_errors"):
        missing_checks.append("attachment_processing_incomplete")

    return {
        "status": (
            "inconsistent"
            if issues
            else "ambiguous"
            if missing_checks
            else "consistent"
        ),
        "issues": issues,
        "missing_checks": list(dict.fromkeys(missing_checks)),
    }


def build_test_evidence(claim: dict, claims_directory: Path) -> dict:
    """Extract form data and verified PDF evidence without altering attachments.

    TXT is an internal input format. It can yield schema-compatible document
    evidence only through a sibling PDF whose extracted text matches the TXT.
    """
    claims_directory = Path(claims_directory).resolve()

    evidences = []

    report = {
        "processed_documents": [],
        "image_attachments": [],
        "missing_attachments": [],
        "missing_required_documents": [],
        "processing_errors": [],
        "document_sources": {},
    }

    incident = claim.get("incident") or {}

    for field, value in {
        "incident_date": incident.get("date"),
        "estimated_amount_eur": claim.get("estimated_amount_eur"),
        "incident_type": incident.get("type"),
    }.items():

        if value is not None:
            evidences.append({
                "evidence_id": f"ev-form-{field.replace('_', '-')}",
                "attributes": {
                    "field": field,
                    "value": value,
                },
            })

    repair_estimate_found = False
    seen_documents = set()

    for attachment in claim.get("attachments", []):
        original = (claims_directory / attachment).resolve()
        identified = identify_document(str(original))

        if identified.get("status") != "ready":
            report["missing_attachments"].append({
                "file": attachment,
                "message": identified.get("message", "Unavailable"),
            })
            continue

        route = identified["processing_route"]

        if route == "image_processing":
            report["image_attachments"].append(str(original))
            continue

        if route == "audio_processing":
            # Analysee par l'Audio Agent (src/agents/audio_agent.py), pas par l'extraction de texte.
            report.setdefault("audio_attachments", []).append(_repo_relative(original))
            continue

        if route not in {"text_extraction", "pdf_processing"}:
            report["processing_errors"].append({
                "file": attachment,
                "message": f"Unsupported processing route: {route}",
            })
            continue

        original_text = extract_text(str(original))

        if original_text.get("status") != "success":
            report["processing_errors"].append({
                "file": attachment,
                "message": original_text.get("message", "Extraction failed"),
            })
            continue

        if not original_text["content"].strip():
            report["processing_errors"].append({
                "file": attachment,
                "message": "Empty document text",
            })
            continue

        source = original
        converted_from = None

        if original.suffix.lower() in {".txt", ".md"}:
            candidate = original.with_suffix(".pdf")

            if not candidate.is_file():
                report["processing_errors"].append({
                    "file": attachment,
                    "message": (
                        "No verified PDF conversion available; "
                        "TXT kept as internal input only"
                    ),
                })
                continue

            converted_text = extract_text(str(candidate))

            if converted_text.get("status") != "success":
                report["processing_errors"].append({
                    "file": attachment,
                    "message": (
                        "PDF conversion unreadable: "
                        + converted_text.get("message", "error")
                    ),
                })
                continue

            if _normalize_text(original_text["content"]) != _normalize_text(
                converted_text["content"]
            ):
                report["processing_errors"].append({
                    "file": attachment,
                    "message": (
                        "PDF conversion text differs from original attachment"
                    ),
                })
                continue

            source = candidate.resolve()
            converted_from = _repo_relative(original)

        elif original.suffix.lower() != ".pdf":
            report["processing_errors"].append({
                "file": attachment,
                "message": "No supported PDF evidence representation",
            })
            continue

        if str(source) in seen_documents:
            continue

        seen_documents.add(str(source))

        # Extract from the actual PDF used, not from the TXT surrogate.
        pdf_result = extract_text(str(source))

        if pdf_result.get("status") != "success":
            report["processing_errors"].append({
                "file": attachment,
                "message": pdf_result.get("message", "PDF extraction failed"),
            })
            continue

        try:
            info = extract_information(pdf_result["content"])
        except (ValueError, TypeError, KeyError) as exc:
            report["processing_errors"].append({
                "file": attachment,
                "message": f"Information extraction failed: {exc}",
            })
            continue

        if (
            info.get("total_amount_eur") is not None
            and info.get("document_date") is not None
        ):
            repair_estimate_found = True

        report["processed_documents"].append(str(source))

        # Include damaged_areas so that the Fraud Agent can inspect
        # the declared repair zone without reopening the raw document.
        for field in (
            "total_amount_eur",
            "document_date",
            "damaged_areas",
        ):
            value = info.get(field)

            if value is None:
                continue

            evidence_id = _evidence_id(source, field)

            evidences.append({
                "evidence_id": evidence_id,
                "attributes": {
                    "field": field,
                    "value": value,
                },
            })

            report["document_sources"][evidence_id] = {
                "processed_path": str(source),
                "original_attachment": attachment,
                "converted_from": converted_from,
            }

    if incident.get("type") == "collision" and not repair_estimate_found:
        report["missing_required_documents"].append("repair_estimate")

    return {
        "claim_id": claim["claim_id"],
        "evidences": evidences,
        "attachment_report": report,
    }


if __name__ == "__main__":
    claims_directory = Path("data/synthetic-dataset")

    claims = json.loads(
        (claims_directory / "claims.json").read_text(encoding="utf-8")
    )

    for claim in claims:
        result = build_test_evidence(claim, claims_directory)
        consistency = check_consistency(result)

        print(
            claim["claim_id"],
            consistency["status"],
            result["attachment_report"],
        )


def _repo_relative(path) -> str:
    """Chemin relatif a la racine du depot (pas de chemin absolu ni de nom d'utilisateur dans les sorties)."""
    from pathlib import Path as _P
    p = _P(path).resolve()
    root = _P(__file__).resolve().parents[2]
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.name

"""Deterministic, citation-gated decision rules for VeriClaim OUTLYNX.

The decision engine consumes only the structured EvidenceStore. It never
opens claim attachments or reads raw claim documents/images.

Fraud scores and confidence values in this prototype are transparent rule-based
placeholders, not calibrated probabilities or a trained fraud model.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

try:  # Supports package imports and direct script execution.
    from .citation_validator import validate_citations
except ImportError:  # pragma: no cover - direct script execution
    from citation_validator import validate_citations


def extract_evidence_values(evidence_store: dict) -> dict:
    """Extract structured field values and their supporting evidence IDs.

    When multiple records contain the same field, the last record is retained
    for backwards compatibility. Decision rules should avoid ambiguous duplicate
    fields upstream and the EvidenceStore validator should check duplicates.
    """
    values: dict[str, dict[str, Any]] = {}

    for evidence in evidence_store.get("evidences", []):
        if not isinstance(evidence, dict):
            continue
        attributes = evidence.get("attributes", {})
        if not isinstance(attributes, dict):
            continue
        field = attributes.get("field")
        if isinstance(field, str) and field.strip():
            values[field] = {
                "value": attributes.get("value"),
                "evidence_id": evidence.get("evidence_id"),
            }

    return values


def build_policy_evidence(
    policy: dict,
    source_path: str = "policies.json",
) -> list:
    """Convert policy information into traceable EvidenceStore records.

    Kept as a public helper for compatibility with the existing project code.
    """
    fields = {
        "policy_id": "policy_id",
        "policy_effective_from": "effective_from",
        "policy_effective_to": "effective_to",
        "policy_coverages": "coverage",
        "policy_deductible_eur": "deductible_eur",
    }

    evidences = []
    for field, source_field in fields.items():
        value = policy.get(source_field)
        if value is None:
            continue
        evidences.append(
            {
                "evidence_id": f"ev-policy-{field.replace('_', '-')}",
                "source_type": "contract",
                "source_ref": f"{source_path}#/{source_field}",
                "claim": f"{field}: {value}",
                "confidence": 1.0,
                "attributes": {"field": field, "value": value},
            }
        )

    return evidences


def decide_claim(evidence_store: dict, contract_path: str) -> dict:
    """Return an explainable decision using only EvidenceStore information.

    Every outcome passes through the same citation validator. If validation
    fails, the decision is withheld and routed to human review.
    """
    if not isinstance(evidence_store, dict):
        raise TypeError("evidence_store must be a dictionary")
    if not isinstance(evidence_store.get("claim_id"), str) or not evidence_store["claim_id"].strip():
        raise ValueError("EvidenceStore must contain a non-empty claim_id")

    evidences = evidence_store.get("evidences", [])
    if not isinstance(evidences, list):
        raise ValueError("EvidenceStore 'evidences' must be a list")

    values = extract_evidence_values(evidence_store)
    clause_ids = {
        evidence.get("attributes", {}).get("clause_id")
        for evidence in evidences
        if isinstance(evidence, dict)
        and evidence.get("source_type") == "contract"
        and isinstance(evidence.get("attributes"), dict)
    }

    consistency = evidence_store.get("consistency", {})
    if not isinstance(consistency, dict):
        consistency = {}
    consistency_status = consistency.get("status", "ambiguous")
    consistency_issues = consistency.get("issues", [])
    if not isinstance(consistency_issues, list):
        consistency_issues = [str(consistency_issues)] if consistency_issues else []

    citations: list[str] = []
    fraud_signals: list[str] = []

    # Bloc produit par le Fraud Agent (src/agents/fraud_agent.py), s'il est present.
    # Sans lui, les valeurs historiques ci-dessous restent utilisees (repli).
    fraud_block = evidence_store.get("fraud") if isinstance(evidence_store.get("fraud"), dict) else {}
    agent_risk = fraud_block.get("risk_level")
    agent_score = fraud_block.get("score") if agent_risk else None

    def fraud_score_or(default: float | None) -> float | None:
        return agent_score if agent_score is not None else default

    def add_agent_signal_citations() -> None:
        for detail in fraud_block.get("signal_details", []):
            citations.extend(i for i in detail.get("evidence_ids", []) if isinstance(i, str))

    def add_evidence_citation(field: str) -> None:
        item = values.get(field)
        evidence_id = item.get("evidence_id") if item else None
        if isinstance(evidence_id, str) and evidence_id:
            citations.append(evidence_id)

    def add_clause_citation(clause_id: str) -> None:
        # Always declare the clause the rule depends on. The validator must
        # reject it if the clause or its EvidenceStore record is missing;
        # silently omitting a missing required clause could hide a citation gap.
        citations.append(clause_id)

    def add_available_fields(*fields: str) -> None:
        for field in fields:
            add_evidence_citation(field)

    def get_value(field: str, default: Any = None) -> Any:
        item = values.get(field)
        return item.get("value", default) if item else default

    def make_result(
        decision: str,
        route: str,
        fraud_risk: str,
        fraud_score: float | None,
        eligible_amount: float | int | None,
        confidence: float,
        needs_review: bool,
        explanation: str,
    ) -> dict:
        unique_citations = list(dict.fromkeys(citations))
        citation_check = validate_citations(
            evidence_store=evidence_store,
            citations=unique_citations,
            contract_path=contract_path,
        )

        result = {
            "claim_id": evidence_store["claim_id"],
            "decision": decision,
            "route": route,
            "fraud_risk": fraud_risk,
            "fraud_score": fraud_score,
            "fraud_signals": list(fraud_signals),
            "eligible_amount_eur": eligible_amount,
            "citations": unique_citations,
            "citations_valid": citation_check["valid"],
            "citation_errors": citation_check["errors"],
            "citation_validation_levels": citation_check.get("levels", {}),
            "confidence": confidence,
            "needs_human_review": needs_review,
            "explanation": explanation,
        }

        # Central fail-closed policy: no branch can return an actionable
        # decision if its citations do not pass validation.
        if not citation_check["valid"]:
            result.update(
                {
                    "decision": "undetermined",
                    "route": "human_review",
                    "eligible_amount_eur": None,
                    "confidence": 0.0,
                    "needs_human_review": True,
                }
            )
            result["explanation"] += (
                " Decision withheld because citation validation failed; "
                "human review is required."
            )

        return result

    # 1. Identify incident type.
    incident_type = get_value("incident_type")
    if not isinstance(incident_type, str) or not incident_type.strip():
        add_available_fields("incident_date", "estimated_amount_eur")
        add_clause_citation("C-03")
        return make_result(
            "undetermined", "human_review", "unknown", None, None,
            0.0, True,
            "Incident type is missing. Human review is required.",
        )

    incident_type = incident_type.strip().lower()

    # 2. Mechanical failure exclusion.
    if incident_type == "mechanical_failure":
        add_available_fields("incident_type", "policy_coverages", "incident_date")
        add_clause_citation("C-02")

        coverages = get_value("policy_coverages")
        if not isinstance(coverages, list):
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "Policy coverage information is missing or malformed. "
                "Human review is required.",
            )

        if fraud_block.get("signal_details"):
            fraud_signals.extend(str(s) for s in fraud_block.get("signals", []))
        return make_result(
            "not_covered", "automatic", "low", fraud_score_or(0.05), 0, 0.95, False,
            "Mechanical failure without an insured collision is excluded "
            "from collision_damage coverage under clause C-02.",
        )

    # 3. Check required repair evidence.
    repair_amount = get_value("total_amount_eur")
    document_date = get_value("document_date")
    if repair_amount is None or document_date is None:
        add_available_fields("incident_date", "estimated_amount_eur", "total_amount_eur", "document_date")
        add_clause_citation("C-03")
        return make_result(
            "undetermined", "human_review", "unknown", None, None,
            0.0, True,
            "Repair evidence is missing or incomplete. Human review is "
            "required under clause C-03.",
        )

    # 4a. Score du Fraud Agent : oriente la revue, ne constitue jamais une preuve.
    if agent_risk in {"high", "medium"}:
        add_available_fields(
            "incident_date", "estimated_amount_eur", "total_amount_eur", "document_date"
        )
        add_agent_signal_citations()
        add_clause_citation("C-01")
        add_clause_citation("C-04")
        fraud_signals.extend(str(s) for s in fraud_block.get("signals", []))
        route = "fraud_review" if agent_risk == "high" else "human_review"
        return make_result(
            "undetermined", route, agent_risk, agent_score, None,
            0.0, True,
            f"The Fraud Agent scored {agent_score} ({agent_risk}) from cited contradictions. "
            "A review is required under clause C-04. This is not proof of fraud.",
        )

    # 4b. Material contradictions trigger fraud review, not a fraud finding.
    if incident_type == "collision" and consistency_status == "inconsistent":
        add_available_fields(
            "incident_date", "estimated_amount_eur", "total_amount_eur", "document_date"
        )
        add_clause_citation("C-01")
        add_clause_citation("C-04")
        fraud_signals.extend(str(issue) for issue in consistency_issues)
        return make_result(
            "undetermined", "fraud_review", "high", 0.85, None,
            0.0, True,
            "Material contradictions were detected between the declared "
            "claim and repair evidence. A fraud review is required under "
            "clause C-04. This is not proof of fraud.",
        )

    # Ambiguous evidence must not be treated as a clean automatic claim.
    if incident_type == "collision" and consistency_status == "ambiguous":
        add_available_fields("incident_date", "estimated_amount_eur", "total_amount_eur", "document_date")
        add_clause_citation("C-03")
        return make_result(
            "undetermined", "human_review", "unknown", None, None,
            0.0, True,
            "The available evidence is ambiguous. Human review is required.",
        )

    # 5. Verify collision coverage and policy dates.
    if incident_type == "collision":
        incident_date = get_value("incident_date")
        effective_from = get_value("policy_effective_from")
        effective_to = get_value("policy_effective_to")
        coverages = get_value("policy_coverages")
        deductible = get_value("policy_deductible_eur")

        # Add supporting references before all policy-validation branches.
        add_available_fields(
            "incident_date", "policy_effective_from", "policy_effective_to",
            "policy_coverages", "policy_deductible_eur",
        )
        add_clause_citation("C-01")

        required_values = [incident_date, effective_from, effective_to, coverages, deductible]
        if any(value is None for value in required_values) or not isinstance(coverages, list):
            add_clause_citation("C-03")
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "Insufficient policy information to determine coverage.",
            )

        try:
            incident_day = date.fromisoformat(str(incident_date))
            start_day = date.fromisoformat(str(effective_from))
            end_day = date.fromisoformat(str(effective_to))
        except (TypeError, ValueError):
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "Invalid policy or incident date. Human review is required.",
            )

        if start_day > end_day:
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "Policy effective dates are inconsistent. Human review is required.",
            )

        if not start_day <= incident_day <= end_day:
            return make_result(
                "not_covered", "automatic", "low", 0.05, 0,
                0.95, False,
                "Incident date falls outside the policy validity period "
                "under clause C-01.",
            )

        if "collision_damage" not in coverages:
            return make_result(
                "not_covered", "automatic", "low", 0.05, 0,
                0.95, False,
                "Collision damage is not included in the policy coverage.",
            )

        # 6. Calculate the eligible repair amount after the deductible.
        declared_amount = get_value("estimated_amount_eur")
        if declared_amount is None:
            add_clause_citation("C-03")
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "The declared repair amount is missing. Human review is required.",
            )

        try:
            repair_amount_number = float(repair_amount)
            declared_amount_number = float(declared_amount)
            deductible_number = float(deductible)
            if min(repair_amount_number, declared_amount_number, deductible_number) < 0:
                raise ValueError("Amounts cannot be negative")
            eligible_amount = round(max(0.0, repair_amount_number - deductible_number), 2)
        except (ValueError, TypeError):
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "Repair amount, declared amount or deductible is invalid. "
                "Human review is required.",
            )

        add_available_fields("estimated_amount_eur", "total_amount_eur", "document_date")
        add_clause_citation("C-05")

        return make_result(
            "covered", "automatic", "low", fraud_score_or(0.05), eligible_amount,
            0.95, False,
            f"Collision damage is covered. Eligible repair amount: "
            f"{repair_amount_number:.2f} EUR minus deductible "
            f"of {deductible_number:.2f} EUR.",
        )

    # 7. Unsupported incident type.
    add_available_fields("incident_type", "incident_date")
    return make_result(
        "undetermined", "human_review", "unknown", None, None,
        0.0, True,
        "Incident type is not supported by the current decision rules. "
        "Human review is required.",
    )

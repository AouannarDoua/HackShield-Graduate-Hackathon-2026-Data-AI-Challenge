"""Deterministic, citation-gated decision rules for VeriClaim OUTLYNX.

The decision engine consumes only the structured EvidenceStore. It never
opens claim attachments or reads raw claim documents/images.

Fraud scores and confidence values in this prototype are transparent rule-based
placeholders, not calibrated probabilities or a trained fraud model.
"""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
from typing import Any

try:  # Supports package imports and direct script execution.
    from .citation_validator import validate_citations
    from .semantic_citation_validator import validate_semantic_support
except ImportError:  # pragma: no cover - direct script execution
    from citation_validator import validate_citations
    from semantic_citation_validator import validate_semantic_support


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
        # Use natural-language evidence claims so the NLI model can compare
        # source statements with atomic hypotheses more reliably.
        if field == "policy_id":
            claim_text = f"The policy identifier is {value}."
        elif field == "policy_effective_from":
            claim_text = f"The policy becomes effective on {value}."
        elif field == "policy_effective_to":
            claim_text = f"The policy expires on {value}."
        elif field == "policy_coverages":
            coverage_text = ", ".join(str(item) for item in value) if isinstance(value, list) else str(value)
            claim_text = f"The policy includes the following coverages: {coverage_text}."
        elif field == "policy_deductible_eur":
            claim_text = f"The policy deductible is {value} EUR."
        else:  # Defensive fallback for future mapped fields.
            claim_text = f"{field.replace('_', ' ').capitalize()}: {value}."

        evidences.append(
            {
                "evidence_id": f"ev-policy-{field.replace('_', '-')}",
                "source_type": "contract",
                "source_ref": f"{source_path}#/{source_field}",
                "claim": claim_text,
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
        semantic_assertions: list[dict[str, Any]] | None = None,
    ) -> dict:
        unique_citations = list(dict.fromkeys(citations))
        citation_check = validate_citations(
            evidence_store=evidence_store,
            citations=unique_citations,
            contract_path=contract_path,
        )

        # NLI is opt-in: existing deterministic results remain unchanged unless
        # RAG_ENABLE_NLI=true. Each assertion must map to its exact evidence.
        nli_enabled = os.getenv("RAG_ENABLE_NLI", "false").strip().lower() in {
            "1", "true", "yes", "on"
        }
        semantic_check: dict[str, Any] = {
            "valid": None,
            "status": "not_run",
            "method": "nli_claim_to_evidence",
            "model": os.getenv("RAG_NLI_MODEL", "facebook/bart-large-mnli"),
            "errors": [],
        }
        if nli_enabled:
            try:
                semantic_check = validate_semantic_support(
                    assertions=semantic_assertions or [],
                    evidence_store=evidence_store,
                )
            except Exception as exc:
                # Model download/load/inference failures must never approve a claim.
                semantic_check = {
                    "valid": False,
                    "status": "human_review",
                    "method": "nli_claim_to_evidence",
                    "model": os.getenv("RAG_NLI_MODEL", "facebook/bart-large-mnli"),
                    "assertions": [],
                    "errors": [f"NLI validation unavailable: {type(exc).__name__}: {exc}"],
                }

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
            "semantic_support_valid": semantic_check.get("valid"),
            "semantic_support_check": semantic_check,
            "decision_assertions": semantic_assertions or [],
            "confidence": confidence,
            "needs_human_review": needs_review,
            "explanation": explanation,
        }

        # Central fail-closed policy: no branch can return an actionable
        # decision if its citations do not pass validation.
        if not citation_check["valid"] or (
            nli_enabled and not semantic_check.get("valid", False)
        ):
            result.update(
                {
                    "decision": "undetermined",
                    "route": "human_review",
                    "eligible_amount_eur": None,
                    "confidence": 0.0,
                    "needs_human_review": True,
                }
            )
            failure_reason = (
                "semantic citation validation failed"
                if citation_check["valid"] and nli_enabled
                else "citation validation failed"
            )
            result["explanation"] += (
                f" Decision withheld because {failure_reason}; "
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
            semantic_assertions=[{
                "assertion_id": "A-MISSING-INCIDENT",
                "text": "Incomplete claim information requires human review.",
                "citation_ids": ["C-03"],
            }],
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
            semantic_assertions=[{
                "assertion_id": "A-MECHANICAL-EXCLUSION",
                "text": "Mechanical failure without an insured collision is excluded from collision_damage coverage.",
                "citation_ids": ["C-02"],
            }],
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
            semantic_assertions=[{
                "assertion_id": "A-REPAIR-EVIDENCE-REQUIREMENT",
                "text": (
                    "The claimant must provide a description of the incident "
                    "and reasonable evidence of the damage."
                ),
                "citation_ids": ["C-03"],
            }],
        )

    # 4a. Score du Fraud Agent : oriente la revue, ne constitue jamais une preuve.
    if agent_risk in {"high", "medium"}:
            add_available_fields(
                "incident_date",
                "estimated_amount_eur",
                "total_amount_eur",
                "document_date",
            )
            add_agent_signal_citations()
            add_clause_citation("C-01")
            add_clause_citation("C-04")

            fraud_signals.extend(
                str(s) for s in fraud_block.get("signals", [])
            )

            # Build atomic, source-grounded assertions for NLI validation.
            evidence_by_id = {
                item.get("evidence_id"): item
                for item in evidence_store.get("evidences", [])
                if isinstance(item, dict)
            }

            semantic_assertions = [
                {
                    "assertion_id": "A-FRAUD-REVIEW-RULE",
                    "text": (
                        "Material contradictions between the declared date, "
                        "the damage description, the repair estimate and "
                        "available history require a fraud review. "
                        "A fraud signal is not, by itself, proof of fraud."
                    ),
                    "citation_ids": ["C-04"],
                }
            ]

            for detail in fraud_block.get("signal_details", []):
                for evidence_id in detail.get("evidence_ids", []):
                    evidence = evidence_by_id.get(evidence_id)

                    if not evidence:
                        continue

                    source_claim = evidence.get("claim")

                    if not isinstance(source_claim, str) or not source_claim.strip():
                        continue

                    semantic_assertions.append({
                         "assertion_id": f"A-SOURCE-{evidence_id}",
                         "text": source_claim,
                         "citation_ids": [evidence_id],
                    })

            route = (
                "fraud_review"
                if agent_risk == "high"
                else "human_review"
            )

            return make_result(
                "undetermined",
                route,
                agent_risk,
                agent_score,
                None,
                0.0,
                True,
                (
                    f"The Fraud Agent scored {agent_score} ({agent_risk}) "
                    "from cited contradictions. "
                    "A review is required under clause C-04. "
                    "This is not proof of fraud."
                ),
                semantic_assertions=semantic_assertions,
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
            semantic_assertions=[{
                "assertion_id": "A-FRAUD-REVIEW",
                "text": "Material contradictions require fraud review and do not by themselves prove fraud.",
                "citation_ids": ["C-04"],
            }],
        )

    # Ambiguous evidence must not be treated as a clean automatic claim.
    if incident_type == "collision" and consistency_status == "ambiguous":
        add_available_fields("incident_date", "estimated_amount_eur", "total_amount_eur", "document_date")
        add_clause_citation("C-03")
        return make_result(
            "undetermined", "human_review", "unknown", None, None,
            0.0, True,
            "The available evidence is ambiguous. Human review is required.",
            semantic_assertions=[{
                "assertion_id": "A-AMBIGUOUS-EVIDENCE",
                "text": "Ambiguous or insufficient evidence requires human review.",
                "citation_ids": ["C-03"],
            }],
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
                semantic_assertions=[{
                    "assertion_id": "A-MISSING-POLICY-INFO",
                    "text": "Insufficient policy information requires human review.",
                    "citation_ids": ["C-03"],
                }],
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
                semantic_assertions=[{
                    "assertion_id": "A-INVALID-DATE",
                    "text": "Invalid or incomplete date information requires human review.",
                    "citation_ids": ["C-03"],
                }],
            )

        if start_day > end_day:
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "Policy effective dates are inconsistent. Human review is required.",
                semantic_assertions=[{
                    "assertion_id": "A-INCONSISTENT-POLICY-DATES",
                    "text": "Inconsistent policy date information requires human review.",
                    "citation_ids": ["C-03"],
                }],
            )

        if not start_day <= incident_day <= end_day:
            return make_result(
                "not_covered", "automatic", "low", 0.05, 0,
                0.95, False,
                "Incident date falls outside the policy validity period "
                "under clause C-01.",
                semantic_assertions=[{
                    "assertion_id": "A-OUTSIDE-POLICY-PERIOD",
                    "text": "Coverage applies only when the incident occurs within the policy validity period.",
                    "citation_ids": ["C-01"],
                }],
            )

        if "collision_damage" not in coverages:
            return make_result(
                "not_covered", "automatic", "low", 0.05, 0,
                0.95, False,
                "Collision damage is not included in the policy coverage.",
                semantic_assertions=[{
                    "assertion_id": "A-COVERAGE-ABSENT",
                    "text": "The policy must include collision_damage coverage for collision damage to be covered.",
                    "citation_ids": ["C-01"],
                }],
            )

        # 6. Calculate the eligible repair amount after the deductible.
        declared_amount = get_value("estimated_amount_eur")
        if declared_amount is None:
            add_clause_citation("C-03")
            return make_result(
                "undetermined", "human_review", "unknown", None, None,
                0.0, True,
                "The declared repair amount is missing. Human review is required.",
                semantic_assertions=[{
                    "assertion_id": "A-MISSING-DECLARED-AMOUNT",
                    "text": "Missing required claim information requires human review.",
                    "citation_ids": ["C-03"],
                }],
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
                semantic_assertions=[{
                    "assertion_id": "A-INVALID-AMOUNTS",
                    "text": "Invalid or incomplete claim evidence requires human review.",
                    "citation_ids": ["C-03"],
                }],
            )

        add_available_fields("estimated_amount_eur", "total_amount_eur", "document_date")
        add_clause_citation("C-05")

        return make_result(
            "covered", "automatic", "low", fraud_score_or(0.05), eligible_amount,
            0.95, False,
            f"Collision damage is covered. Eligible repair amount: "
            f"{repair_amount_number:.2f} EUR minus deductible "
            f"of {deductible_number:.2f} EUR.",
            semantic_assertions=[
                # Atomic source-grounding checks: each assertion is evaluated
                # against the exact EvidenceStore record that supports it.
                # The date-range comparison itself is performed deterministically
                # above; NLI must not be asked to infer it from a single clause.
                {
                    "assertion_id": "A-INCIDENT-DATE",
                    "text": f"Incident date: {incident_date}",
                    "citation_ids": ["ev-form-incident-date"],
                },
                {
                    "assertion_id": "A-POLICY-EFFECTIVE-FROM",
                    "text": f"The policy becomes effective on {effective_from}.",
                    "citation_ids": ["ev-policy-policy-effective-from"],
                },
                {
                    "assertion_id": "A-POLICY-EFFECTIVE-TO",
                    "text": f"The policy expires on {effective_to}.",
                    "citation_ids": ["ev-policy-policy-effective-to"],
                },
                {
                    "assertion_id": "A-COLLISION-COVERAGE-INCLUDED",
                    "text": (
                        "The policy includes the following coverages: "
                        + ", ".join(str(item) for item in coverages)
                        + "."
                    ),
                    "citation_ids": ["ev-policy-policy-coverages"],
                },
                {
                    "assertion_id": "A-COLLISION-CLAUSE",
                    "text": (
                        "Collision damage is covered when the incident occurs "
                        "between the policy effective dates and the reported "
                        "damage is consistent with the declared event."
                    ),
                    "citation_ids": ["C-01"],
                },
                {
                    "assertion_id": "A-DEDUCTIBLE",
                    "text": (
                        "When a covered claim is accepted, the deductible stated "
                        "in the policy is subtracted from the eligible repair amount."
                    ),
                    "citation_ids": ["C-05"],
                },
            ],
        )

    # 7. Unsupported incident type.
    add_available_fields("incident_type", "incident_date")
    return make_result(
        "undetermined", "human_review", "unknown", None, None,
        0.0, True,
        "Incident type is not supported by the current decision rules. "
        "Human review is required.",
    )

"""Optional NLI-based semantic citation support validation.

Validates explicit atomic assertion/citation pairs using the three-class MNLI
head directly. It does not infer citation mappings from free-form explanations.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Callable

DEFAULT_NLI_MODEL = "facebook/bart-large-mnli"
DEFAULT_ENTAILMENT_THRESHOLD = 0.80
DEFAULT_CONTRADICTION_THRESHOLD = 0.70


def _normalise_label(label: Any) -> str | None:
    value = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    if "entail" in value:
        return "entailment"
    if "contradict" in value:
        return "contradiction"
    if value == "neutral" or "neutral" in value:
        return "neutral"
    return None


@lru_cache(maxsize=2)
def _load_predictor(model_name: str) -> Callable[[str, str], dict[str, float]]:
    """Load a sequence-classification NLI model once and expose pair scoring."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Semantic validation requires the optional 'torch' and 'transformers' packages."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    # Use CUDA when available; otherwise CPU. Inference is performed one pair
    # at a time to limit peak memory on modest machines.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    id2label = getattr(model.config, "id2label", {}) or {}
    labels_by_id: dict[int, str] = {}
    for raw_id, raw_label in id2label.items():
        try:
            label_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        normalised = _normalise_label(raw_label)
        if normalised:
            labels_by_id[label_id] = normalised

    # facebook/bart-large-mnli's documented MNLI ordering, used only when
    # Transformers exposes generic LABEL_n names rather than semantic labels.
    if not {"entailment", "contradiction", "neutral"}.issubset(set(labels_by_id.values())):
        if model_name == DEFAULT_NLI_MODEL and int(model.config.num_labels) == 3:
            labels_by_id = {0: "contradiction", 1: "neutral", 2: "entailment"}
        else:
            raise RuntimeError(
                "The selected model does not expose identifiable "
                "entailment/contradiction/neutral labels in config.id2label."
            )

    def predict(premise: str, hypothesis: str) -> dict[str, float]:
        encoded = tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()

        scores = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        for label_id, probability in enumerate(probabilities):
            label = labels_by_id.get(label_id)
            if label is not None:
                scores[label] = float(probability)
        return scores

    return predict


def validate_semantic_support(
    *,
    assertions: list[dict[str, Any]],
    evidence_store: dict[str, Any],
    predictor: Callable[[str, str], dict[str, float]] | None = None,
    model_name: str | None = None,
    entailment_threshold: float | None = None,
    contradiction_threshold: float | None = None,
) -> dict[str, Any]:
    """Validate atomic assertions against their explicitly cited evidence.

    Each assertion must be:
      {"assertion_id": "...", "text": "...", "citation_ids": ["ev-...", "C-01"]}

    For every assertion, at least one cited evidence record must entail it.
    Missing/invalid citations, neutral-only support, or contradiction results
    fail validation. This is an advisory NLI classifier, not legal reasoning.
    """
    entailment_threshold = (
        DEFAULT_ENTAILMENT_THRESHOLD
        if entailment_threshold is None
        else float(entailment_threshold)
    )
    contradiction_threshold = (
        DEFAULT_CONTRADICTION_THRESHOLD
        if contradiction_threshold is None
        else float(contradiction_threshold)
    )
    if not 0.0 <= entailment_threshold <= 1.0:
        raise ValueError("entailment_threshold must be between 0 and 1")
    if not 0.0 <= contradiction_threshold <= 1.0:
        raise ValueError("contradiction_threshold must be between 0 and 1")

    selected_model = model_name or os.getenv("RAG_NLI_MODEL", DEFAULT_NLI_MODEL)

    if not isinstance(assertions, list) or not assertions:
        return {
            "valid": False,
            "status": "human_review",
            "method": "nli_claim_to_evidence",
            "model": selected_model,
            "assertions": [],
            "errors": ["At least one atomic assertion is required."],
        }

    evidences = evidence_store.get("evidences", []) if isinstance(evidence_store, dict) else []
    evidence_by_id = {
        item.get("evidence_id"): item
        for item in evidences
        if isinstance(item, dict) and isinstance(item.get("evidence_id"), str)
    } if isinstance(evidences, list) else {}

    results: list[dict[str, Any]] = []
    errors: list[str] = []

    # Validate the assertion/citation structure before loading a large model.
    prepared: list[tuple[int, Any, str, list[Any]]] = []
    for index, assertion in enumerate(assertions):
        if not isinstance(assertion, dict):
            errors.append(f"Assertion at index {index} must be an object.")
            continue
        assertion_id = assertion.get("assertion_id", f"assertion-{index + 1}")
        text = assertion.get("text")
        citation_ids = assertion.get("citation_ids")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{assertion_id}: assertion text is empty.")
            continue
        if not isinstance(citation_ids, list) or not citation_ids:
            errors.append(f"{assertion_id}: no citation IDs were supplied.")
            continue
        prepared.append((index, assertion_id, text, citation_ids))

    if not prepared:
        return {
            "valid": False,
            "status": "human_review",
            "method": "nli_claim_to_evidence",
            "model": selected_model,
            "assertions": [],
            "errors": errors or ["No valid atomic assertions were supplied."],
        }

    active_predictor = predictor or _load_predictor(selected_model)

    for index, assertion_id, text, citation_ids in prepared:
        comparisons: list[dict[str, Any]] = []
        for citation_id in citation_ids:
            if not isinstance(citation_id, str):
                comparisons.append({
                    "citation_id": repr(citation_id),
                    "status": "invalid_reference",
                })
                continue

            evidence_id = citation_id
            if citation_id.startswith("C-"):
                evidence_id = f"ev-contract-{citation_id.lower()}"
            evidence = evidence_by_id.get(evidence_id)
            if evidence is None:
                comparisons.append({
                    "citation_id": citation_id,
                    "status": "missing_evidence",
                })
                continue

            premise = evidence.get("claim")
            if not isinstance(premise, str) or not premise.strip():
                comparisons.append({
                    "citation_id": citation_id,
                    "status": "invalid_evidence_text",
                })
                continue

            try:
                scores = active_predictor(premise, text)
                entailment = float(scores.get("entailment", scores.get("entailed", 0.0)))
                contradiction = float(
                    scores.get("contradiction", scores.get("contradicted", 0.0))
                )
                neutral = float(scores.get("neutral", 0.0))
            except Exception as exc:
                comparisons.append({
                    "citation_id": citation_id,
                    "status": "model_error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            if entailment >= entailment_threshold:
                status = "entails"
            elif contradiction >= contradiction_threshold:
                status = "contradicts"
            else:
                status = "neutral"

            comparisons.append({
                "citation_id": citation_id,
                "evidence_id": evidence_id,
                "status": status,
                "scores": {
                    "entailment": entailment,
                    "contradiction": contradiction,
                    "neutral": neutral,
                },
            })

        supported = any(item.get("status") == "entails" for item in comparisons)
        if not supported:
            errors.append(
                f"{assertion_id}: no cited evidence sufficiently entails the assertion."
            )

        results.append({
            "assertion_id": assertion_id,
            "text": text,
            "supported": supported,
            "comparisons": comparisons,
        })

    valid = not errors and len(results) == len(assertions)
    return {
        "valid": valid,
        "status": "passed" if valid else "human_review",
        "method": "nli_claim_to_evidence",
        "model": selected_model,
        "thresholds": {
            "entailment": entailment_threshold,
            "contradiction": contradiction_threshold,
        },
        "assertions": results,
        "errors": errors,
        "limitations": [
            "NLI scores are model estimates, not legal conclusions.",
            "Each assertion must be atomic and explicitly mapped to its citations.",
            "Evidence records are evaluated individually; multi-clause reasoning "
            "that requires combining clauses needs a separate structured check.",
            "A failed or unavailable model must lead to human review, not approval.",
        ],
    }

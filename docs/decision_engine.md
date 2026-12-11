
# Decision Engine and Claim Arbitration

## Overview

The Decision Engine is the deterministic arbitration component of VeriClaim.

It transforms validated structured evidence into an insurance claim decision. Its role is to determine whether a claim can be processed automatically or must be routed for additional human or fraud review.

The engine operates on the EvidenceStore rather than directly accessing original claim documents.

This separation makes the final arbitration traceable, reproducible, and easier to audit.

## Objectives

- Evaluate claim eligibility using structured evidence.
- Apply relevant contractual rules.
- Produce deterministic decisions.
- Calculate the eligible repair amount when applicable.
- Route ambiguous or suspicious claims for review.
- Associate decision assertions with verifiable evidence identifiers.
- Prevent arbitration from accessing raw documents.

## Main Components

The arbitration-related implementation includes:

| Component | Responsibility |
|---|---|
| `decision_engine.py` | Applies deterministic claim decision rules. |
| `decision_support_validator.py` | Validates decision-support information. |
| `consistency_checker.py` | Identifies contradictions and ambiguous evidence. |
| `claim_pipeline.py` | Coordinates the claim-processing stages. |
| `evidence_validator.py` | Validates structured evidence before downstream use. |
| `citation_validator.py` | Checks the integrity of cited references. |

## Architecture and Processing Flow

The claim-processing pipeline coordinates the different specialized components.

The general processing sequence is:

1. Receive and validate the incoming claim.
2. Extract information from forms and documents.
3. Analyze attached images when available.
4. Transcribe and analyze oral declarations when available.
5. Build and validate the EvidenceStore.
6. Retrieve relevant contractual clauses.
7. Analyze fraud signals and evidence consistency.
8. Validate citations.
9. Execute deterministic arbitration.
10. Produce the final decision and routing information.

The orchestrator is responsible for coordinating execution, managing errors, and controlling processing stages.

A language model does not dynamically decide which control steps are required.

## EvidenceStore Boundary

The EvidenceStore is the main interface between the specialist agents and the arbitration component.

Specialist agents process the input documents associated with their responsibilities and produce structured evidence.

The Decision Engine receives the validated EvidenceStore and its associated decision-support information.

**The arbitrator does not read raw documents.**

This architectural constraint prevents the final decision component from bypassing the extraction, validation, and traceability mechanisms.

It also makes the decision process reproducible because the same validated evidence and decision inputs should produce the same result.

## Decision Outputs

The prototype distinguishes between three main decision states:

| Decision | Meaning |
|---|---|
| `covered` | The claim satisfies the required coverage conditions based on available evidence. |
| `not_covered` | The claim is excluded or does not satisfy the applicable coverage conditions. |
| `undetermined` | The available evidence is insufficient or contradictory to support a definitive decision. |

The decision is accompanied by a routing value:

| Route | Meaning |
|---|---|
| `automatic` | The claim can proceed through automatic processing. |
| `human_review` | A human reviewer must examine missing, ambiguous, or insufficient evidence. |
| `fraud_review` | A claim requires additional fraud investigation. |

An elevated fraud score is a risk indicator. It is not proof of fraud and must not be treated as an automatic accusation.

## Contractual Decision Rules

The arbitration process uses contractual information retrieved from the insurance policy.

The demonstration contract includes the following important clauses:

| Clause | Decision relevance |
|---|---|
| C-01 | Determines whether collision damage is covered during the policy validity period. |
| C-02 | Defines the mechanical failure exclusion. |
| C-03 | Establishes evidence requirements. |
| C-04 | Supports additional review when fraud-related contradictions are detected. |
| C-05 | Defines deductible application. |

The engine uses the relevant contractual references and evidence identifiers to support its output.

## Eligible Amount Calculation

For an accepted covered claim, the eligible repair amount is calculated by subtracting the contractual deductible from the repair estimate.

The calculation is:

`Eligible amount = Repair estimate - Deductible`

For example, in the official synthetic case CLM-SYN-001:

- Repair estimate: 1,850 EUR
- Deductible: 300 EUR
- Eligible amount: 1,550 EUR

This calculation is supported by the repair estimate and the deductible provision in the policy.

The amount is only calculated when the required evidence and coverage conditions are available.

## Human Review and Fraud Review

The system does not force a definitive decision when the available information is insufficient.

Human review is required in situations such as:

- Missing repair documentation.
- Incomplete or unreadable evidence.
- Ambiguous information.
- Insufficient confidence.
- Contradictions requiring further examination.

Fraud review is used when explainable fraud signals reach the configured high-risk threshold.

The fraud score and its underlying signals remain visible so that a reviewer can understand why the claim was escalated.

A missing document is not interpreted as proof of fraud.

## Citation Traceability

Decision assertions must be supported by existing evidence identifiers or contractual references.

The final output contains citations that allow the reviewer to identify the information supporting the decision.

Before the decision is considered valid, the citation validation mechanism checks reference, provenance, and content integrity.

An invalid citation must not be silently accepted.

The system therefore preserves the relationship between:

- the final decision;
- the evidence used;
- the relevant contractual clause;
- the explanation associated with the result.

## Decision Output Contract

The final decision follows the structure expected by the hackathon evaluation.

An example of the output fields is:

| Field | Description |
|---|---|
| `claim_id` | Identifier of the processed claim. |
| `decision` | Final claim decision. |
| `route` | Processing route. |
| `fraud_score` | Calculated fraud risk score. |
| `fraud_signals` | Explainable signals contributing to the risk score. |
| `eligible_amount_eur` | Eligible repair amount when applicable. |
| `citations` | Evidence and contractual references. |
| `confidence` | Confidence associated with the decision. |
| `needs_human_review` | Indicates whether human review is required. |
| `explanation` | Human-readable explanation of the result. |

The output is also checked against the expected decision structure.

## Blind-Arbiter Principle

One of the important architectural requirements is that the arbitrator must not access raw documents.

The project includes a blind-arbiter test that verifies that the decision component can operate when the original documents are unavailable.

This test helps demonstrate that the arbitration stage depends on structured evidence rather than independently reading the original files.

The separation between document processing and decision-making is a key part of the system's traceability.

## Evaluation

The project evaluates the complete pipeline using the four official synthetic claim cases.

| Case | Expected decision | Expected route |
|---|---|---|
| `CLM-SYN-001` | `covered` | `automatic` |
| `CLM-SYN-002` | `undetermined` | `human_review` |
| `CLM-SYN-003` | `undetermined` | `fraud_review` |
| `CLM-SYN-004` | `not_covered` | Exclusion-based decision |

The evaluation also includes 12 perturbation cases designed to test the behaviour of the pipeline when input information is modified or becomes unreliable.

The automated test suite checks decision behaviour, citation integrity, consistency, and the handling of incomplete or contradictory evidence.

## Error Handling

The arbitration pipeline must preserve observable error states.

Important states include:

- `invalid_input`: invalid or unsupported incoming data;
- `low_quality`: unusable input evidence;
- `extraction_failed`: an extraction component failed;
- `citation_invalid`: a cited reference is not valid;
- `needs_human_review`: additional review is required.

The system must not silently convert an error into a successful claim decision.

## Limitations

- The quality of arbitration depends on the completeness and reliability of the EvidenceStore.
- Incorrect extraction can affect downstream decisions.
- Synthetic evaluation cases do not establish performance on real insurance claims.
- Fraud indicators are risk signals, not proof of fraudulent behaviour.
- Human review remains necessary for ambiguous, incomplete, or high-risk cases.
- The prototype does not replace the judgment of an insurance claims professional.

## Conclusion

The Decision Engine provides a deterministic and traceable arbitration mechanism for VeriClaim.

By operating exclusively on validated structured evidence and contractual references, it separates document interpretation from final decision-making.

Combined with citation validation, consistency analysis, and explainable fraud signals, it produces decisions that can be inspected and justified by a human reviewer.

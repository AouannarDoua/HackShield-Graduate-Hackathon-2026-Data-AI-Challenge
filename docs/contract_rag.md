
# Contract RAG and Citation Validation

## Overview

The Contract RAG module retrieves relevant clauses from insurance policy documents and connects contractual requirements to the evidence collected from an automobile claim.

Its purpose is to ensure that claim decisions are supported by identifiable contractual provisions rather than unsupported textual conclusions.

The module is integrated into the VeriClaim pipeline and provides contractual references to the decision-making components.

## Objectives

- Retrieve relevant clauses from insurance policies.
- Connect contractual clauses to claim evidence.
- Support traceable decision assertions.
- Validate citation references before a decision is accepted.
- Reject citations that are missing, unsupported, or inconsistent with their sources.

## Main Components

The Contract RAG implementation includes:

| Component | Responsibility |
|---|---|
| `contract_rag.py` | Retrieves relevant contractual clauses. |
| `clause_relationships.py` | Handles relationships between clauses and claim information. |
| `contract_rag_relationships.py` | Supports the integration of contractual relationships into retrieval. |
| `citation_validator.py` | Validates citation references. |
| `semantic_citation_validator.py` | Provides additional semantic citation validation capabilities. |

## Contractual Knowledge

The prototype uses synthetic automobile insurance policies and contractual clauses.

The official demonstration contract includes clauses such as:

| Clause | Subject |
|---|---|
| C-01 | Collision damage coverage. |
| C-02 | Mechanical failure exclusion. |
| C-03 | Evidence requirements. |
| C-04 | Fraud review and contradictory information. |
| C-05 | Deductible application. |

These clauses provide the contractual basis for evaluating claim eligibility and determining when additional review is required.

## Retrieval Strategy

The retrieval component identifies clauses relevant to the information available in the claim.

The implementation uses BM25 lexical retrieval as its default retrieval strategy.

Lexical retrieval is useful for matching contractual terminology, claim descriptions, and policy concepts.

Dense embeddings and reranking are optional components and are not enabled by default in the evaluated configuration.

The retrieval process connects relevant contractual provisions with the structured evidence available in the EvidenceStore.

## Evidence and Clause Relationships

Contractual reasoning must preserve the relationship between:

- the claim information;
- the evidence supporting that information;
- the relevant policy clause;
- the resulting decision assertion.

For example, a collision claim can be evaluated against C-01, while the deductible applied to an accepted claim is supported by C-05.

When repair evidence is missing, C-03 can justify routing the claim to human review.

A potential contradiction between claim documents can require review under C-04.

## Citation Validation

Citation validation is a central control in VeriClaim.

A decision must not rely on a citation that cannot be verified.

The citation validation process checks three integrity dimensions.

### 1. Reference integrity

The cited `evidence_id` or contractual reference must exist.

A citation pointing to an unknown evidence entry is rejected.

### 2. Provenance integrity

The evidence must originate from the documents or contractual sources supplied to the claim-processing pipeline.

This prevents an unsupported source from being introduced into the decision.

### 3. Content integrity

The cited reference must correspond to the actual content associated with the source.

A citation cannot be considered valid merely because its identifier exists.

The validation result exposes the following dimensions:

- `reference_integrity`;
- `provenance_integrity`;
- `content_integrity`.

## Fail-Closed Behaviour

The system rejects invalid citations rather than silently accepting them.

When citation validation fails:

- the invalid citation is rejected;
- the validation error remains observable;
- the decision must not proceed as if the citation were valid;
- human review can be required;
- confidence is set to zero in the documented fail-closed behaviour.

This mechanism prevents unsupported contractual claims from being used as valid decision evidence.

## Integration with the Decision Engine

The Contract RAG module provides the contractual references required by the decision-making components.

The Decision Engine consumes structured evidence and validated contractual references.

It does not need to access the original policy files to justify its output.

Each decision assertion must reference the evidence or clause identifiers that support it.

## Evaluation and Testing

The citation validation components are part of the automated test suite.

The tests verify that:

- existing references are accepted;
- missing references are rejected;
- provenance is checked;
- cited content is checked;
- invalid citations do not silently pass validation.

The project also includes citation validation results in the final decision output.

A valid result exposes the three integrity dimensions and allows the reviewer to inspect whether the references are traceable.

## Limitations

- BM25 retrieval depends on lexical correspondence between the query and the contractual text.
- Dense retrieval and reranking are optional and are not part of the default evaluated configuration.
- Semantic relevance does not automatically prove that a clause supports a particular decision.
- Citation validation checks traceability and content correspondence, but does not replace legal interpretation by a qualified professional.
- The prototype uses synthetic insurance policies and does not establish legal validity for real insurance contracts.

## Conclusion

The Contract RAG module connects insurance policy clauses to claim evidence and makes contractual references verifiable.

Combined with citation validation, it helps prevent unsupported claims and provides a traceable basis for the final decision.


# Document AI

## Overview

The Document AI module processes the documents associated with an automobile insurance claim and transforms their content into structured information.

It is responsible for extracting information from claim forms, repair estimates, and insurance policy documents. The extracted information is converted into structured evidence and stored in the EvidenceStore.

The module provides the documentary foundation used by the Contract RAG, Fraud Agent, consistency checker, and deterministic Decision Engine.

## Objectives

- Load and process supported document formats.
- Extract text from native and scanned documents.
- Extract relevant information from claim forms and repair estimates.
- Retrieve insurance policy information.
- Build structured evidence with source traceability.
- Validate evidence before it is consumed by downstream agents.
- Handle missing, unreadable, or unsupported documents explicitly.

## Architecture

The Document AI implementation is organized into several components:

| Component | Responsibility |
|---|---|
| `document_loader.py` | Loads and prepares input documents. |
| `text_extractor.py` | Extracts text from supported document formats. |
| `form_extractor.py` | Extracts information from claim forms. |
| `information_extractor.py` | Structures relevant information extracted from documents. |
| `policy_extractor.py` | Extracts insurance policy information. |
| `evidence_builder.py` | Converts extracted information into EvidenceStore entries. |
| `evidence_validator.py` | Validates evidence structure and consistency. |
| `claim_pipeline.py` | Coordinates the processing pipeline. |

## Document Loading and Text Extraction

The extraction pipeline uses different strategies depending on the input document.

### Native PDF extraction

PyMuPDF is used to extract text directly from PDFs containing an accessible text layer.

This avoids unnecessary OCR processing and preserves the original textual content whenever possible.

### OCR for scanned documents

Scanned documents and images require optical character recognition.

The OCR pipeline uses:

- Tesseract OCR;
- pytesseract;
- Pillow;
- PDF rendering before OCR when necessary.

Scanned PDF pages are rendered at 200 DPI before text recognition.

The supported input formats documented for the extraction pipeline include:

- TXT;
- Markdown;
- PDF;
- PNG;
- JPG/JPEG;
- WebP.

The extraction strategy prioritizes native text extraction when available and uses OCR when the document requires visual text recognition.

## Information Extraction

After text extraction, the module identifies and structures information relevant to claim processing.

Examples of extracted information include:

| Information | Description |
|---|---|
| Incident date | Date of the reported accident. |
| Incident type | Type of incident, such as collision or mechanical failure. |
| Incident description | Description supplied by the claimant. |
| Declared amount | Amount declared in the claim form. |
| Estimate amount | Repair amount extracted from the estimate. |
| Estimate date | Date associated with the repair estimate. |
| Estimate zone | Vehicle area concerned by the estimate. |
| Policy dates | Insurance policy validity period. |
| Coverage | Contractual coverage information. |
| Deductible | Applicable insurance deductible. |

Extracted fields are structured so that downstream components can retrieve them without directly processing the original documents.

## EvidenceStore Integration

The Evidence Builder transforms extracted information into structured evidence entries.

Each evidence entry contains traceability information, including:

- `evidence_id`;
- `source_type`;
- `source_ref`;
- extracted claim or evidence content;
- confidence;
- structured attributes.

Document evidence uses the appropriate source type, such as `form`, `pdf`, or `contract`.

The Evidence Validator checks the generated entries against the EvidenceStore contract defined in:

`contracts/evidence-store.schema.json`

Evidence identifiers allow downstream agents to reference the exact information used during analysis.

## Integration with Other Components

The Document AI module supplies structured evidence to:

- Contract RAG, which retrieves relevant policy clauses;
- Fraud Agent, which evaluates inconsistencies between extracted fields;
- Consistency Checker, which identifies contradictions;
- Decision Engine, which consumes validated evidence through the EvidenceStore.

The Fraud Agent relies on structured attributes such as:

| Attribute | Source |
|---|---|
| `incident_date` | Claim form |
| `incident_type` | Claim form |
| `incident_description` | Claim form |
| `declared_amount_eur` | Claim form |
| `estimate_amount_eur` | Repair estimate |
| `estimate_date` | Repair estimate |
| `estimate_zone` | Repair estimate |

The extraction layer therefore plays a central role in making information available in a consistent format across the system.

## Error Handling

The pipeline must distinguish between missing documents, unsupported formats, and extraction failures.

Relevant error states include:

- `invalid_input`: missing or unsupported input;
- `low_quality`: document or image cannot be processed reliably;
- `extraction_failed`: extraction could not be completed.

Missing information must not be silently replaced with invented values.

When essential evidence is unavailable or incomplete, the claim can be routed for human review rather than being automatically approved or rejected.

## Reproducibility

The project uses Python and the dependencies declared in the Document AI requirements file:

`src/document_ai/requirements.txt`

The repository also includes evaluation and validation components under the `src/document_ai/` package.

The main implementation is integrated into the claim processing pipeline through:

`src/document_ai/claim_pipeline.py`

## Limitations

- OCR quality depends on document resolution, orientation, and image quality.
- Scanned documents may produce incomplete or incorrect text.
- Extracted fields must be validated before being used for insurance decisions.
- Missing information cannot be treated as proof of fraud.
- The quality of downstream decisions depends partly on the quality of the extracted evidence.

## Conclusion

The Document AI module transforms heterogeneous claim documents into structured and traceable evidence.

By separating document extraction from decision-making, it allows the other VeriClaim components to operate on standardized information while preserving the origin of each extracted fact.

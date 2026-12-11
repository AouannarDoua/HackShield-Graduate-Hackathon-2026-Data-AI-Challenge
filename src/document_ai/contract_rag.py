"""Hybrid contract retrieval for the OUTLYNX insurance-claims pipeline.

Public API kept compatible with the original module:
    load_clauses(contract_path)
    retrieve_clauses(query, contract_path, top_k=3)
    build_contract_evidence(retrieved_clauses, contract_path)

Retrieval stages:
    1. Section-aware clause chunks
    2. BM25 lexical retrieval
    3. Optional dense embedding retrieval
    4. Reciprocal Rank Fusion (RRF)
    5. Optional cross-encoder reranking

Neural stages are opt-in initially so that the existing pipeline and tests do
not unexpectedly download large models. Enable them after installing the
optional dependencies and selecting models through environment variables.
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any


CLAUSE_PATTERN = re.compile(
      r"^##\s+(?:(?:Clause|Endorsement)\s+)?((?:C|E)-\d+)\s+-\s+(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# Keep the original mappings and extend them conservatively. These are search
# expansions only: original clause text is never rewritten.
SYNONYMS = {
    "choc": "collision",
    "dommage": "damage",
    "dommages": "damage",
    "franchise": "deductible",
    "preuve": "evidence",
    "preuves": "evidence",
    "manquant": "missing",
    "manquante": "missing",
    "absence": "missing",
    "contradiction": "contradictions",
    "incoherence": "contradictions",
    "fraude": "fraud",
    "revue": "review",
    "mecanique": "mechanical",
    "panne": "failure",
    "devis": "repair",
    "accident": "collision",
    "sinistre": "claim",
    "indemnisation": "compensation",
    "couverture": "coverage",
    "exclusion": "excluded",
    "exclu": "excluded",
    "exclue": "excluded",
    "date": "dates",
    "montant": "amount",
}

# BGE models are the model family suggested in the project brief. Smaller
# defaults are used to keep local development feasible; these can be replaced
# with the larger suggested models via environment variables.
DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RRF_K = 60
BM25_WEIGHT = 0.50
DENSE_WEIGHT = 0.50


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(
        char for char in normalized if not unicodedata.combining(char)
    )


def _tokenize_list(text: str) -> list[str]:
    """Return normalized tokens, preserving term frequency for BM25."""
    terms = re.findall(r"[a-z0-9]+", _normalize(text))
    expanded = list(terms)
    already_added = set(terms)

    for term in terms:
        synonym = SYNONYMS.get(term)
        if synonym and synonym not in already_added:
            expanded.append(synonym)
            already_added.add(synonym)

    return expanded


def tokenize(text: str) -> set[str]:
    """Backward-compatible tokenizer used by earlier project components."""
    return set(_tokenize_list(text))


def _section_path_before(lines: list[str], line_index: int) -> list[str]:
    """Find the Markdown heading hierarchy immediately before a clause."""
    heading_stack: list[tuple[int, str]] = []

    for line in lines[:line_index]:
        heading_match = HEADING_PATTERN.match(line.strip())
        if not heading_match:
            continue

        level = len(heading_match.group(1))
        heading_text = heading_match.group(2).strip()

        # Clause headings define chunks, not their parent section.
        if re.match(r"Clause\s+C-\d+\s+-", heading_text, re.IGNORECASE):
            continue

        heading_stack = [item for item in heading_stack if item[0] < level]
        heading_stack.append((level, heading_text))

    return [title for _, title in heading_stack]


def load_clauses(contract_path: str | Path) -> list[dict[str, Any]]:
    """Extract clause-level, section-aware chunks while preserving clause IDs."""
    path = Path(contract_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Contract not found: {contract_path}")

    text = path.read_text(encoding="utf-8")
    matches = list(CLAUSE_PATTERN.finditer(text))

    if not matches:
        raise ValueError("No contract clauses found. Expected headings like '## Clause C-01 - Title'.")

    lines = text.splitlines()
    clauses: list[dict[str, Any]] = []

    for index, match in enumerate(matches):
        next_position = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )
        body = text[match.end():next_position].strip()
        start_line = text.count("\n", 0, match.start()) + 1
        end_line = text.count("\n", 0, next_position) + 1
        section_path = _section_path_before(lines, start_line - 1)

        if not body:
            warnings.warn(
                f"Clause {match.group(1)} has an empty body.",
                RuntimeWarning,
                stacklevel=2,
            )

        clauses.append(
            {
                "clause_id": match.group(1),
                "title": match.group(2).strip(),
                "content": body,
                "section_path": section_path,
                "source_start_line": start_line,
                "source_end_line": max(start_line, end_line - 1),
                "chunk_text": "\n".join(
                    [*section_path, match.group(2).strip(), body]
                ).strip(),
            }
        )

    clause_ids = [clause["clause_id"] for clause in clauses]
    if len(clause_ids) != len(set(clause_ids)):
        raise ValueError("Duplicate clause IDs found in the contract.")

    return clauses


def _bm25_field_scores(
    query_tokens: list[str],
    documents: list[list[str]],
) -> list[float]:
    """Score one BM25 field, with an internal fallback if rank_bm25 is absent."""
    if not documents or not query_tokens:
        return [0.0] * len(documents)

    try:
        from rank_bm25 import BM25Okapi

        return [
            float(score)
            for score in BM25Okapi(documents).get_scores(query_tokens)
        ]
    except ImportError:
        document_count = len(documents)
        average_length = sum(map(len, documents)) / document_count or 1.0
        document_frequency: dict[str, int] = {}
        for document in documents:
            for term in set(document):
                document_frequency[term] = document_frequency.get(term, 0) + 1

        k1 = 1.5
        b = 0.75
        scores: list[float] = []
        for document in documents:
            frequencies: dict[str, int] = {}
            for term in document:
                frequencies[term] = frequencies.get(term, 0) + 1

            score = 0.0
            document_length = len(document)
            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                df = document_frequency.get(term, 0)
                inverse_frequency = math.log(
                    1.0 + (document_count - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * document_length / average_length
                )
                score += inverse_frequency * (
                    frequency * (k1 + 1.0) / denominator
                )
            scores.append(float(score))
        return scores


def _bm25_scores(query: str, clauses: list[dict[str, Any]]) -> list[float]:
    """Field-weighted BM25: clause title matters more than body text."""
    query_tokens = _tokenize_list(query)
    title_documents = [
        _tokenize_list(clause["title"]) for clause in clauses
    ]
    body_documents = [
        _tokenize_list(clause["content"]) for clause in clauses
    ]
    section_documents = [
        _tokenize_list(" ".join(clause["section_path"]))
        for clause in clauses
    ]

    title_scores = _bm25_field_scores(query_tokens, title_documents)
    body_scores = _bm25_field_scores(query_tokens, body_documents)
    section_scores = _bm25_field_scores(query_tokens, section_documents)

    # Keep the earlier title-first behavior while using BM25 term-frequency
    # and inverse-document-frequency weighting within each field.
    return [
        (2.0 * title_score) + body_score + (0.25 * section_score)
        for title_score, body_score, section_score in zip(
            title_scores, body_scores, section_scores
        )
    ]


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str, device: str | None):
    from sentence_transformers import SentenceTransformer

    kwargs = {"device": device} if device else {}
    return SentenceTransformer(model_name, **kwargs)


@lru_cache(maxsize=2)
def _load_reranker_model(model_name: str, device: str | None):
    from sentence_transformers import CrossEncoder

    kwargs = {"device": device} if device else {}
    return CrossEncoder(model_name, **kwargs)


def _dense_scores(
    query: str,
    clauses: list[dict[str, Any]],
    model_name: str,
    device: str | None,
) -> list[float]:
    model = _load_embedding_model(model_name, device)
    passages = [clause["chunk_text"] for clause in clauses]

    query_embedding = model.encode(
        [BGE_QUERY_INSTRUCTION + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    passage_embeddings = model.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Encodings are normalized, so the dot product is cosine similarity.
    similarities = passage_embeddings @ query_embedding
    return [float(value) for value in similarities]


def _rerank_scores(
    query: str,
    clauses: list[dict[str, Any]],
    candidate_indices: list[int],
    model_name: str,
    device: str | None,
) -> dict[int, float]:
    model = _load_reranker_model(model_name, device)
    pairs = [
        (query, clauses[index]["chunk_text"])
        for index in candidate_indices
    ]
    scores = model.predict(pairs, show_progress_bar=False)
    return {
        index: float(score)
        for index, score in zip(candidate_indices, scores)
    }


def _rank_map(scores: list[float], positive_only: bool = False) -> dict[int, int]:
    ordered = sorted(
        range(len(scores)), key=lambda index: (-scores[index], index)
    )
    if positive_only:
        ordered = [index for index in ordered if scores[index] > 0.0]
    return {index: rank for rank, index in enumerate(ordered, start=1)}


def retrieve_clauses(
    query: str,
    contract_path: str | Path,
    top_k: int = 3,
    *,
    use_dense: bool | None = None,
    use_reranker: bool | None = None,
    strict_neural: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve clauses with BM25 + optional dense search + optional reranking.

    Existing three-positional-argument calls remain valid. Neural retrieval is
    enabled with RAG_ENABLE_DENSE=true; reranking with
    RAG_ENABLE_RERANKER=true. Failures degrade to the available retrieval
    stages with a RuntimeWarning unless strict_neural=True.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not query.strip():
        return []
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    clauses = load_clauses(contract_path)
    bm25_scores = _bm25_scores(query, clauses)
    bm25_ranks = _rank_map(bm25_scores, positive_only=True)

    dense_enabled = (
        _env_flag("RAG_ENABLE_DENSE", False)
        if use_dense is None
        else use_dense
    )
    reranker_enabled = (
        _env_flag("RAG_ENABLE_RERANKER", False)
        if use_reranker is None
        else use_reranker
    )

    dense_scores: list[float] | None = None
    dense_ranks: dict[int, int] = {}
    dense_status = "disabled"
    rerank_status = "disabled"
    device = os.getenv("RAG_DEVICE") or None

    if dense_enabled:
        dense_model_name = os.getenv("RAG_DENSE_MODEL", DEFAULT_DENSE_MODEL)
        try:
            dense_scores = _dense_scores(
                query,
                clauses,
                dense_model_name,
                device,
            )
            dense_ranks = _rank_map(dense_scores)
            dense_status = f"enabled:{dense_model_name}"
        except Exception as exc:  # optional stage: keep the lexical path usable
            dense_status = f"unavailable:{type(exc).__name__}"
            message = (
                "Dense retrieval could not be initialized; continuing with "
                f"BM25. Details: {exc}"
            )
            if strict_neural:
                raise RuntimeError(message) from exc
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    # Candidate set is the union of the best lexical and dense candidates.
    candidate_pool = min(len(clauses), max(top_k * 3, 10))
    candidate_indices: set[int] = set(
        sorted(bm25_ranks, key=lambda index: bm25_ranks[index])[:candidate_pool]
    )
    if dense_scores is not None:
        candidate_indices.update(
            sorted(dense_ranks, key=lambda index: dense_ranks[index])[:candidate_pool]
        )

    # If BM25 found no overlap and dense search is disabled/unavailable, do not
    # return arbitrary clauses just to fill top_k.
    if not candidate_indices:
        return []

    hybrid_scores: dict[int, float] = {}
    for index in candidate_indices:
        score = 0.0
        if index in bm25_ranks:
            score += BM25_WEIGHT / (RRF_K + bm25_ranks[index])
        if index in dense_ranks:
            score += DENSE_WEIGHT / (RRF_K + dense_ranks[index])
        hybrid_scores[index] = score

    rerank_score_map: dict[int, float] = {}
    if reranker_enabled:
        reranker_name = os.getenv("RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        rerank_candidates = sorted(
            candidate_indices,
            key=lambda index: (-hybrid_scores[index], index),
        )
        try:
            rerank_score_map = _rerank_scores(
                query,
                clauses,
                rerank_candidates,
                reranker_name,
                device,
            )
            rerank_status = f"enabled:{reranker_name}"
        except Exception as exc:
            rerank_status = f"unavailable:{type(exc).__name__}"
            message = (
                "Cross-encoder reranking could not be initialized; "
                f"continuing with hybrid ranking. Details: {exc}"
            )
            if strict_neural:
                raise RuntimeError(message) from exc
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    ranked_indices = sorted(
        candidate_indices,
        key=lambda index: (
            -rerank_score_map[index]
            if index in rerank_score_map
            else -hybrid_scores[index],
            index,
        ),
    )

    results: list[dict[str, Any]] = []
    for index in ranked_indices[:top_k]:
        clause = clauses[index]
        result_score = (
            rerank_score_map[index]
            if index in rerank_score_map
            else hybrid_scores[index]
        )

        results.append(
            {
                "clause_id": clause["clause_id"],
                "title": clause["title"],
                "content": clause["content"],
                "section_path": clause["section_path"],
                "source_start_line": clause["source_start_line"],
                "source_end_line": clause["source_end_line"],
                "score": float(result_score),
                "bm25_score": float(bm25_scores[index]),
                "bm25_rank": bm25_ranks.get(index),
                "dense_score": (
                    float(dense_scores[index]) if dense_scores is not None else None
                ),
                "dense_rank": dense_ranks.get(index),
                "hybrid_score": float(hybrid_scores[index]),
                "reranker_score": rerank_score_map.get(index),
                "retrieval_metadata": {
                    "bm25": "available",
                    "dense": dense_status,
                    "reranker": rerank_status,
                    "fusion": (
                        "bm25_dense_reciprocal_rank_fusion"
                        if dense_scores is not None
                        else "bm25_ranked"
                    ),
                },
            }
        )

    return results


def build_contract_evidence(
    retrieved_clauses: list[dict[str, Any]],
    contract_path: str | Path,
) -> list[dict[str, Any]]:
    """Convert retrieved clauses into traceable EvidenceStore items."""
    path = Path(contract_path)
    evidences: list[dict[str, Any]] = []

    for clause in retrieved_clauses:
        clause_id = clause["clause_id"]
        attributes: dict[str, Any] = {
            "clause_id": clause_id,
            "title": clause["title"],
            "retrieval_score": float(clause.get("score", 0.0)),
            "retrieval_method": clause.get("retrieval_metadata", {}).get(
                "fusion", "lexical_or_hybrid"
            ),
        }

        section_path = clause.get("section_path")
        if section_path:
            attributes["section_path"] = section_path
        if clause.get("source_start_line") is not None:
            attributes["source_start_line"] = clause["source_start_line"]
        if clause.get("source_end_line") is not None:
            attributes["source_end_line"] = clause["source_end_line"]

        for metadata_key in (
            "bm25_score",
            "bm25_rank",
            "dense_score",
            "dense_rank",
            "hybrid_score",
            "reranker_score",
        ):
            if clause.get(metadata_key) is not None:
                attributes[metadata_key] = clause[metadata_key]

        evidence = {
            "evidence_id": f"ev-contract-{clause_id.lower()}",
            "source_type": "contract",
            "source_ref": f"{_repo_relative(path)}#{clause_id}",
            "claim": (
                f"{clause_id} - {clause['title']}: "
                f"{clause['content']}"
            ),
            "confidence": 1.0,
            "attributes": attributes,
        }
        evidences.append(evidence)

    return evidences


def _run_expected_clause_checks(
    contract_path: str | Path,
    expected_path: str | Path,
) -> bool:
    """Run the same four expected-clause checks used by the original script."""
    test_cases = {
        "CLM-SYN-001": "collision deductible",
        "CLM-SYN-002": "missing evidence",
        "CLM-SYN-003": "collision fraud contradictions",
        "CLM-SYN-004": "mechanical failure",
    }

    with Path(expected_path).open("r", encoding="utf-8") as file:
        expected_results = json.load(file)

    expected_by_claim = {
        item["claim_id"]: set(item["required_citations"])
        for item in expected_results
    }
    all_passed = True

    for claim_id, query in test_cases.items():
        results = retrieve_clauses(
            query=query,
            contract_path=contract_path,
            top_k=2,
        )
        retrieved_ids = {result["clause_id"] for result in results}
        required_ids = expected_by_claim[claim_id]
        missing_ids = required_ids - retrieved_ids
        unexpected_ids = retrieved_ids - required_ids

        print(f"\n{claim_id}")
        print(f"Retrieved: {sorted(retrieved_ids)}")
        print(f"Required: {sorted(required_ids)}")

        if not missing_ids and not unexpected_ids:
            print("PASSED - Exact clause match.")
        else:
            print(f"Missing clauses: {sorted(missing_ids)}")
            print(f"Unexpected clauses: {sorted(unexpected_ids)}")
            all_passed = False

        evidences = build_contract_evidence(results, contract_path)
        print("Generated contract evidence IDs:")
        for evidence in evidences:
            print(f"- {evidence['evidence_id']}")

    print("\nFINAL RESULT:")
    print("ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED")
    return all_passed


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    contract_file = (
        root
        / "data"
        / "synthetic-dataset"
        / "contracts"
        / "auto-policy-synthetic.md"
    )
    expected_file = (
        root / "data" / "synthetic-dataset" / "expected-results.json"
    )

    _run_expected_clause_checks(contract_file, expected_file)


def _repo_relative(path) -> str:
    """Chemin relatif a la racine du depot (pas de chemin absolu ni de nom d'utilisateur dans les sorties)."""
    from pathlib import Path as _P
    p = _P(path).resolve()
    root = _P(__file__).resolve().parents[2]
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.name

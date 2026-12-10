"""Relationship extraction and controlled expansion for insurance clauses.

This module does not rewrite legal text or infer legal meaning. It extracts
explicit references and precedence language so retrieval can fetch the clauses
that a retrieved clause expressly depends on, excepts, or overrides.
"""
from __future__ import annotations

import re
from collections import deque
from typing import Any, Iterable

CLAUSE_ID = r"C-\d+"
ENDORSEMENT_ID = r"E-\d+"

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("overrides", re.compile(
        rf"\b(?:notwithstanding|despite|in case of conflict with|shall prevail over)\b"
        rf"[^.\n]{{0,100}}?\b({CLAUSE_ID})\b", re.I
    )),
    ("exception_to", re.compile(
        rf"\b(?:except as provided in|subject to|except under)\b"
        rf"[^.\n]{{0,100}}?\b({CLAUSE_ID})\b", re.I
    )),
    ("depends_on", re.compile(
        rf"\b(?:as defined in|as set out in|pursuant to|in accordance with|see)\b"
        rf"[^.\n]{{0,100}}?\b({CLAUSE_ID})\b", re.I
    )),
    ("references", re.compile(rf"\b(?:clause\s+)?({CLAUSE_ID})\b", re.I)),
)
_ENDORSEMENT_REF = re.compile(rf"\b({ENDORSEMENT_ID})\b", re.I)


def extract_relationships(clauses: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Extract explicit clause-to-clause and clause-to-endorsement references."""
    items = list(clauses)
    known = {str(item.get("clause_id", "")).upper() for item in items}
    relationships: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    for item in items:
        source = str(item.get("clause_id", "")).upper()
        body = str(item.get("content", ""))
        if not source:
            continue
        for relation, pattern in _PATTERNS:
            for match in pattern.finditer(body):
                target = match.group(1).upper()
                if target not in known or target == source:
                    continue
                key = (source, target, relation)
                if key not in seen:
                    relationships.append({"source_id": source, "target_id": target, "relation": relation})
                    seen.add(key)
        for match in _ENDORSEMENT_REF.finditer(body):
            target = match.group(1).upper()
            key = (source, target, "references_endorsement")
            if key not in seen:
                relationships.append({"source_id": source, "target_id": target, "relation": "references_endorsement"})
                seen.add(key)

    return relationships


def expand_related_clauses(
    seed_clause_ids: Iterable[str],
    clauses: Iterable[dict[str, Any]],
    relationships: Iterable[dict[str, str]] | None = None,
    *,
    max_depth: int = 1,
) -> list[dict[str, Any]]:
    """Return seed clauses plus explicitly linked clauses, in deterministic order.

    The function follows all explicit clause links, including overrides and
    exceptions. It never treats a relationship as proof that one clause wins;
    the arbitrator must inspect the linked source text and apply policy rules.
    """
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    clause_list = list(clauses)
    by_id = {str(item.get("clause_id", "")).upper(): item for item in clause_list}
    edges = list(relationships) if relationships is not None else extract_relationships(clause_list)
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        if edge.get("relation") == "references_endorsement":
            continue
        source = str(edge.get("source_id", "")).upper()
        target = str(edge.get("target_id", "")).upper()
        if source in by_id and target in by_id:
            # Expand in both directions: if a base clause is retrieved, its
            # exception/override clause must also be visible to the arbitrator.
            adjacency.setdefault(source, []).append(target)
            adjacency.setdefault(target, []).append(source)

    ordered_seeds = list(dict.fromkeys(str(value).upper() for value in seed_clause_ids))
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque((value, 0) for value in ordered_seeds if value in by_id)
    while queue:
        clause_id, depth = queue.popleft()
        if clause_id in visited:
            continue
        visited.add(clause_id)
        if depth >= max_depth:
            continue
        for target in sorted(set(adjacency.get(clause_id, []))):
            if target not in visited:
                queue.append((target, depth + 1))

    return [by_id[key] for key in by_id if key in visited]

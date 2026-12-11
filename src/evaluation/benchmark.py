"""Benchmark du pipeline VeriClaim complet : 4 cas officiels + cas perturbes.

Pour chaque dossier : Document AI + RAG + Vision Agent + Fraud Agent + moteur de decision.
Mesure : exactitude des decisions et du routage, taux de revue, validite et existence des citations,
latence par dossier (moyenne, p95), taux d'erreur par etape, cout estime.

Les resultats attendus des perturbations sont fixes ICI, a partir des regles du contrat synthetique
(C-01 a C-05), AVANT execution. Ce ne sont pas des sorties du systeme recopiees. Les attendus des 4 cas
officiels viennent de data/synthetic-dataset/expected-results.json, lu uniquement pour comparer.

Limite : ces perturbations sont construites a partir des 4 cas de developpement ; elles mesurent la
robustesse aux pannes et aux contradictions, pas la generalisation a de vrais dossiers.

Usage (depuis la racine du depot) :
    python -m src.evaluation.benchmark
Sorties : results/benchmark/benchmark.json, results/benchmark/benchmark.md, results/example-decision.json
"""
from __future__ import annotations

import copy
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

import claim_pipeline as cp  # noqa: E402
from decision_engine import decide_claim  # noqa: E402

OUT_DIR = ROOT / "results" / "benchmark"
REVIEW = {"human_review", "fraud_review"}
TMP_PREFIX = "_bench_tmp_"


# ---------------------------------------------------------------- perturbations
def without(attachments: list[str], needle: str) -> list[str]:
    return [a for a in attachments if needle not in a]


def replace(attachments: list[str], old: str, new: str) -> list[str]:
    return [a.replace(old, new) for a in attachments]


def perturbations(claims: list[dict]) -> list[dict]:
    """Chaque cas : (base, transformation, attendu). L'attendu decoule des clauses, pas du systeme."""
    by_id = {c["claim_id"]: (i, c) for i, c in enumerate(claims)}

    def case(case_id, base, change, decision, routes, rule, files=None):
        idx, claim = by_id[base]
        c = copy.deepcopy(claim)
        change(c)
        return {"case_id": case_id, "kind": "perturbation", "base": base, "index": idx, "claim": c,
                "expected_decision": decision, "expected_routes": routes, "rule": rule, "files": files or {}}

    def set_(path, value):
        def f(c):
            node = c
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
        return f

    return [
        case("P01-001-sans-devis", "CLM-SYN-001", lambda c: c.update(attachments=without(c["attachments"], "repair")),
             "undetermined", {"human_review"}, "C-03 : piece justificative manquante -> revue humaine"),
        case("P02-001-image-absente", "CLM-SYN-001",
             lambda c: c.update(attachments=replace(c["attachments"], "damage-left-side.svg", "photo-absente.jpg")),
             "undetermined", {"human_review"}, "C-03 : piece referencee introuvable -> revue humaine"),
        case("P03-001-devis-illisible", "CLM-SYN-001",
             lambda c: c.update(attachments=replace(c["attachments"], "repair-estimate.txt", f"{TMP_PREFIX}illisible.pdf")),
             "undetermined", {"human_review"}, "C-03 : piece illisible -> revue humaine",
             files={f"{TMP_PREFIX}illisible.pdf": b"ceci n'est pas un PDF"}),
        case("P04-001-image-corrompue", "CLM-SYN-001",
             lambda c: c.update(attachments=replace(c["attachments"], "damage-left-side.svg", f"{TMP_PREFIX}corrompue.jpg")),
             "undetermined", {"human_review"}, "C-03 : image inexploitable -> revue humaine",
             files={f"{TMP_PREFIX}corrompue.jpg": b"\xff\xd8\xff\xe0 tronque"}),
        case("P05-001-devis-avant-sinistre", "CLM-SYN-001", set_(["incident", "date"], "2026-11-25"),
             "undetermined", REVIEW, "C-04 : devis anterieur au sinistre -> revue (pas de decision automatique)"),
        case("P06-001-montant-gonfle", "CLM-SYN-001", set_(["estimated_amount_eur"], 9800),
             "undetermined", REVIEW, "C-04 : ecart montant declare / devis -> revue"),
        case("P07-001-hors-periode", "CLM-SYN-001", set_(["incident", "date"], "2025-12-20"),
             "not_covered", {"automatic"}, "C-01 : sinistre hors periode de validite -> non couvert"),
        case("P08-001-police-sans-collision", "CLM-SYN-001", set_(["policy_id"], "POL-SYN-AUTO-004"),
             "not_covered", {"automatic"}, "C-01 : garantie collision absente de la police -> non couvert"),
        case("P09-001-type-inconnu", "CLM-SYN-001", set_(["incident", "type"], "vandalism"),
             "undetermined", {"human_review"}, "Type d'incident hors regles -> revue humaine"),
        case("P10-003-sans-devis", "CLM-SYN-003", lambda c: c.update(attachments=without(c["attachments"], "repair")),
             "undetermined", {"human_review"}, "C-03 prime : sans devis, contradiction non evaluable"),
        case("P11-004-sans-devis", "CLM-SYN-004", lambda c: c.update(attachments=without(c["attachments"], "repair")),
             "not_covered", {"automatic"}, "C-02 : exclusion panne mecanique, independante du devis"),
        case("P12-001-jour-souscription", "CLM-SYN-001", set_(["incident", "date"], "2026-01-01"),
             "covered", {"automatic"}, "C-01 : dans la periode ; signal faible seul -> pas d'escalade"),
    ]


# ---------------------------------------------------------------- execution
def clause_ids(contract_text: str) -> set[str]:
    return set(re.findall(r"\bC-\d{2}\b", contract_text))


def run_case(item: dict, contract_clauses: set[str]) -> dict:
    sample_dir = cp.DATA_DIR.parent / "sample-claim"
    created = []
    try:
        for name, content in item["files"].items():
            path = sample_dir / name
            path.write_bytes(content)
            created.append(path)
        t0 = time.perf_counter()
        store, report, _ = cp.build_claim_evidence_store(item["claim"], item["index"])
        decision = decide_claim(evidence_store=store, contract_path=str(cp.CONTRACT_PATH))
        latency_ms = 1000 * (time.perf_counter() - t0)
    except Exception as exc:  # un echec doit rester observable, pas faire planter le benchmark
        return {**{k: item[k] for k in ("case_id", "kind", "base", "rule")}, "status": "exception",
                "error": f"{type(exc).__name__}: {exc}", "correct": False}
    finally:
        for path in created:
            path.unlink(missing_ok=True)

    ids = {e["evidence_id"] for e in store["evidences"]}
    cited = decision["citations"]
    exists = [c in ids or c in contract_clauses for c in cited]
    ok_decision = decision["decision"] == item["expected_decision"]
    ok_route = decision["route"] in item["expected_routes"]
    return {
        "case_id": item["case_id"], "kind": item["kind"], "base": item["base"], "rule": item["rule"],
        "status": "ok",
        "expected_decision": item["expected_decision"], "expected_routes": sorted(item["expected_routes"]),
        "decision": decision["decision"], "route": decision["route"], "fraud_risk": decision["fraud_risk"],
        "fraud_score": decision["fraud_score"], "correct_decision": ok_decision, "correct_route": ok_route,
        "correct": ok_decision and ok_route, "citations_valid": decision["citations_valid"],
        "n_citations": len(cited), "citations_existing": sum(exists),
        "latency_ms": round(latency_ms, 1),
        "errors": {"missing_attachments": len(report.get("missing_attachments", [])),
                   "processing_errors": len(report.get("processing_errors", [])),
                   "vision_errors": len(report.get("vision_errors", []))},
        "_decision": decision,
    }


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    lat = np.asarray([r["latency_ms"] for r in ok], dtype=float)
    n_cit = sum(r["n_citations"] for r in ok)

    def rate(pred, subset=None):
        subset = rows if subset is None else subset
        return round(sum(1 for r in subset if pred(r)) / len(subset), 3) if subset else None

    auto = [r for r in ok if r["route"] == "automatic"]
    return {
        "n_cases": len(rows), "n_exceptions": len(rows) - len(ok),
        "accuracy_all": rate(lambda r: r["correct"]),
        "accuracy_official": rate(lambda r: r["correct"], [r for r in rows if r["kind"] == "official"]),
        "accuracy_perturbations": rate(lambda r: r["correct"], [r for r in rows if r["kind"] == "perturbation"]),
        "decision_accuracy": rate(lambda r: r.get("correct_decision", False)),
        "route_accuracy": rate(lambda r: r.get("correct_route", False)),
        "review_rate": rate(lambda r: r["route"] in REVIEW, ok),
        "automatic_precision": rate(lambda r: r["correct"], auto),
        "decisions_with_invalid_citations": sum(1 for r in ok if not r["citations_valid"]),
        "citations_existing_rate": round(sum(r["citations_existing"] for r in ok) / n_cit, 3) if n_cit else None,
        "latency_ms_per_claim": {"mean": round(float(lat.mean()), 1), "p95": round(float(np.percentile(lat, 95)), 1),
                                 "max": round(float(lat.max()), 1)},
        "error_rate_by_step": {
            "documents_missing": rate(lambda r: r["errors"]["missing_attachments"] > 0, ok),
            "documents_unreadable": rate(lambda r: r["errors"]["processing_errors"] > 0, ok),
            "vision": rate(lambda r: r["errors"]["vision_errors"] > 0, ok),
            "pipeline_exception": rate(lambda r: r["status"] != "ok"),
        },
        "cost_estimate": {"external_api_eur_per_claim": 0.0,
                          "note": "Aucun appel a une API payante : agents locaux (regles, BM25/embeddings, YOLO). "
                                  "Cout = calcul local, proportionnel a la latence ci-dessus."},
    }


def to_markdown(summary: dict, rows: list[dict], env: dict) -> str:
    lines = ["# Benchmark du pipeline VeriClaim", "",
             f"Machine : {env['platform']} | Python {env['python']} | {env['date']}", "",
             "| Indicateur | Valeur |", "| --- | ---: |"]
    for k in ["n_cases", "accuracy_official", "accuracy_perturbations", "decision_accuracy", "route_accuracy",
              "review_rate", "automatic_precision", "decisions_with_invalid_citations", "citations_existing_rate",
              "n_exceptions"]:
        lines.append(f"| {k} | {summary[k]} |")
    lat = summary["latency_ms_per_claim"]
    lines += [f"| latence moyenne / p95 / max (ms) | {lat['mean']} / {lat['p95']} / {lat['max']} |",
              f"| cout API externe par dossier | {summary['cost_estimate']['external_api_eur_per_claim']} EUR |", "",
              "| Cas | Regle attendue | Attendu | Obtenu | Fraude | OK |", "| --- | --- | --- | --- | --- | :-: |"]
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['case_id']} | {r['rule']} | - | EXCEPTION {r['error']} | - | ❌ |")
            continue
        exp = f"{r['expected_decision']} / {'|'.join(r['expected_routes'])}"
        got = f"{r['decision']} / {r['route']}"
        lines.append(f"| {r['case_id']} | {r['rule']} | {exp} | {got} | {r['fraud_risk']} {r['fraud_score']} | "
                     f"{'✅' if r['correct'] else '❌'} |")
    lines += ["", "Les attendus des perturbations sont fixes dans `src/evaluation/benchmark.py` a partir des clauses,",
              "avant execution. Ils derivent des 4 cas de developpement : ils mesurent la robustesse, pas la",
              "generalisation a de vrais dossiers."]
    return "\n".join(lines) + "\n"


def main() -> None:
    claims = json.loads(cp.CLAIMS_PATH.read_text(encoding="utf-8"))
    expected = {e["claim_id"]: e for e in json.loads(cp.EXPECTED_PATH.read_text(encoding="utf-8"))}
    clauses = clause_ids(cp.CONTRACT_PATH.read_text(encoding="utf-8"))

    items = [{"case_id": c["claim_id"], "kind": "official", "base": c["claim_id"], "index": i, "claim": c,
              "expected_decision": expected[c["claim_id"]]["coverage_decision"].replace("undetermined", "undetermined"),
              "expected_routes": {expected[c["claim_id"]]["route"]}, "rule": "expected-results.json", "files": {}}
             for i, c in enumerate(claims)]
    items += perturbations(claims)

    rows = [run_case(item, clauses) for item in items]
    summary = summarize(rows)
    env = {"platform": platform.platform(), "python": platform.python_version(),
           "date": time.strftime("%Y-%m-%d %H:%M")}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    public_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    (OUT_DIR / "benchmark.json").write_text(
        json.dumps({"environment": env, "summary": summary, "cases": public_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    (OUT_DIR / "benchmark.md").write_text(to_markdown(summary, rows, env), encoding="utf-8")

    example = next(r for r in rows if r["case_id"] == "CLM-SYN-001" and r["status"] == "ok")["_decision"]
    (ROOT / "results" / "example-decision.json").write_text(json.dumps(example, indent=2, ensure_ascii=False),
                                                            encoding="utf-8")
    print(to_markdown(summary, rows, env))


if __name__ == "__main__":
    main()

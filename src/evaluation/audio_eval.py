"""Evaluation de l'Audio Agent sur les declarations fictives de data/synthetic-audio/ (vrai modele Whisper).

Mesure, pour chaque audio : taux d'erreur de mots (WER) de la transcription contre le texte prononce,
exactitude des faits extraits (date, type, montant, zone) contre manifest.json, latence.
Le manifeste sert uniquement a comparer : l'agent ne le lit jamais.

Usage (depuis la racine du depot) :
    python -m src.evaluation.audio_eval            # modele "small" par defaut
    python -m src.evaluation.audio_eval --model base
Sortie : results/audio/audio_eval.json
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path

from src.agents.audio_agent import AudioAgent, normalize

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = REPO_ROOT / "data" / "synthetic-audio"
OUT = REPO_ROOT / "results" / "audio" / "audio_eval.json"
FIELDS = ["audio_incident_date", "audio_incident_type", "audio_amount_eur", "audio_zone"]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(text))


def wer(reference: str, hypothesis: str) -> float:
    """Distance d'edition en mots / nombre de mots de la reference."""
    ref, hyp = words(reference), words(hypothesis)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return round(prev[-1] / max(1, len(ref)), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small")
    args = parser.parse_args()
    manifest = json.loads((AUDIO_DIR / "manifest.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    agent = AudioAgent(model_size=args.model)
    transcriber = agent._get_transcriber()        # chargement du modele, mesure a part
    load_s = round(time.perf_counter() - t0, 2)
    if transcriber is None:
        print(f"Modele indisponible : {agent._model_error}")
    else:
        print(f"Modele charge sur {transcriber.device} ({transcriber.compute_type}) en {load_s} s"
              + (f" ; GPU abandonne : {transcriber.fallback_reason}" if transcriber.fallback_reason else ""))

    rows = []
    for item in manifest["items"]:
        res = agent.analyze(item["claim_id"], [item["file"]], base_dir=AUDIO_DIR)
        ev = res.evidences[0]
        a = ev["attributes"]
        row = {"file": item["file"], "status": a["status"], "latency_ms": res.latency_ms}
        if a["status"] == "analyzed":
            row.update({"wer": wer(item["text"], a["transcript"]), "transcript": a["transcript"],
                        "fields": {f: {"expected": item["expected"][f], "extracted": a.get(f),
                                       "exact": item["expected"][f] == a.get(f)} for f in FIELDS}})
        else:
            row["error"] = ev["claim"]
        rows.append(row)

    ok = [r for r in rows if r["status"] == "analyzed"]
    checks = [v["exact"] for r in ok for v in r["fields"].values()]
    summary = {
        "n_audios": len(rows), "n_analyzed": len(ok),
        "mean_wer": round(sum(r["wer"] for r in ok) / len(ok), 4) if ok else None,
        "field_exact_match": round(sum(checks) / len(checks), 4) if checks else None,
        "field_exact_match_by_field": {f: round(sum(r["fields"][f]["exact"] for r in ok) / len(ok), 4)
                                       for f in FIELDS} if ok else {},
        "mean_latency_ms": round(sum(r["latency_ms"] for r in ok) / len(ok), 1) if ok else None,
        "model_load_s": load_s,
    }
    out = {"environment": {"platform": platform.platform(), "python": platform.python_version(),
                           "model": args.model,
                           "device": getattr(transcriber, "device", None),
                           "compute_type": getattr(transcriber, "compute_type", None),
                           "date": time.strftime("%Y-%m-%d %H:%M")},
           "summary": summary, "audios": rows,
           "limits": "3 audios fictifs, voix de synthese claire, sans bruit : ne mesure pas une vraie declaration."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in rows:
        print(f"- {r['file']}: {r['status']}" + (f", WER {r['wer']}" if "wer" in r else f" -> {r.get('error', '')}"))
    print(f"-> {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

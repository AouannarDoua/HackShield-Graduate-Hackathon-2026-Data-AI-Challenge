"""Interface de demonstration VeriClaim (equipe OUTLYNX).

Tout ce qui s'affiche vient du vrai pipeline (claim_pipeline + decision_engine) ou du vrai modele YOLO :
aucune prediction, aucun score et aucune decision ne sont simules ou codes en dur. Le projet de lettre est genere a partir de la decision reelle et reste soumis a validation humaine.

Lancer depuis la racine du depot :
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src" / "document_ai"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import claim_pipeline as cp  # noqa: E402
from decision_engine import decide_claim  # noqa: E402
from letter_generator import generate_claim_letter  # noqa: E402
from src.agents.audio_agent import AudioAgent  # noqa: E402
from src.agents.vision_agent import CONF_THRESHOLD, VisionAgent  # noqa: E402
from src.evaluation import benchmark as bench  # noqa: E402

SAMPLE_DIR = cp.DATA_DIR.parent / "sample-claim"
AUDIO_DIR = cp.DATA_DIR.parent / "synthetic-audio"
ROUTE_LABEL = {"automatic": "Decision automatique", "human_review": "Revue humaine", "fraud_review": "Revue fraude"}
DECISION_LABEL = {"covered": "Couvert", "not_covered": "Non couvert", "undetermined": "Non determine"}

st.set_page_config(page_title="VeriClaim - OUTLYNX", layout="wide")


# ------------------------------------------------------------------ donnees
@st.cache_data
def load_cases() -> list[dict]:
    """4 cas officiels + 12 perturbations du benchmark (attendus fixes a partir des clauses)."""
    claims = json.loads((cp.DATA_DIR / "claims.json").read_text(encoding="utf-8"))
    expected = {e["claim_id"]: e for e in json.loads(
        (cp.DATA_DIR / "expected-results.json").read_text(encoding="utf-8"))}
    cases = []
    for index, claim in enumerate(claims):
        exp = expected[claim["claim_id"]]
        cases.append({"case_id": claim["claim_id"], "kind": "officiel", "claim": claim, "index": index,
                      "files": {}, "expected_decision": exp["coverage_decision"],
                      "expected_routes": [exp["route"]], "rule": "expected-results.json"})
    for item in bench.perturbations(claims):
        cases.append({**item, "kind": "perturbation", "expected_routes": sorted(item["expected_routes"])})
    return cases


def run_case(item: dict) -> dict:
    """Execute le pipeline reel sur un dossier. Les fichiers temporaires d'une perturbation sont supprimes."""
    created = []
    try:
        for name, content in item["files"].items():
            path = SAMPLE_DIR / name
            path.write_bytes(content)
            created.append(path)
        t0 = time.perf_counter()
        store, report, _ = cp.build_claim_evidence_store(item["claim"], item["index"])
        decision = decide_claim(evidence_store=store, contract_path=str(cp.CONTRACT_PATH))
        return {"store": store, "report": report, "decision": decision,
                "latency_ms": round(1000 * (time.perf_counter() - t0), 1), "error": None}
    except Exception as exc:  # l'echec reste visible dans l'interface
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        for path in created:
            path.unlink(missing_ok=True)


@st.cache_resource
def vision_agent() -> VisionAgent:
    return VisionAgent()


@st.cache_resource
def audio_agent() -> AudioAgent:
    """Un seul chargement de Whisper pour toute la session (le pipeline reutilise cet agent)."""
    return AudioAgent()


cp.AudioAgent = audio_agent  # le pipeline appelle AudioAgent() : il recoit l'agent deja charge


# ------------------------------------------------------------------ affichage
def image_html(path: Path, width: int = 360) -> str:
    mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:{mime};base64,{data}" width="{width}">'


def draw_detections(image: Image.Image, detections: list[dict]) -> Image.Image:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    line = max(2, w // 300)
    for d in detections:
        x1, y1, x2, y2 = d["bbox_xyxyn"]
        box = [x1 * w, y1 * h, x2 * w, y2 * h]
        draw.rectangle(box, outline=(255, 140, 0), width=line)
        draw.text((box[0] + 4, max(0, box[1] - 14)), f"{d['class_fr']} {d['confidence']:.2f}", fill=(255, 140, 0))
    return img


def show_decision(case: dict, res: dict) -> None:
    d, store, report = res["decision"], res["store"], res["report"]
    route = d["route"]
    banner = {"automatic": st.success, "human_review": st.warning, "fraud_review": st.error}.get(route, st.info)
    banner(f"**{DECISION_LABEL.get(d['decision'], d['decision'])}** - {ROUTE_LABEL.get(route, route)}")

    c = st.columns(5)
    c[0].metric("Decision", d["decision"])
    c[1].metric("Routage", route)
    score = d.get("fraud_score")
    c[2].metric("Risque fraude", f"{d.get('fraud_risk')}", "score " + ("n/d" if score is None else f"{score:.2f}"),
                delta_color="off")
    amount = d.get("eligible_amount_eur")
    c[3].metric("Montant eligible", "-" if amount is None else f"{amount:,.0f} EUR".replace(",", " "))
    c[4].metric("Latence", f"{res['latency_ms']} ms")

    ok = d["decision"] == case["expected_decision"] and route in case["expected_routes"]
    if case["expected_decision"] == "-":
        st.caption("Pas d'attendu fixe pour ce cas : lire les preuves et les signaux ci-dessous.")
    else:
        st.caption(f"Attendu ({case['rule']}) : {case['expected_decision']} / {' ou '.join(case['expected_routes'])} - "
                   f"{'conforme' if ok else 'NON conforme'}. L'attendu sert uniquement a comparer, jamais a decider.")
    st.write(d.get("explanation", ""))

    t = st.tabs([
        "Citations",
        "Fraude et coherence",
        "EvidenceStore",
        "Images",
        "Erreurs",
        "JSON",
        "Projet de lettre",
    ])

    evidences = {e["evidence_id"]: e for e in store["evidences"]}
    with t[0]:
        rows = []
        for cid in d["citations"]:
            ev = evidences.get(cid) or evidences.get(f"ev-contract-{cid.lower()}")
            rows.append({"citation": cid, "type": ev["source_type"] if ev else "-",
                         "existe dans l'EvidenceStore": ev is not None,
                         "texte de la preuve": ev["claim"] if ev else "-"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        levels = d.get("citation_validation_levels", {})
        st.write("**Validateur de citations** : " + (
            "toutes les citations sont valides." if d.get("citations_valid") else "citation invalide, decision rejetee."))
        st.write(" | ".join(f"{name} : {'OK' if lvl.get('passed') else 'ECHEC'}" for name, lvl in levels.items()))
        for err in d.get("citation_errors", []):
            st.error(err)

    with t[1]:
        fraud = store.get("fraud", {})
        st.write(f"**Score** {fraud.get('score')} - **niveau** {fraud.get('risk_level')}"
                 f" - evaluable : {fraud.get('assessable')}")
        details = fraud.get("signal_details", [])
        if details:
            st.dataframe(pd.DataFrame([{"regle": s["rule_id"], "poids": s["weight"], "clause": s.get("clause"),
                                        "preuves citees": ", ".join(s["evidence_ids"]),
                                        "description": s["description"]} for s in details]),
                         hide_index=True, width='stretch')
        else:
            st.write("Aucun signal de fraude.")
        if fraud.get("disclaimer"):
            st.info(fraud["disclaimer"])
        cons = store.get("consistency", {})
        st.write(f"**Coherence** : {cons.get('status')}")
        for issue in cons.get("issues", []):
            st.write(f"- {issue}")

    with t[2]:
        st.dataframe(pd.DataFrame([{"evidence_id": e["evidence_id"], "source_type": e["source_type"],
                                    "source_ref": e.get("source_ref", ""), "claim": e["claim"],
                                    "confidence": e["confidence"]} for e in store["evidences"]]),
                     hide_index=True, width='stretch')
        st.caption("L'arbitre ne recoit que cet EvidenceStore, jamais les pieces brutes (tests/test_blind_arbiter.py).")

    with t[3]:
        images = [e for e in store["evidences"] if e["source_type"] == "image"]
        if not images:
            st.write("Aucune image jointe a ce dossier.")
        for e in images:
            a = e.get("attributes", {})
            col1, col2 = st.columns([1, 2])
            path = SAMPLE_DIR / str(a.get("file_name", ""))
            if a.get("file_name") and path.is_file():
                col1.markdown(image_html(path), unsafe_allow_html=True)
            col2.write(f"**{e['evidence_id']}** - statut `{a.get('status')}` - methode `{a.get('method', '-')}`"
                       f" - prediction du modele : {a.get('model_prediction', False)}")
            col2.write(e["claim"])

    with t[4]:
        st.json({k: report.get(k) for k in ("missing_attachments", "missing_required_documents",
                                            "processing_errors", "vision_errors")})

    with t[5]:
        st.download_button("Telecharger la decision (JSON)", json.dumps(d, indent=2, ensure_ascii=False),
                           file_name=f"{case['case_id']}-decision.json")
        st.json(d, expanded=False)
        st.json(store, expanded=False)

    with t[6]:
        letter = generate_claim_letter(d, case.get("claim"))

        st.subheader("Projet de lettre de règlement")
        st.warning(
            "Projet automatique à vérifier et valider par un gestionnaire avant tout envoi. "
            "Aucune communication à l'assuré n'est effectuée par cette interface."
        )

        st.text_area(
            "Contenu du courrier",
            value=letter,
            height=430,
            key=f"claim_letter_{case['case_id']}",
        )

        st.download_button(
            label="Télécharger le projet de lettre (.txt)",
            data=letter.encode("utf-8"),
            file_name=f"{case['case_id']}-projet-lettre.txt",
            mime="text/plain",
            key=f"download_letter_{case['case_id']}",
        )


def page_cases() -> None:
    cases = load_cases()
    labels = [f"{c['case_id']} ({c['kind']})" for c in cases]
    choice = st.sidebar.selectbox("Dossier", labels)
    case = cases[labels.index(choice)]
    st.title("VeriClaim - arbitrage d'un dossier")
    st.caption(f"Regle de l'attendu : {case['rule']}")
    with st.expander("Dossier entrant (claim)"):
        st.json(case["claim"])
    res = run_case(case)
    if res["error"]:
        st.error(f"Echec du pipeline : {res['error']}")
        return
    show_decision(case, res)


def page_photo() -> None:
    st.title("Vision Agent - analyse d'une photo")
    st.caption(f"Modele YOLO26s-seg fine-tune sur VehiDE, seuil {CONF_THRESHOLD}. "
               "La photo reste sur cette machine et le fichier temporaire est supprime apres l'analyse.")
    upload = st.file_uploader("Photo de dommage (jpg ou png)", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.info("Choisissez une photo. Sans les poids du modele (README_OUTLYNX.md), l'agent renvoie "
                "un etat model_unavailable au lieu d'une prediction.")
        return
    suffix = Path(upload.name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"photo{suffix}"
        path.write_bytes(upload.getvalue())
        result = vision_agent().analyze("DEMO", [str(path)])
        image = Image.open(path)
        image.load()
    ev = result.evidences[0] if result.evidences else None
    for err in result.errors:
        st.warning(f"{err['code']} : {err.get('detail', '')}")
    if ev is None:
        return
    a = ev.get("attributes", {})
    col1, col2 = st.columns([3, 2])
    col1.image(draw_detections(image, a.get("detections", [])), width='stretch')
    col2.write(f"**Statut** `{a.get('status')}` - prediction du modele : {a.get('model_prediction', False)}")
    col2.write(ev["claim"])
    if a.get("detections"):
        col2.dataframe(pd.DataFrame([{"dommage": d["class_fr"], "confiance": d["confidence"],
                                      "aire / image": d["area_ratio"]} for d in a["detections"]]),
                       hide_index=True, width='stretch')
    col2.caption(f"Modele {a.get('model_version', '-')} - inference {a.get('inference_ms', '-')} ms - "
                 f"latence agent {result.latency_ms} ms. Aucune detection ne prouve l'absence de dommage "
                 "(rappel mesure 0,48).")
    with st.expander("Preuve EvidenceStore (JSON)"):
        st.json(ev)


def page_audio() -> None:
    st.title("Audio Agent - declaration orale")
    st.caption("Declarations FICTIVES generees par synthese vocale (data/synthetic-audio/). Transcription Whisper "
               "locale ; seul le contenu des mots est analyse, jamais le ton ou l'emotion.")
    manifest_path = AUDIO_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = [i for i in manifest["items"] if (AUDIO_DIR / i["file"]).is_file()]
    if not items:
        st.warning("Aucun audio genere : lancez `python -m src.audio.generate_synthetic_audio`.")
        return
    labels = [f"{i['file']} - {i['scenario']}" for i in items]
    item = items[labels.index(st.selectbox("Declaration", labels))]
    st.audio(str(AUDIO_DIR / item["file"]))
    if not st.button("Analyser avec le dossier " + item["claim_id"]):
        return
    claims = json.loads((cp.DATA_DIR / "claims.json").read_text(encoding="utf-8"))
    index = next(k for k, c in enumerate(claims) if c["claim_id"] == item["claim_id"])
    claim = json.loads(json.dumps(claims[index]))
    claim["attachments"].append(f"../synthetic-audio/{item['file']}")
    case = {"case_id": f"{item['claim_id']}+audio", "claim": claim, "index": index, "files": {},
            "expected_decision": "-", "expected_routes": ["-"], "rule": "aucun attendu fixe pour ce cas"}
    with st.spinner("Transcription et pipeline (le premier appel charge Whisper)..."):
        res = run_case(case)
    if res["error"]:
        st.error(f"Echec du pipeline : {res['error']}")
        return
    audio = [e for e in res["store"]["evidences"] if e["source_type"] == "audio"]
    for e in audio:
        a = e.get("attributes", {})
        st.write(f"**{e['evidence_id']}** - statut `{a.get('status')}` - {a.get('method', '-')} - "
                 f"transcription {a.get('transcription_ms', '-')} ms")
        if a.get("transcript"):
            st.info(a["transcript"])
            st.dataframe(pd.DataFrame([{"fait": k.removeprefix("audio_"), "extrait de l'audio": a.get(k),
                                        "attendu (manifeste, pour comparer)": item["expected"].get(k)}
                                       for k in ("audio_incident_date", "audio_incident_type",
                                                 "audio_amount_eur", "audio_zone")]),
                         hide_index=True, width='stretch')
        else:
            st.warning(e["claim"])
    show_decision(case, res)


page = st.sidebar.radio("Vue", ["Dossiers (pipeline complet)", "Photo (Vision Agent)", "Audio (Audio Agent)"])
st.sidebar.caption("Equipe OUTLYNX - donnees synthetiques, aucune decision d'assurance reelle.")
if page.startswith("Dossiers"):
    page_cases()
elif page.startswith("Photo"):
    page_photo()
else:
    page_audio()

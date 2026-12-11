"""Audio Agent : extraction, etats d'erreur et integration au pipeline, sans modele Whisper (faux transcripteur)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "document_ai"))

import claim_pipeline as cp  # noqa: E402
from decision_engine import decide_claim  # noqa: E402
from src.agents import audio_agent as aa  # noqa: E402
from src.agents.audio_agent import AudioAgent, AudioDecodeError, Transcript, extract_facts  # noqa: E402

MANIFEST = json.loads((ROOT / "data" / "synthetic-audio" / "manifest.json").read_text(encoding="utf-8"))
TEXT = {item["file"]: item["text"] for item in MANIFEST["items"]}


class FakeTranscriber:
    """Renvoie un texte fixe : remplace Whisper dans les tests, jamais dans le pipeline."""
    name = "fake-transcriber"

    def __init__(self, text: str, fail: bool = False, crash: bool = False):
        self.text, self.fail, self.crash = text, fail, crash

    def transcribe(self, path: Path) -> Transcript:
        if self.fail:
            raise AudioDecodeError("decodage impossible")
        if self.crash:
            raise RuntimeError("Library cublas64_12.dll is not found")
        return Transcript(self.text, "fr", 9.0, -0.2)


def wav(tmp_path: Path, name: str = "declaration.wav") -> Path:
    path = tmp_path / name
    path.write_bytes(b"RIFF fake wav for tests")
    return path


@pytest.mark.parametrize("item", MANIFEST["items"], ids=lambda i: i["file"])
def test_extract_facts_matches_manifest(item):
    assert extract_facts(item["text"]) == item["expected"]


def test_hyphenated_transcription_is_understood():
    facts = extract_facts("L'aile avant-gauche et le pare-chocs avant sont abimes, 1 850 euros, le 17/11/2026.")
    assert facts["audio_zone"] == "aile avant gauche"
    assert facts["audio_amount_eur"] == 1850.0 and facts["audio_incident_date"] == "2026-11-17"


def test_missing_value_is_never_guessed():
    facts = extract_facts("Bonjour, ma voiture a un probleme.")
    assert facts == {"audio_incident_date": None, "audio_incident_type": None,
                     "audio_amount_eur": None, "audio_zone": None}


def test_analyzed_evidence_is_schema_valid_and_content_only(tmp_path):
    path = wav(tmp_path)
    res = AudioAgent(transcriber=FakeTranscriber(TEXT["CLM-SYN-001-coherent.wav"])).analyze("T", [str(path)])
    ev = res.evidences[0]
    assert res.errors == [] and ev["source_type"] == "audio" and ev["evidence_id"] == "ev-audio-declaration"
    assert ev["attributes"]["status"] == "analyzed" and ev["attributes"]["model_prediction"] is True
    assert ev["attributes"]["audio_incident_date"] == "2026-11-17"
    assert not {"emotion", "tone", "stress", "pitch"} & set(ev["attributes"])


@pytest.mark.parametrize("case, expected", [("missing", "missing"), ("format", "unsupported_format"),
                                            ("decode", "low_quality"), ("short", "low_quality")])
def test_error_states_are_observable(tmp_path, case, expected):
    path = {"missing": tmp_path / "absent.wav", "format": tmp_path / "notes.txt"}.get(case) or wav(tmp_path)
    if case == "format":
        path.write_text("texte")
    transcriber = FakeTranscriber("oui merci" if case == "short" else "x", fail=case == "decode")
    res = AudioAgent(transcriber=transcriber).analyze("T", [str(path)])
    assert res.evidences[0]["attributes"]["status"] == expected
    assert res.errors and res.errors[0]["code"] in {"invalid_input", "low_quality"}


def test_model_crash_is_model_error_not_low_quality(tmp_path):
    res = AudioAgent(transcriber=FakeTranscriber("x", crash=True)).analyze("T", [str(wav(tmp_path))])
    assert res.evidences[0]["attributes"]["status"] == "model_error"
    assert res.errors[0]["code"] == "extraction_failed" and "cublas" in res.errors[0]["detail"]


def test_model_unavailable_is_a_state_not_a_crash(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("Whisper non chargeable")
    monkeypatch.setattr(aa, "FasterWhisperTranscriber", broken)
    res = AudioAgent().analyze("T", [str(wav(tmp_path))])
    assert res.evidences[0]["attributes"]["status"] == "model_unavailable"
    assert res.errors[0]["code"] == "extraction_failed"


# ------------------------------------------------------------------ integration au pipeline
def run_with_audio(monkeypatch, tmp_path, text: str | None, claim_id: str = "CLM-SYN-001"):
    claims = json.loads((cp.DATA_DIR / "claims.json").read_text(encoding="utf-8"))
    index = next(i for i, c in enumerate(claims) if c["claim_id"] == claim_id)
    claim = copy.deepcopy(claims[index])
    path = tmp_path / "declaration.wav"
    if text is not None:
        path.write_bytes(b"RIFF fake wav for tests")
    claim["attachments"].append(str(path))
    monkeypatch.setattr(cp, "AudioAgent", lambda: AudioAgent(transcriber=FakeTranscriber(text or "")))
    store, report, _ = cp.build_claim_evidence_store(claim, index)
    decision = decide_claim(evidence_store=store, contract_path=str(cp.CONTRACT_PATH))
    return store, decision


def test_coherent_audio_keeps_automatic_decision(monkeypatch, tmp_path):
    store, d = run_with_audio(monkeypatch, tmp_path, TEXT["CLM-SYN-001-coherent.wav"])
    assert any(e["source_type"] == "audio" for e in store["evidences"])
    assert (d["decision"], d["route"]) == ("covered", "automatic") and d["citations_valid"]


def test_contradictory_audio_goes_to_review_with_valid_c04(monkeypatch, tmp_path):
    store, d = run_with_audio(monkeypatch, tmp_path, TEXT["CLM-SYN-001-contradictoire.wav"])
    rules = {s["rule_id"] for s in store["fraud"]["signal_details"]}
    assert "R5-AUDIO-CONTRADICTOIRE" in rules
    assert d["decision"] == "undetermined" and d["route"] in {"human_review", "fraud_review"}
    assert "C-04" in d["citations"] and d["citations_valid"], d.get("citation_errors")


def test_missing_audio_goes_to_human_review(monkeypatch, tmp_path):
    _, d = run_with_audio(monkeypatch, tmp_path, None)
    assert (d["decision"], d["route"]) == ("undetermined", "human_review") and d["citations_valid"]

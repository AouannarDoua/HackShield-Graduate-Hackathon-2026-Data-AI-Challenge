"""Audio Agent : transcription d'une declaration orale et extraction des faits, pour l'EvidenceStore.

- Transcription : faster-whisper (modele Whisper, local). Aucune API externe.
- Extraction : regles deterministes sur le TEXTE transcrit (date, type de sinistre, montant, zone).
- Le ton, la voix, l'emotion ou le stress ne sont JAMAIS analyses : seul le contenu des mots compte.
- Les audios du depot sont des declarations FICTIVES generees par synthese vocale
  (src/audio/generate_synthetic_audio.py) : aucune vraie voix, aucune donnee personnelle.

Les champs ecrits portent le prefixe `audio_` (audio_incident_date...) pour ne jamais remplacer les champs du
formulaire : le Fraud Agent compare les deux (regle R5).

Usage :
    python -m src.agents.audio_agent data/synthetic-audio/CLM-SYN-001-coherent.wav
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import jsonschema

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # avertissement sans consequence sous Windows

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "contracts" / "evidence-store.schema.json"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
DEFAULT_MODEL = os.environ.get("VERICLAIM_WHISPER_MODEL", "small")
MIN_WORDS = 3            # moins de 3 mots transcrits : audio inexploitable
MAX_CONFIDENCE = 0.9

MONTHS = {"janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7, "aout": 8,
          "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12}
TYPE_KEYWORDS = [  # (type, motifs) : le premier type trouve dans le texte est retenu
    ("mechanical_failure", r"\bpanne\b|\bmoteur\b|ne demarre|boite de vitesse|embrayage|courroie"),
    ("collision", r"accroch|collision|\bheurt|percut|\bchoc\b|accident|cogne|embout|\brecule"),
]
ZONES = ["aile avant gauche", "aile avant droite", "aile arriere gauche", "aile arriere droite",
         "portiere avant gauche", "portiere avant droite", "portiere arriere gauche", "portiere arriere droite",
         "pare-chocs avant", "pare-chocs arriere", "capot", "coffre", "hayon", "retroviseur", "phare", "feu arriere",
         "pare-brise", "aile", "portiere", "pare-chocs"]


def normalize(text: str) -> str:
    """Minuscules, sans accents, apostrophes et tirets uniformises."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("’", "'")
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)   # Whisper ecrit parfois "avant-gauche" : un tiret = un espace
    return text.replace("pare chocs", "pare-chocs").replace("pare brise", "pare-brise")


def extract_facts(transcript: str) -> dict:
    """Faits cites dans la declaration. Une valeur absente vaut None : elle n'est jamais devinee."""
    t = normalize(transcript)
    facts: dict = {"audio_incident_date": None, "audio_incident_type": None,
                   "audio_amount_eur": None, "audio_zone": None}

    m = re.search(r"\b(\d{1,2}|1er)\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", t)
    if m:
        day = 1 if m.group(1) == "1er" else int(m.group(1))
        facts["audio_incident_date"] = f"{int(m.group(3)):04d}-{MONTHS[m.group(2)]:02d}-{day:02d}"
    else:
        m = re.search(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b", t)
        if m:
            facts["audio_incident_date"] = f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"

    for incident_type, pattern in TYPE_KEYWORDS:
        if re.search(pattern, t):
            facts["audio_incident_type"] = incident_type
            break

    m = re.search(r"(\d{1,3}(?:[   .]\d{3})+|\d+)(?:[,.](\d{1,2}))?\s*(?:euros?|eur|€)", t)
    if m:
        whole = re.sub(r"[   .]", "", m.group(1))
        facts["audio_amount_eur"] = float(whole + ("." + m.group(2) if m.group(2) else ""))

    for zone in ZONES:
        if zone in t:
            facts["audio_zone"] = zone
            break
    return facts


# ------------------------------------------------------------------ transcription
@dataclass
class Transcript:
    text: str
    language: str | None = None
    duration_s: float | None = None
    avg_logprob: float | None = None   # moyenne des segments Whisper (log-probabilite par token)


class Transcriber(Protocol):
    name: str

    def transcribe(self, path: Path) -> Transcript: ...


def load_audio_16k(path: Path):
    """Audio en float32 mono a 16 kHz, comme l'attend Whisper.

    Un .wav PCM est lu avec la bibliotheque standard (wave) puis reechantillonne (scipy) : pas de dependance a
    PyAV, dont certaines versions sont incompatibles avec faster-whisper. Les autres formats passent par
    le decodeur de faster-whisper.
    """
    import numpy as np
    if Path(path).suffix.lower() != ".wav":
        from faster_whisper.audio import decode_audio
        return decode_audio(str(path))
    import wave
    from math import gcd
    from scipy.signal import resample_poly
    with wave.open(str(path), "rb") as w:
        rate, channels, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"WAV de {8 * width} bits non supporte")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        g = gcd(16000, rate)
        data = resample_poly(data, 16000 // g, rate // g).astype(np.float32)
    if data.size == 0:
        raise ValueError("fichier audio vide")
    return data


class AudioDecodeError(Exception):
    """Le fichier audio ne peut pas etre decode : piece inexploitable (low_quality), pas une panne du modele."""


class FasterWhisperTranscriber:
    """Whisper via faster-whisper. Essaie le GPU, verifie qu'il transcrit vraiment, sinon passe au CPU (int8)."""

    def __init__(self, model_size: str = DEFAULT_MODEL, device: str | None = None):
        import numpy as np
        from faster_whisper import WhisperModel  # import tardif : les tests n'en ont pas besoin
        self.name = f"faster-whisper-{model_size}"
        attempts = [(device, "float16" if device == "cuda" else "int8")] if device else \
            [("cuda", "float16"), ("cpu", "int8")]
        errors = []
        for dev, compute in attempts:
            try:
                model = WhisperModel(model_size, device=dev, compute_type=compute)
                # Le GPU peut se charger puis echouer a la premiere transcription (cuBLAS / cuDNN absents) :
                # on transcrit une seconde de silence pour le verifier avant de l'utiliser.
                segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="fr")
                list(segments)
                self._model, self.device, self.compute_type = model, dev, compute
                self.fallback_reason = "; ".join(errors) or None
                return
            except Exception as exc:
                errors.append(f"{dev}: {type(exc).__name__}: {str(exc)[:160]}")
        raise RuntimeError("Whisper non chargeable : " + " | ".join(errors))

    def transcribe(self, path: Path) -> Transcript:
        try:
            audio = load_audio_16k(path)
        except Exception as exc:
            raise AudioDecodeError(f"{type(exc).__name__}: {str(exc)[:160]}") from exc
        segments, info = self._model.transcribe(audio, language="fr", beam_size=5, vad_filter=True)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        logprob = sum(s.avg_logprob for s in segments) / len(segments) if segments else None
        return Transcript(text, info.language, round(info.duration, 2), logprob)


# ------------------------------------------------------------------ agent
@dataclass
class AudioResult:
    claim_id: str
    evidences: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0


def load_evidence_item_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["properties"]["evidences"]["items"]


def slug(name: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", normalize(Path(name).stem))).strip("-") or "audio"


class AudioAgent:
    """Analyse les declarations audio d'un dossier et produit des preuves EvidenceStore (source_type audio)."""

    def __init__(self, transcriber: Transcriber | None = None, model_size: str = DEFAULT_MODEL,
                 schema_path: Path = SCHEMA_PATH):
        self._transcriber = transcriber
        self._model_size = model_size
        self._model_error: str | None = None
        self._item_schema = load_evidence_item_schema(schema_path)

    def _get_transcriber(self) -> Transcriber | None:
        if self._transcriber is None and self._model_error is None:
            try:
                self._transcriber = FasterWhisperTranscriber(self._model_size)
            except Exception as exc:  # paquet absent, modele non telechargeable, GPU indisponible...
                self._model_error = f"{type(exc).__name__}: {exc}"
        return self._transcriber

    def analyze(self, claim_id: str, audio_refs: list[str], base_dir: Path | None = None) -> AudioResult:
        start = time.perf_counter()
        result = AudioResult(claim_id)
        used: set[str] = set()
        for ref in audio_refs:
            path = Path(ref) if base_dir is None else Path(base_dir) / ref
            evidence, error = self._analyze_one(ref, path)
            base_id, i = evidence["evidence_id"], 2
            while evidence["evidence_id"] in used:
                evidence["evidence_id"], i = f"{base_id}-{i}", i + 1
            used.add(evidence["evidence_id"])
            if error:
                result.errors.append(error)
            try:
                jsonschema.validate(evidence, self._item_schema)
                result.evidences.append(evidence)
            except jsonschema.ValidationError as exc:
                result.errors.append({"code": "extraction_failed", "source_ref": str(ref),
                                      "detail": f"preuve rejetee, schema invalide : {exc.message}"})
        result.latency_ms = round(1000 * (time.perf_counter() - start), 1)
        return result

    def _state(self, ref: str, path: Path, status: str, code: str, detail: str) -> tuple[dict, dict]:
        evidence = {"evidence_id": f"ev-audio-{slug(path.name)}", "source_type": "audio", "source_ref": str(ref),
                    "claim": f"Declaration audio {path.name} inexploitable ({status}) : {detail}",
                    "confidence": 1.0,
                    "attributes": {"status": status, "file_name": path.name, "model_prediction": False}}
        return evidence, {"code": code, "source_ref": str(ref), "detail": detail}

    def _analyze_one(self, ref: str, path: Path) -> tuple[dict, dict | None]:
        if not path.is_file():
            return self._state(ref, path, "missing", "invalid_input", "fichier introuvable")
        if path.suffix.lower() not in AUDIO_EXTENSIONS:
            return self._state(ref, path, "unsupported_format", "invalid_input", f"format {path.suffix} non supporte")
        transcriber = self._get_transcriber()
        if transcriber is None:
            return self._state(ref, path, "model_unavailable", "extraction_failed", self._model_error or "modele absent")
        t0 = time.perf_counter()
        try:
            tr = transcriber.transcribe(path)
        except AudioDecodeError as exc:  # fichier corrompu ou illisible : la piece est en cause
            return self._state(ref, path, "low_quality", "low_quality", f"decodage impossible ({exc})")
        except Exception as exc:  # panne du modele : ce n'est pas la faute de la piece
            return self._state(ref, path, "model_error", "extraction_failed",
                               f"echec de la transcription ({type(exc).__name__}: {str(exc)[:200]})")
        ms = round(1000 * (time.perf_counter() - t0), 1)
        if len(tr.text.split()) < MIN_WORDS:
            return self._state(ref, path, "low_quality", "low_quality", "transcription vide ou trop courte")

        facts = extract_facts(tr.text)
        found = {k: v for k, v in facts.items() if v is not None}
        confidence = MAX_CONFIDENCE if tr.avg_logprob is None else \
            round(max(0.05, min(MAX_CONFIDENCE, math.exp(tr.avg_logprob))), 3)
        listed = ", ".join(f"{k.removeprefix('audio_')} = {v}" for k, v in found.items()) or "aucun fait reconnu"
        evidence = {
            "evidence_id": f"ev-audio-{slug(path.name)}", "source_type": "audio", "source_ref": str(ref),
            "claim": f"Declaration audio {path.name}, transcrite : « {tr.text} ». Faits extraits : {listed}.",
            "confidence": confidence,
            "attributes": {"status": "analyzed", "file_name": path.name, "method": transcriber.name,
                           "device": getattr(transcriber, "device", None),
                           "model_prediction": True, "language": tr.language, "duration_s": tr.duration_s,
                           "transcription_ms": ms, "transcript": tr.text, **facts,
                           "content_only": "seul le contenu des mots est analyse, jamais le ton ou l'emotion"},
        }
        return evidence, None


def audio_refs_from_claim(claim: dict) -> list[str]:
    refs = []
    for att in claim.get("attachments", []):
        path = att.get("path") if isinstance(att, dict) else att
        if path and Path(path).suffix.lower() in AUDIO_EXTENSIONS:
            refs.append(path)
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio Agent VeriClaim")
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    result = AudioAgent(model_size=args.model).analyze("CLI", [str(p) for p in args.audio])
    print(json.dumps({"evidences": result.evidences, "errors": result.errors, "latency_ms": result.latency_ms},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Genere les declarations audio FICTIVES de data/synthetic-audio/ par synthese vocale (hors ligne).

Voix : la premiere voix francaise installee dans Windows (ex. Microsoft Hortense), via pyttsx3.
Aucune vraie voix ni donnee personnelle : le texte vient de data/synthetic-audio/manifest.json.

Usage (depuis la racine du depot, Windows) :
    python -m src.audio.generate_synthetic_audio
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = REPO_ROOT / "data" / "synthetic-audio"


def main() -> None:
    import pyttsx3

    manifest = json.loads((AUDIO_DIR / "manifest.json").read_text(encoding="utf-8"))
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")
    french = next((v for v in voices if any("fr" in str(lang).lower() for lang in (v.languages or []))
                   or "french" in v.name.lower()), None)
    if french is None:
        raise SystemExit("Aucune voix francaise installee (Parametres Windows > Heure et langue > Voix).")
    engine.setProperty("voice", french.id)
    engine.setProperty("rate", 165)
    # Tous les fichiers sont mis en file puis ecrits en UN seul runAndWait : sous Windows, un second
    # runAndWait dans le meme processus peut bloquer indefiniment (bogue connu de pyttsx3).
    outputs = []
    for item in manifest["items"]:
        out = AUDIO_DIR / item["file"]
        engine.save_to_file(item["text"], str(out))
        outputs.append(out)
    engine.runAndWait()
    engine.stop()
    for out in outputs:
        size = f"{out.stat().st_size / 1024:.0f} Ko" if out.is_file() else "NON CREE"
        print(f"{out.relative_to(REPO_ROOT)}  ({size}, voix {french.name})")


if __name__ == "__main__":
    main()

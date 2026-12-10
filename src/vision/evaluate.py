"""Evaluation du modele de vision : metriques par classe (validation VehiDE) et latence du Vision Agent.

Ecrit des fichiers JSON legers (aucune image) dans results/vision/ :
    metrics_<run>.json  : precision, rappel, mAP50, mAP50-95 (boites et masques), global et par classe
    latency_<run>.json  : demarrage a froid, puis moyenne / p50 / p95 / max par image en regime etabli

Usage (depuis la racine du depot) :
    python -m src.vision.evaluate                     # metriques + latence sur 100 images
    python -m src.vision.evaluate --skip-metrics --n-latency 200
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np

from src.agents.vision_agent import DEFAULT_WEIGHTS, REPO_ROOT, VisionAgent, YoloDetector

DATA_YAML = REPO_ROOT / "data" / "vehide" / "yolo" / "vehide-seg.yaml"
VAL_IMAGES = REPO_ROOT / "data" / "vehide" / "yolo" / "images" / "val"
OUT_DIR = REPO_ROOT / "results" / "vision"


def r4(x) -> float:
    return round(float(x), 4)


def evaluate_metrics(weights: Path, imgsz: int) -> dict:
    """Relance la validation Ultralytics et extrait les chiffres globaux et par classe."""
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(DATA_YAML), imgsz=imgsz, batch=16, split="val", plots=False, verbose=False)
    names = m.names
    per_class = {}
    for i, cls_idx in enumerate(m.box.ap_class_index):
        name = names[int(cls_idx)]
        per_class[name] = {
            "box_P": r4(m.box.p[i]), "box_R": r4(m.box.r[i]),
            "box_mAP50": r4(m.box.ap50[i]), "box_mAP50_95": r4(m.box.ap[i]),
            "mask_mAP50": r4(m.seg.ap50[i]), "mask_mAP50_95": r4(m.seg.ap[i]),
        }
    return {
        "split": "VehiDE val (2 272 images apres nettoyage)",
        "imgsz": imgsz,
        "all": {"box_P": r4(m.box.mp), "box_R": r4(m.box.mr), "box_mAP50": r4(m.box.map50),
                "box_mAP50_95": r4(m.box.map), "mask_P": r4(m.seg.mp), "mask_R": r4(m.seg.mr),
                "mask_mAP50": r4(m.seg.map50), "mask_mAP50_95": r4(m.seg.map)},
        "per_class": per_class,
    }


def evaluate_latency(weights: Path, n: int, seed: int = 42) -> dict:
    """Latence de bout en bout du Vision Agent (lecture, verification, inference, mise en forme)."""
    images = sorted(VAL_IMAGES.glob("*.jpg"))
    random.Random(seed).shuffle(images)
    images = images[: n + 1]

    t0 = time.perf_counter()
    agent = VisionAgent(detector=YoloDetector(weights))
    agent.analyze("LATENCY", [str(images[0])])          # premier appel : initialisation GPU
    cold_ms = 1000 * (time.perf_counter() - t0)

    per_image, model_ms, statuses = [], [], {}
    for img in images[1:]:
        res = agent.analyze("LATENCY", [str(img)])
        per_image.append(res.latency_ms)
        ev = res.evidences[0]
        statuses[ev["attributes"]["status"]] = statuses.get(ev["attributes"]["status"], 0) + 1
        if "inference_ms" in ev["attributes"]:
            model_ms.append(ev["attributes"]["inference_ms"])

    def stats(values):
        a = np.asarray(values, dtype=float)
        return {"mean_ms": r4(a.mean()), "p50_ms": r4(np.percentile(a, 50)),
                "p95_ms": r4(np.percentile(a, 95)), "max_ms": r4(a.max())} if len(a) else {}

    try:
        import torch
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        device = "inconnu"
    return {"n_images": len(per_image), "seed": seed, "device": device, "platform": platform.platform(),
            "cold_start_ms": r4(cold_ms), "agent_per_image": stats(per_image),
            "model_inference_only": stats(model_ms), "statuses": statuses,
            "note": "Mesure sur la machine de developpement, une image a la fois (batch 1)."}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation du modele de vision")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--n-latency", type=int, default=100)
    parser.add_argument("--skip-metrics", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run = args.weights.parent.parent.name
    if not args.skip_metrics:
        metrics = evaluate_metrics(args.weights, args.imgsz)
        (OUT_DIR / f"metrics_{run}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics["all"], indent=2))
    latency = evaluate_latency(args.weights, args.n_latency)
    (OUT_DIR / f"latency_{run}.json").write_text(json.dumps(latency, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(latency, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

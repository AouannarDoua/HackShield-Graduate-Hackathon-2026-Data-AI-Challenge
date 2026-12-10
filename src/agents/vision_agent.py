"""Vision Agent : transforme les images d'un dossier de sinistre en preuves pour l'EvidenceStore.

Principes :
- Une piece image referencee = exactement une preuve (tracabilite), meme en cas d'echec.
- Les echecs deviennent des etats explicites (ARCHITECTURE.md) : invalid_input, low_quality, extraction_failed.
- Aucune prediction simulee : si le modele est indisponible, l'agent le dit et ne conclut rien.
- Les images SVG synthetiques du depot ne passent pas par le modele (entraine sur des photos) :
  leurs metadonnees <title>/<desc> sont lues et marquees model_prediction = false.
- "Aucun dommage detecte" n'est jamais une preuve d'absence de dommage (rappel validation 0.48).
- Chaque preuve est validee contre contracts/evidence-store.schema.json ; une preuve invalide est rejetee
  et l'erreur reste observable.

Usage :
    python -m src.agents.vision_agent --claim data/sample-claim/claim.json
    python -m src.agents.vision_agent --claim data/synthetic-dataset/claims.json --claim-id CLM-SYN-003
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import jsonschema
import numpy as np
from PIL import Image

from src.vision.via_to_yolo import CLASS_FR

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "contracts" / "evidence-store.schema.json"
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "segment" / "vehide" / "yolo26s_seg_640" / "weights" / "best.pt"

RASTER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SIDE_PX = 320               # en dessous, l'image est jugee inexploitable (entrainement ~1224 px)
CONF_THRESHOLD = 0.29           # F1 boite maximal (0.54) sur la validation VehiDE, BoxF1_curve du run 640
MERGE_IOU = 0.70                # au-dela, deux detections sont considerees comme le meme dommage
NO_DETECTION_CONFIDENCE = 0.5   # confiance d'une preuve "aucun dommage detecte" : rappel modele ~0.48
SVG_CONFIDENCE = 0.6            # lecture de metadonnees : fiable comme texte, faible comme preuve visuelle
MODEL_RECALL_VAL = 0.48         # rappel boite mesure sur la validation VehiDE (docs/vision_model.md)
MAX_DETECTIONS_LISTED = 10

SVG_NO_DAMAGE = re.compile(r"sans dommage|intact|aucun dommage", re.IGNORECASE)
SVG_DAMAGE = re.compile(r"dommage|zone rouge|choc|rayure|bosse", re.IGNORECASE)


@dataclass
class Detection:
    """Une detection du modele, en coordonnees normalisees [0, 1]."""
    cls_name: str
    confidence: float
    bbox_xyxyn: tuple[float, float, float, float]
    area_ratio: float | None  # aire du masque / aire de l'image
    alternatives: list[dict] = field(default_factory=list)  # classes concurrentes sur la meme zone


class Detector(Protocol):
    model_version: str

    def __call__(self, image_path: Path) -> list[Detection]: ...


@dataclass
class VisionResult:
    claim_id: str
    evidences: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0


def polygon_area(xy: np.ndarray) -> float:
    """Aire d'un polygone (formule du lacet) ; xy de forme (n, 2)."""
    if len(xy) < 3:
        return 0.0
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


class YoloDetector:
    """Enveloppe Ultralytics. Charge le modele une seule fois."""

    def __init__(self, weights: Path, imgsz: int = 640, conf: float = CONF_THRESHOLD, device: str | None = None):
        from ultralytics import YOLO  # import tardif : les tests n'en ont pas besoin

        self.model = YOLO(str(weights))
        self.imgsz, self.conf, self.device = imgsz, conf, device
        digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()[:12]
        self.model_version = f"{Path(weights).parent.parent.name}@sha256:{digest}"

    def __call__(self, image_path: Path) -> list[Detection]:
        r = self.model.predict(source=str(image_path), imgsz=self.imgsz, conf=self.conf,
                               device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        polygons = r.masks.xyn if r.masks is not None else [None] * len(r.boxes)
        detections = []
        for cls_id, conf, box, poly in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                           r.boxes.xyxyn.tolist(), polygons):
            area = polygon_area(np.asarray(poly)) if poly is not None and len(poly) else None
            detections.append(Detection(r.names[int(cls_id)], float(conf), tuple(box), area))
        return detections


def box_iou(a: tuple, b: tuple) -> float:
    """Recouvrement (intersection / union) de deux boites xyxy normalisees."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_overlapping(detections: list[Detection], iou: float = MERGE_IOU) -> list[Detection]:
    """Fusionne les detections qui couvrent la meme zone (IoU > seuil), toutes classes confondues.

    La plus confiante est gardee ; les autres classes sont conservees dans `alternatives`,
    pour que l'hesitation du modele reste visible au lieu de compter deux fois le meme dommage.
    """
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        twin = next((k for k in kept if box_iou(k.bbox_xyxyn, det.bbox_xyxyn) > iou), None)
        if twin is None:
            kept.append(Detection(det.cls_name, det.confidence, det.bbox_xyxyn, det.area_ratio, list(det.alternatives)))
        elif det.cls_name != twin.cls_name and all(a["class"] != det.cls_name for a in twin.alternatives):
            twin.alternatives.append({"class": det.cls_name, "class_fr": CLASS_FR.get(det.cls_name, det.cls_name),
                                      "confidence": round(det.confidence, 3)})
    return kept


def slugify(text: str) -> str:
    """Transforme un nom de fichier en fragment compatible avec ^ev-[a-z0-9-]+$."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "image"


def visual_extent(total_area: float | None) -> str:
    """Etendue visuelle (et non gravite reelle) d'apres la surface des masques."""
    if total_area is None:
        return "inconnue"
    if total_area < 0.01:
        return "faible"
    return "moyenne" if total_area < 0.10 else "importante"


def load_evidence_item_schema(path: Path = SCHEMA_PATH) -> dict:
    schema = json.loads(path.read_text(encoding="utf-8"))
    return schema["properties"]["evidences"]["items"]


class VisionAgent:
    """Analyse les images d'un dossier et produit des preuves EvidenceStore."""

    def __init__(self, detector: Detector | None = None, weights: Path | None = None,
                 detector_factory: Callable[[Path], Detector] = YoloDetector, schema_path: Path = SCHEMA_PATH):
        self._detector = detector
        self._weights = Path(weights or os.environ.get("VERICLAIM_VISION_WEIGHTS", DEFAULT_WEIGHTS))
        self._factory = detector_factory
        self._model_error: str | None = None
        self._item_schema = load_evidence_item_schema(schema_path)

    # ------------------------------------------------------------------ modele
    def _get_detector(self) -> Detector | None:
        if self._detector is None and self._model_error is None:
            if not self._weights.is_file():
                self._model_error = f"poids introuvables : {self._weights.name}"
            else:
                try:
                    self._detector = self._factory(self._weights)
                except Exception as exc:  # torch absent, fichier corrompu, GPU indisponible...
                    self._model_error = f"{type(exc).__name__}: {exc}"
        return self._detector

    # ------------------------------------------------------------------ API
    def analyze(self, claim_id: str, image_refs: list[str], base_dir: Path | None = None) -> VisionResult:
        start = time.perf_counter()
        result = VisionResult(claim_id=claim_id)
        used_ids: set[str] = set()
        for ref in image_refs:
            path = Path(ref) if base_dir is None else (Path(base_dir) / ref)
            evidence, error = self._analyze_one(ref, path)
            evidence["evidence_id"] = self._unique_id(evidence["evidence_id"], used_ids)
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

    @staticmethod
    def _unique_id(base: str, used: set[str]) -> str:
        candidate, i = base, 2
        while candidate in used:
            candidate, i = f"{base}-{i}", i + 1
        used.add(candidate)
        return candidate

    # ------------------------------------------------------------------ une image
    def _analyze_one(self, ref: str, path: Path) -> tuple[dict, dict | None]:
        name = Path(ref).name
        base = {"evidence_id": f"ev-image-{slugify(Path(name).stem)}", "source_type": "image",
                "source_ref": name}

        def status_evidence(status: str, claim: str, code: str | None, detail: str = "", **attrs):
            ev = {**base, "claim": claim, "confidence": 1.0,
                  "attributes": {"status": status, "model_prediction": False, "file_name": name, **attrs}}
            err = {"code": code, "source_ref": name, "detail": detail or claim} if code else None
            return ev, err

        if not path.is_file():
            return status_evidence("missing", f"La piece image {name} referencee dans le dossier est absente.",
                                   "invalid_input")
        ext = path.suffix.lower()
        if ext == ".svg":
            return self._read_svg(base, path), None
        if ext not in RASTER_EXTENSIONS:
            return status_evidence("unsupported_format", f"Le format {ext or '(aucun)'} de {name} n'est pas supporte.",
                                   "invalid_input")
        try:
            with Image.open(path) as im:
                im.load()  # decodage complet : detecte aussi les JPEG tronques
                width, height = im.size
        except Exception as exc:
            return status_evidence("low_quality", f"L'image {name} est illisible ou corrompue.", "low_quality",
                                   detail=f"{type(exc).__name__}: {exc}")
        if min(width, height) < MIN_SIDE_PX:
            return status_evidence("low_quality",
                                   f"L'image {name} est trop petite ({width}x{height} px) pour une analyse fiable.",
                                   "low_quality", image_size=[width, height])

        detector = self._get_detector()
        if detector is None:
            return status_evidence("model_unavailable",
                                   f"L'image {name} n'a pas pu etre analysee : modele de vision indisponible.",
                                   "extraction_failed", detail=self._model_error or "", image_size=[width, height])
        t0 = time.perf_counter()
        try:
            raw = detector(path)
            detections = merge_overlapping(raw)
        except Exception as exc:
            return status_evidence("model_error", f"L'analyse de l'image {name} a echoue.", "extraction_failed",
                                   detail=f"{type(exc).__name__}: {exc}", image_size=[width, height])
        inference_ms = round(1000 * (time.perf_counter() - t0), 1)
        evidence = self._detections_evidence(base, name, (width, height), detections,
                                             detector.model_version, inference_ms)
        evidence["attributes"]["n_raw_detections"] = len(raw)
        return evidence, None

    def _detections_evidence(self, base: dict, name: str, size: tuple[int, int], detections: list[Detection],
                             model_version: str, inference_ms: float) -> dict:
        common = {"file_name": name, "image_size": list(size), "method": "yolo26s-seg-vehide",
                  "model_prediction": True, "model_version": model_version, "conf_threshold": CONF_THRESHOLD,
                  "merge_iou": MERGE_IOU,
                  "inference_ms": inference_ms}
        if not detections:
            return {**base, "confidence": NO_DETECTION_CONFIDENCE,
                    "claim": (f"Le modele de vision ne detecte aucun dommage sur {name} au-dessus du seuil "
                              f"{CONF_THRESHOLD}. Cela ne prouve pas l'absence de dommage "
                              f"(rappel mesure : {MODEL_RECALL_VAL})."),
                    "attributes": {**common, "status": "no_damage_detected", "damage_classes": [],
                                   "n_detections": 0, "visual_extent": "aucune detection"}}

        areas = [d.area_ratio for d in detections if d.area_ratio is not None]
        total_area = round(min(1.0, sum(areas)), 4) if areas else None
        classes = list(dict.fromkeys(d.cls_name for d in detections))
        def describe(d: Detection) -> str:
            alt = "".join(f", ou {a['class_fr']} {a['confidence']:.2f}" for a in d.alternatives)
            return f"{CLASS_FR.get(d.cls_name, d.cls_name)} ({d.confidence:.2f}{alt})"

        listed = ", ".join(describe(d) for d in detections[:5])
        return {**base, "confidence": round(detections[0].confidence, 3),
                "claim": (f"Le modele de vision detecte {len(detections)} dommage(s) sur {name} : {listed}. "
                          f"Etendue visuelle {visual_extent(total_area)}."),
                "attributes": {
                    **common, "status": "analyzed", "n_detections": len(detections),
                    "damage_classes": classes, "damage_classes_fr": [CLASS_FR.get(c, c) for c in classes],
                    "max_confidence": round(detections[0].confidence, 3),
                    "ambiguous_class_regions": sum(1 for d in detections if d.alternatives),
                    "total_area_ratio": total_area, "visual_extent": visual_extent(total_area),
                    "detections": [{"class": d.cls_name, "class_fr": CLASS_FR.get(d.cls_name, d.cls_name),
                                    "confidence": round(d.confidence, 3),
                                    "bbox_xyxyn": [round(v, 4) for v in d.bbox_xyxyn],
                                    "area_ratio": None if d.area_ratio is None else round(d.area_ratio, 4),
                                    "alternatives": d.alternatives}
                                   for d in detections[:MAX_DETECTIONS_LISTED]],
                }}

    @staticmethod
    def _read_svg(base: dict, path: Path) -> dict:
        """Image synthetique dessinee : on lit ses metadonnees, on ne pretend pas l'avoir analysee."""
        ns = {"svg": "http://www.w3.org/2000/svg"}
        root = ET.parse(path).getroot()
        title = (root.findtext("svg:title", default="", namespaces=ns) or "").strip()
        desc = (root.findtext("svg:desc", default="", namespaces=ns) or "").strip()
        text = f"{title} {desc}"
        if SVG_NO_DAMAGE.search(text):
            described = False
        elif SVG_DAMAGE.search(text):
            described = True
        else:
            described = None
        return {**base, "confidence": SVG_CONFIDENCE,
                "claim": f"Les metadonnees de l'image synthetique {path.name} indiquent : {desc or title or 'aucune description'}",
                "attributes": {"status": "synthetic_metadata", "method": "svg-metadata", "model_prediction": False,
                               "file_name": path.name, "svg_title": title, "svg_desc": desc,
                               "damage_described": described}}


# ---------------------------------------------------------------------- CLI
def image_refs_from_claim(claim: dict) -> list[str]:
    """Accepte les deux formats du depot : sample-claim (objets) et synthetic-dataset (chaines)."""
    refs = []
    for att in claim.get("attachments", []):
        if isinstance(att, dict):
            if att.get("type") == "image":
                refs.append(att["path"])
        elif Path(att).suffix.lower() in RASTER_EXTENSIONS | {".svg"}:
            refs.append(att)
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision Agent VeriClaim")
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--claim-id", default=None, help="obligatoire si le fichier contient une liste de dossiers")
    parser.add_argument("--weights", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.claim.read_text(encoding="utf-8"))
    claim = next(c for c in data if c["claim_id"] == args.claim_id) if isinstance(data, list) else data
    result = VisionAgent(weights=args.weights).analyze(claim["claim_id"], image_refs_from_claim(claim),
                                                       base_dir=args.claim.parent)
    print(json.dumps(result.__dict__, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Conversion des annotations VehiDE (format VIA simplifie) vers le format YOLO segmentation.

Format d'entree (verifie dans notebooks/01_vehide_exploration.ipynb) :
    {"<image>.jpg": {"name": "<image>.jpg",
                     "regions": [{"all_x": [...], "all_y": [...], "class": "tray_son"}, ...]}}

Format de sortie (Ultralytics, une ligne par polygone, coordonnees normalisees dans [0, 1]) :
    <class_id> x1 y1 x2 y2 ... xn yn

Regles de nettoyage (justifiees par l'exploration) :
    1. Exclure les miniatures "Thumbnail*" (204x153 px) : doublons, dont 65 entre train et val.
    2. Ramener toutes les coordonnees dans l'image.
    3. Supprimer les regions qui debordent de plus de 10 % (annotation erronee).
    4. Supprimer les polygones de surface quasi nulle apres recadrage.

Usage (depuis la racine du depot) :
    python -m src.vision.via_to_yolo                 # conversion complete
    python -m src.vision.via_to_yolo --limit 50      # test rapide sur 50 images par split
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

# Ordre fige des classes : l'indice est l'identifiant YOLO. Ne pas modifier apres entrainement.
CLASS_NAMES: list[str] = ["tray_son", "mop_lom", "rach", "mat_bo_phan", "be_den", "thung", "vo_kinh"]
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
CLASS_FR: dict[str, str] = {
    "tray_son": "rayure peinture",
    "mop_lom": "bosse/enfoncement",
    "rach": "dechirure/fissure",
    "mat_bo_phan": "piece manquante",
    "be_den": "feu/phare casse",
    "thung": "perforation",
    "vo_kinh": "vitre brisee",
}

RATIO_MAX = 1.10      # debordement tolere au-dela du bord de l'image
MIN_REL_AREA = 1e-5   # surface minimale relative d'un polygone (~20 px2 sur 1632x1224)

# Chemins VehiDE tels qu'extraits de l'archive Kaggle (dossier image en double)
SPLITS = {
    "train": {"ann": "0Train_via_annos.json", "img_dir": Path("image") / "image"},
    "val": {"ann": "0Val_via_annos.json", "img_dir": Path("validation") / "validation"},
}


@dataclass
class SplitReport:
    """Compteurs de conversion d'un split, ecrits dans conversion_report.json."""
    images_in: int = 0
    images_out: int = 0
    images_empty: int = 0
    thumbnails_skipped: int = 0
    missing_files: list[str] = field(default_factory=list)
    regions_in: int = 0
    regions_out: int = 0
    dropped: Counter = field(default_factory=Counter)
    classes_out: Counter = field(default_factory=Counter)


def polygon_area(xs: np.ndarray, ys: np.ndarray) -> float:
    """Aire d'un polygone (formule du lacet)."""
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1))))


def region_to_yolo_line(region: dict, width: int, height: int) -> tuple[str | None, str]:
    """Convertit une region VIA en ligne YOLO.

    Retourne (ligne, raison) : ligne vaut None si la region est rejetee, raison explique pourquoi.
    """
    cls = region.get("class")
    if cls not in CLASS_TO_ID:
        return None, "classe_inconnue"
    xs = np.asarray(region.get("all_x") or [], dtype=float)
    ys = np.asarray(region.get("all_y") or [], dtype=float)
    if len(xs) != len(ys):
        return None, "longueurs_x_y_differentes"
    if len(xs) < 3:
        return None, "moins_de_3_points"
    if max(xs.max() / width, ys.max() / height) > RATIO_MAX:
        return None, "debordement_sup_10pct"
    xs, ys = xs.clip(0, width - 1), ys.clip(0, height - 1)
    if polygon_area(xs, ys) / (width * height) < MIN_REL_AREA:
        return None, "surface_quasi_nulle"
    coords = np.column_stack([xs / width, ys / height]).ravel()
    return f"{CLASS_TO_ID[cls]} " + " ".join(f"{c:.6f}" for c in coords), "ok"


def place_image(src: Path, dst: Path, mode: str) -> None:
    """Rend l'image disponible dans le dossier YOLO sans dupliquer 2 Go si possible.

    hardlink : meme fichier sur le disque, aucun espace en plus (meme volume NTFS requis).
    copy     : copie classique (repli automatique si le hardlink echoue).
    """
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def convert_split(split: str, vehide_dir: Path, out_dir: Path, mode: str, limit: int | None) -> SplitReport:
    """Convertit un split VehiDE et ecrit images/<split> et labels/<split>."""
    cfg = SPLITS[split]
    with open(vehide_dir / cfg["ann"], encoding="utf-8-sig") as f:
        raw = json.load(f)
    img_src_dir = vehide_dir / cfg["img_dir"]
    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    rep = SplitReport()
    names = sorted(raw)[:limit] if limit else sorted(raw)
    for key in names:
        entry = raw[key]
        name = entry.get("name", key)
        rep.images_in += 1
        if name.startswith("Thumbnail"):
            rep.thumbnails_skipped += 1
            continue
        src = img_src_dir / name
        if not src.is_file():
            rep.missing_files.append(name)
            continue
        with Image.open(src) as im:
            width, height = im.size

        lines = []
        for region in entry.get("regions") or []:
            rep.regions_in += 1
            line, reason = region_to_yolo_line(region, width, height)
            if line is None:
                rep.dropped[reason] += 1
            else:
                lines.append(line)
                rep.classes_out[region["class"]] += 1

        place_image(src, img_out / name, mode)
        # Un fichier vide est valide pour YOLO : image d'arriere-plan sans dommage.
        (lbl_out / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        rep.images_out += 1
        rep.regions_out += len(lines)
        rep.images_empty += not lines
    return rep


def write_dataset_yaml(out_dir: Path) -> Path:
    """Ecrit le fichier de configuration lu par Ultralytics (sans dependre de PyYAML)."""
    yaml_path = out_dir / "vehide-seg.yaml"
    lines = [
        "# Genere par src/vision/via_to_yolo.py - VehiDE (Apache 2.0) au format YOLO segmentation",
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)],
    ]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="VehiDE (VIA) -> YOLO segmentation")
    parser.add_argument("--vehide-dir", type=Path, default=Path("data/vehide"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/vehide/yolo"))
    parser.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    parser.add_argument("--limit", type=int, default=None, help="nombre max d'images par split (test)")
    args = parser.parse_args()

    report = {}
    for split in SPLITS:
        rep = convert_split(split, args.vehide_dir, args.out_dir, args.mode, args.limit)
        report[split] = {
            "images_in": rep.images_in, "images_out": rep.images_out,
            "images_sans_region": rep.images_empty, "miniatures_exclues": rep.thumbnails_skipped,
            "fichiers_manquants": rep.missing_files, "regions_in": rep.regions_in,
            "regions_out": rep.regions_out, "regions_rejetees": dict(rep.dropped),
            "classes_out": {c: rep.classes_out[c] for c in CLASS_NAMES},
        }
        print(f"[{split}] images {rep.images_out}/{rep.images_in} | miniatures exclues {rep.thumbnails_skipped} | "
              f"regions {rep.regions_out}/{rep.regions_in} | rejetees {dict(rep.dropped)} | "
              f"fichiers manquants {len(rep.missing_files)}")

    report["regles"] = {"ratio_max": RATIO_MAX, "min_rel_area": MIN_REL_AREA, "classes": CLASS_NAMES}
    (args.out_dir / "conversion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    yaml_path = write_dataset_yaml(args.out_dir)
    print(f"Configuration YOLO : {yaml_path}")


if __name__ == "__main__":
    main()

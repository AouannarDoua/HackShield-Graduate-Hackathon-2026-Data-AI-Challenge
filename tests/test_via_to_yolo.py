"""Tests de la conversion VehiDE -> YOLO. N'utilisent pas le vrai dataset (donnees fabriquees)."""
import json

import pytest
from PIL import Image

from src.vision.via_to_yolo import CLASS_TO_ID, convert_split, region_to_yolo_line, write_dataset_yaml

W, H = 200, 100


def test_valid_region_is_normalized():
    line, reason = region_to_yolo_line({"all_x": [0, 100, 100], "all_y": [0, 0, 50], "class": "mop_lom"}, W, H)
    assert reason == "ok"
    values = line.split()
    assert int(values[0]) == CLASS_TO_ID["mop_lom"]
    coords = [float(v) for v in values[1:]]
    assert coords == pytest.approx([0.0, 0.0, 0.5, 0.0, 0.5, 0.5])
    assert all(0.0 <= c <= 1.0 for c in coords)


def test_small_overflow_is_clipped_inside_image():
    line, reason = region_to_yolo_line({"all_x": [-4, 203, 203], "all_y": [0, 0, 101], "class": "rach"}, W, H)
    assert reason == "ok"
    assert all(0.0 <= float(c) <= 1.0 for c in line.split()[1:])


@pytest.mark.parametrize("region, expected", [
    ({"all_x": [0, 300, 300], "all_y": [0, 0, 50], "class": "rach"}, "debordement_sup_10pct"),
    ({"all_x": [0, 1], "all_y": [0, 1], "class": "rach"}, "moins_de_3_points"),
    ({"all_x": [0, 1, 2], "all_y": [0, 1], "class": "rach"}, "longueurs_x_y_differentes"),
    ({"all_x": [10, 10, 10], "all_y": [0, 5, 9], "class": "rach"}, "surface_quasi_nulle"),
    ({"all_x": [0, 100, 100], "all_y": [0, 0, 50], "class": "inconnue"}, "classe_inconnue"),
])
def test_invalid_regions_are_rejected_with_reason(region, expected):
    line, reason = region_to_yolo_line(region, W, H)
    assert line is None
    assert reason == expected


def test_convert_split_skips_thumbnails_and_writes_labels(tmp_path):
    vehide = tmp_path / "vehide"
    img_dir = vehide / "image" / "image"
    img_dir.mkdir(parents=True)
    for name in ["a.jpg", "Thumbnaila.jpg", "empty.jpg"]:
        Image.new("RGB", (W, H)).save(img_dir / name)
    ann = {
        "a.jpg": {"name": "a.jpg", "regions": [
            {"all_x": [0, 100, 100], "all_y": [0, 0, 50], "class": "tray_son"},
            {"all_x": [0, 300, 300], "all_y": [0, 0, 50], "class": "tray_son"},  # rejetee
        ]},
        "Thumbnaila.jpg": {"name": "Thumbnaila.jpg", "regions": [
            {"all_x": [0, 10, 10], "all_y": [0, 0, 5], "class": "tray_son"}]},
        "empty.jpg": {"name": "empty.jpg", "regions": [
            {"all_x": [5, 5, 5], "all_y": [0, 1, 2], "class": "vo_kinh"}]},  # rejetee -> image vide
        "missing.jpg": {"name": "missing.jpg", "regions": []},
    }
    (vehide / "0Train_via_annos.json").write_text(json.dumps(ann), encoding="utf-8")
    out = tmp_path / "yolo"

    rep = convert_split("train", vehide, out, mode="copy", limit=None)

    assert rep.images_in == 4 and rep.images_out == 2
    assert rep.thumbnails_skipped == 1 and rep.missing_files == ["missing.jpg"]
    assert rep.regions_out == 1 and rep.images_empty == 1
    assert rep.dropped == {"debordement_sup_10pct": 1, "surface_quasi_nulle": 1}
    assert (out / "labels" / "train" / "a.txt").read_text().startswith("0 ")
    assert (out / "labels" / "train" / "empty.txt").read_text() == ""
    assert not (out / "images" / "train" / "Thumbnaila.jpg").exists()

    yaml_text = write_dataset_yaml(out).read_text()
    assert "train: images/train" in yaml_text and "6: vo_kinh" in yaml_text

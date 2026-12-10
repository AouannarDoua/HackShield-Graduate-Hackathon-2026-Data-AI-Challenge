"""Tests du Vision Agent. N'ont besoin ni de VehiDE, ni de YOLO, ni de GPU :
le detecteur est remplace par un faux detecteur aux sorties connues."""
import json
import re
from pathlib import Path

import jsonschema
import pytest
from PIL import Image

from src.agents.vision_agent import (NO_DETECTION_CONFIDENCE, REPO_ROOT, Detection, VisionAgent,
                                     image_refs_from_claim, load_evidence_item_schema)

SAMPLE = REPO_ROOT / "data" / "sample-claim"
ITEM_SCHEMA = load_evidence_item_schema()
ID_PATTERN = re.compile(r"^ev-[a-z0-9-]+$")


class FakeDetector:
    model_version = "fake@test"

    def __init__(self, detections=None, fail=False):
        self.detections, self.fail, self.calls = detections or [], fail, 0

    def __call__(self, image_path):
        self.calls += 1
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        return self.detections


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "Photo Avant.JPG"
    Image.new("RGB", (800, 600), "gray").save(path, format="JPEG")
    return path


def assert_valid(evidence):
    jsonschema.validate(evidence, ITEM_SCHEMA)
    assert ID_PATTERN.match(evidence["evidence_id"])


def test_detections_become_one_traceable_evidence(photo):
    dets = [Detection("tray_son", 0.41, (0.1, 0.1, 0.3, 0.2), 0.02),
            Detection("mop_lom", 0.83, (0.4, 0.4, 0.8, 0.9), 0.15)]
    res = VisionAgent(detector=FakeDetector(dets)).analyze("CLM-T", [str(photo)])
    assert res.errors == [] and len(res.evidences) == 1
    ev = res.evidences[0]
    assert_valid(ev)
    assert ev["evidence_id"] == "ev-image-photo-avant"
    assert ev["confidence"] == 0.83                        # meilleure detection en premier
    a = ev["attributes"]
    assert a["status"] == "analyzed" and a["model_prediction"] is True
    assert a["damage_classes"] == ["mop_lom", "tray_son"]
    assert a["total_area_ratio"] == 0.17 and a["visual_extent"] == "importante"
    assert "bosse" in ev["claim"]


def test_no_detection_is_not_presented_as_proof_of_no_damage(photo):
    ev = VisionAgent(detector=FakeDetector([])).analyze("CLM-T", [str(photo)]).evidences[0]
    assert_valid(ev)
    assert ev["attributes"]["status"] == "no_damage_detected"
    assert ev["confidence"] == NO_DETECTION_CONFIDENCE
    assert "ne prouve pas" in ev["claim"]


def test_missing_image_is_explicit(tmp_path):
    res = VisionAgent(detector=FakeDetector()).analyze("CLM-T", ["absente.jpg"], base_dir=tmp_path)
    assert res.evidences[0]["attributes"]["status"] == "missing"
    assert res.errors[0]["code"] == "invalid_input"


def test_truncated_jpeg_is_low_quality_and_never_sent_to_model(tmp_path, photo):
    data = photo.read_bytes()
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(data[: len(data) // 2])
    detector = FakeDetector([Detection("rach", 0.9, (0, 0, 1, 1), 0.5)])
    res = VisionAgent(detector=detector).analyze("CLM-T", [str(broken)])
    assert res.evidences[0]["attributes"]["status"] == "low_quality"
    assert res.errors[0]["code"] == "low_quality"
    assert detector.calls == 0


def test_tiny_image_is_low_quality(tmp_path):
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (204, 153)).save(tiny)                 # taille des miniatures VehiDE
    res = VisionAgent(detector=FakeDetector()).analyze("CLM-T", [str(tiny)])
    assert res.evidences[0]["attributes"]["status"] == "low_quality"


def test_unsupported_format(tmp_path):
    doc = tmp_path / "scan.pdf"
    doc.write_bytes(b"%PDF-1.4")
    res = VisionAgent(detector=FakeDetector()).analyze("CLM-T", [str(doc)])
    assert res.evidences[0]["attributes"]["status"] == "unsupported_format"
    assert res.errors[0]["code"] == "invalid_input"


def test_model_unavailable_gives_no_fake_prediction(photo, tmp_path):
    agent = VisionAgent(weights=tmp_path / "absent.pt")
    res = agent.analyze("CLM-T", [str(photo)])
    ev = res.evidences[0]
    assert ev["attributes"]["status"] == "model_unavailable"
    assert ev["attributes"]["model_prediction"] is False
    assert res.errors[0]["code"] == "extraction_failed"


def test_model_crash_is_caught(photo):
    res = VisionAgent(detector=FakeDetector(fail=True)).analyze("CLM-T", [str(photo)])
    assert res.evidences[0]["attributes"]["status"] == "model_error"
    assert "CUDA" in res.errors[0]["detail"]


def test_official_svg_samples_are_read_as_metadata_not_predictions():
    claim = json.loads((SAMPLE / "claim.json").read_text(encoding="utf-8"))
    detector = FakeDetector()
    res = VisionAgent(detector=detector).analyze(claim["claim_id"], image_refs_from_claim(claim), base_dir=SAMPLE)
    assert res.errors == [] and detector.calls == 0
    by_file = {e["source_ref"]: e for e in res.evidences}
    for ev in res.evidences:
        assert_valid(ev)
        assert ev["attributes"]["model_prediction"] is False
    assert by_file["damage-left-side.svg"]["attributes"]["damage_described"] is True
    assert by_file["damage-front-bumper.svg"]["attributes"]["damage_described"] is False
    assert by_file["damage-rear-view.svg"]["attributes"]["damage_described"] is False


def test_synthetic_dataset_refs_and_unique_ids(tmp_path, photo):
    claims = json.loads((REPO_ROOT / "data" / "synthetic-dataset" / "claims.json").read_text(encoding="utf-8"))
    assert image_refs_from_claim(claims[0]) == ["../sample-claim/damage-left-side.svg"]
    assert image_refs_from_claim(claims[3]) == []           # CLM-SYN-004 : aucune image
    same_name = tmp_path / "sub" / photo.name
    same_name.parent.mkdir()
    same_name.write_bytes(photo.read_bytes())
    res = VisionAgent(detector=FakeDetector()).analyze("CLM-T", [str(photo), str(same_name)])
    ids = [e["evidence_id"] for e in res.evidences]
    assert len(set(ids)) == 2 and ids[1].endswith("-2")


def test_same_zone_with_two_classes_is_merged_and_hesitation_kept(photo):
    # cas reel observe : dechirure 0.51 et perforation 0.26 sur presque la meme boite
    dets = [Detection("thung", 0.26, (0.5516, 0.4675, 0.7086, 0.6354), 0.0066),
            Detection("rach", 0.51, (0.5506, 0.4690, 0.7061, 0.6358), 0.0071),
            Detection("tray_son", 0.64, (0.46, 0.03, 0.73, 0.16), 0.024)]
    ev = VisionAgent(detector=FakeDetector(dets)).analyze("CLM-T", [str(photo)]).evidences[0]
    assert_valid(ev)
    a = ev["attributes"]
    assert a["n_raw_detections"] == 3 and a["n_detections"] == 2
    rach = next(d for d in a["detections"] if d["class"] == "rach")
    assert rach["alternatives"] == [{"class": "thung", "class_fr": "perforation", "confidence": 0.26}]
    assert a["ambiguous_class_regions"] == 1
    assert "ou perforation 0.26" in ev["claim"]
    assert a["total_area_ratio"] == round(0.024 + 0.0071, 4)   # la zone n'est comptee qu'une fois


def test_distinct_zones_are_not_merged():
    from src.agents.vision_agent import merge_overlapping
    dets = [Detection("rach", 0.5, (0.0, 0.0, 0.2, 0.2), None), Detection("thung", 0.4, (0.5, 0.5, 0.7, 0.7), None)]
    assert len(merge_overlapping(dets)) == 2

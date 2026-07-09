import json
from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.eval import UnidataAlprDatasetAdapter, evaluate_spike2_phase1, write_spike2_phase1_report
from heimdall_vision.models import FakePlateReader, FakeVehicleDetector


def _dataset(root: Path, plate_text: str) -> list:
    images = root / "images"
    images.mkdir()
    image_path = images / "sample.png"
    cv2.imwrite(str(image_path), np.zeros((40, 60, 3), dtype=np.uint8))
    (root / "annotations.json").write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "file_name": "images/sample.png",
                        "image_id": "sample",
                        "plate_text": plate_text,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return UnidataAlprDatasetAdapter(root).load()


def test_spike2_phase1_eval_returns_aggregate_only_record(tmp_path: Path) -> None:
    samples = _dataset(tmp_path, "SECRET-123")

    evaluation = evaluate_spike2_phase1(
        samples=samples,
        detector=FakeVehicleDetector(),
        primary_reader=FakePlateReader(text="SECRET123"),
        dataset_kind="unidata",
    )
    serialized = json.dumps(evaluation.to_record())

    assert evaluation.primary_ocr.metrics.overall.lax_accuracy == 1.0
    assert evaluation.detection_sanity.samples_with_vehicle_detection == 1
    assert "SECRET" not in serialized


def test_spike2_phase1_report_is_aggregate_only(tmp_path: Path) -> None:
    samples = _dataset(tmp_path, "AA CT-910")
    evaluation = evaluate_spike2_phase1(
        samples=samples,
        detector=FakeVehicleDetector(),
        primary_reader=FakePlateReader(text="AACT910"),
        dataset_kind="unidata",
    )

    report_path = write_spike2_phase1_report(tmp_path / "report.md", evaluation)
    text = report_path.read_text(encoding="utf-8")

    assert "Lax accuracy" in text
    assert "Strict accuracy" not in text
    assert "AA CT-910" not in text
    assert report_path.with_suffix(".json").exists()

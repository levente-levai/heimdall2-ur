import sys
from types import SimpleNamespace

import numpy as np
import pytest

from heimdall_vision.models import (
    FakePlateReader,
    FakeVehicleDetector,
    FastAlprPlateReader,
    ModelLoadError,
    PlateRead,
    UltralyticsVehicleDetector,
    VehicleDetectionResult,
)


def test_fake_vehicle_detector_returns_scaled_bbox() -> None:
    detector = FakeVehicleDetector(bbox_fraction=(0.1, 0.2, 0.9, 0.8))
    detections = detector.detect(np.zeros((100, 200, 3), dtype=np.uint8))

    assert detections == [
        VehicleDetectionResult(
            bbox_xyxy=(20.0, 20.0, 180.0, 80.0),
            label="car",
            confidence=0.95,
            attributes={"model": "fake"},
        )
    ]


def test_fake_plate_reader_anchors_plate_to_vehicle() -> None:
    vehicle = VehicleDetectionResult(bbox_xyxy=(10.0, 20.0, 110.0, 120.0), label="car", confidence=0.9)
    reads = FakePlateReader(text="AA CT-910").read(np.zeros((160, 200, 3), dtype=np.uint8), [vehicle])

    assert reads == [
        PlateRead(
            text="AA CT-910",
            confidence=0.9,
            bbox_xyxy=(45.0, 90.0, 75.0, 102.0),
            vehicle_bbox_xyxy=vehicle.bbox_xyxy,
            sharpness=100.0,
            attributes={"model": "fake"},
        )
    ]


def test_ultralytics_vehicle_detector_filters_vehicle_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBoxes:
        xyxy = np.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=float)
        conf = np.asarray([0.8, 0.9], dtype=float)
        cls = np.asarray([2, 0], dtype=float)

    class FakeModel:
        names = {0: "person", 2: "car"}

        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def predict(self, **kwargs):
            assert kwargs["conf"] == 0.4
            assert kwargs["device"] == "cpu"
            return [SimpleNamespace(boxes=FakeBoxes())]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeModel))

    detector = UltralyticsVehicleDetector(model_path="model.pt", confidence_threshold=0.4, device="cpu")
    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))

    assert detections == [
        VehicleDetectionResult(
            bbox_xyxy=(1.0, 2.0, 3.0, 4.0),
            label="car",
            confidence=0.8,
            attributes={"model": "ultralytics", "class_id": 2},
        )
    ]


def test_ultralytics_vehicle_detector_raises_model_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_import_error(_name: str):
        raise ImportError("missing")

    monkeypatch.setattr("heimdall_vision.models.ultralytics.importlib.import_module", raise_import_error)

    with pytest.raises(ModelLoadError):
        UltralyticsVehicleDetector().detect(np.zeros((10, 10, 3), dtype=np.uint8))


def test_fastalpr_plate_reader_offsets_vehicle_crop_results(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFastAlpr:
        def predict(self, image):
            assert image.shape[:2] == (100, 100)
            return [{"text": "AA CT-910", "confidence": 0.88, "bbox": [10, 20, 30, 10]}]

    monkeypatch.setitem(sys.modules, "fast_alpr", SimpleNamespace(ALPR=FakeFastAlpr))
    vehicle = VehicleDetectionResult(bbox_xyxy=(50.0, 60.0, 150.0, 160.0), label="car", confidence=0.9)

    reads = FastAlprPlateReader(confidence_threshold=0.5).read(np.zeros((200, 240, 3), dtype=np.uint8), [vehicle])

    assert len(reads) == 1
    assert reads[0].text == "AA CT-910"
    assert reads[0].confidence == 0.88
    assert reads[0].bbox_xyxy == (60.0, 80.0, 90.0, 90.0)
    assert reads[0].vehicle_bbox_xyxy == vehicle.bbox_xyxy


def test_fastalpr_plate_reader_parses_nested_alpr_result(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFastAlpr:
        def predict(self, image):
            return [
                SimpleNamespace(
                    detection=SimpleNamespace(
                        confidence=0.8,
                        bounding_box=SimpleNamespace(x1=1, y1=2, x2=11, y2=12),
                    ),
                    ocr=SimpleNamespace(text="MA0493", confidence=[0.9, 1.0]),
                )
            ]

    monkeypatch.setitem(sys.modules, "fast_alpr", SimpleNamespace(ALPR=FakeFastAlpr))

    reads = FastAlprPlateReader(confidence_threshold=0.0).read(np.zeros((20, 20, 3), dtype=np.uint8))

    assert reads[0].text == "MA0493"
    assert reads[0].confidence == 0.95
    assert reads[0].bbox_xyxy == (1.0, 2.0, 11.0, 12.0)


def test_fastalpr_plate_reader_raises_model_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_import_error(_name: str):
        raise ImportError("missing")

    monkeypatch.setattr("heimdall_vision.models.fastalpr.importlib.import_module", raise_import_error)

    with pytest.raises(ModelLoadError):
        FastAlprPlateReader().read(np.zeros((10, 10, 3), dtype=np.uint8))

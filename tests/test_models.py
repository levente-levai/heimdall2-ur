import numpy as np

from heimdall_vision.models import FakePlateReader, FakeVehicleDetector, PlateRead, VehicleDetectionResult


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

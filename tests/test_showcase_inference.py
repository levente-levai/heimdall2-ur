import threading

import cv2
import numpy as np

from heimdall_vision.models import FakePlateReader, FakeVehicleDetector, VehicleDetectionResult
from heimdall_vision.showcase.inference import CameraInferenceService


def test_annotate_jpeg_renders_fake_model_overlay() -> None:
    jpeg = _solid_jpeg()
    service = CameraInferenceService(detector=FakeVehicleDetector(), plate_reader=FakePlateReader(text="ABC-123"))

    result = service.annotate_jpeg("camera-1", jpeg)

    assert result.fresh is True
    assert result.fallback_reason is None
    assert _decode(result.jpeg).sum() > _decode(jpeg).sum()


def test_busy_inference_returns_raw_frame_without_queueing() -> None:
    jpeg = _solid_jpeg()
    detector = _BlockingDetector()
    service = CameraInferenceService(detector=detector, plate_reader=FakePlateReader())
    first_result: list[bytes] = []

    thread = threading.Thread(target=lambda: first_result.append(service.annotate_jpeg("camera-1", jpeg).jpeg))
    thread.start()
    assert detector.started.wait(timeout=2)

    busy = service.annotate_jpeg("camera-1", jpeg)

    assert busy.fresh is False
    assert busy.fallback_reason == "busy"
    assert busy.jpeg == jpeg

    detector.release.set()
    thread.join(timeout=2)
    assert first_result
    assert first_result[0] != jpeg


class _BlockingDetector:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.fake = FakeVehicleDetector()

    def detect(self, image: np.ndarray) -> list[VehicleDetectionResult]:
        self.started.set()
        assert self.release.wait(timeout=2)
        return self.fake.detect(image)


def _solid_jpeg() -> bytes:
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    image[:] = (20, 20, 20)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _decode(jpeg: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return image

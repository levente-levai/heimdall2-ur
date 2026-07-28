"""On-demand showcase inference and overlay rendering."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from heimdall_vision.models import (
    FastAlprPlateReader,
    PlateRead,
    PlateReader,
    UltralyticsVehicleDetector,
    VehicleDetectionResult,
    VehicleDetector,
)
from heimdall_vision.output.overlay import OverlayRenderer
from heimdall_vision.pipeline import Detection, Frame, FrameContext


@dataclass(slots=True)
class InferenceOptions:
    """Runtime knobs for showcase inference."""

    yolo_model: str | Path = "yolo11n.pt"
    detector_confidence: float = 0.25
    plate_confidence: float = 0.25
    device: str = "cpu"
    max_long_side: int = 1280
    fastalpr_options: dict[str, Any] | None = None


@dataclass(slots=True)
class InferenceResult:
    """Annotated JPEG plus whether it was newly computed."""

    jpeg: bytes
    fresh: bool
    fallback_reason: str | None = None


class CameraInferenceService:
    """Run one inference at a time and return cached/raw frames while busy."""

    def __init__(
        self,
        *,
        options: InferenceOptions | None = None,
        detector: VehicleDetector | None = None,
        plate_reader: PlateReader | None = None,
        renderer: OverlayRenderer | None = None,
    ) -> None:
        self.options = options or InferenceOptions()
        self._detector = detector
        self._plate_reader = plate_reader
        self._renderer = renderer or OverlayRenderer()
        self._lock = threading.Lock()
        self._last_annotated: dict[str, bytes] = {}
        self._frame_ids: dict[str, int] = {}

    def annotate_jpeg(self, camera_id: str, jpeg: bytes) -> InferenceResult:
        """Return an annotated JPEG, or a non-queued fallback when inference is busy."""

        if not self._lock.acquire(blocking=False):
            return InferenceResult(
                jpeg=self._last_annotated.get(camera_id, jpeg),
                fresh=False,
                fallback_reason="busy",
            )
        try:
            annotated = self._annotate(camera_id, jpeg)
            self._last_annotated[camera_id] = annotated
            return InferenceResult(jpeg=annotated, fresh=True)
        finally:
            self._lock.release()

    def _annotate(self, camera_id: str, jpeg: bytes) -> bytes:
        image = _decode_jpeg(jpeg)
        image = _downscale(image, max_long_side=self.options.max_long_side)
        vehicles = self._vehicle_detector.detect(image)
        plates = self._plate_reader_model.read(image, vehicles)
        context = FrameContext(
            frame=Frame(
                frame_id=self._next_frame_id(camera_id),
                timestamp_s=time.time(),
                image=image,
                source_id=camera_id,
            ),
            detections=[*_vehicle_detections(vehicles), *_plate_detections(plates)],
        )
        rendered = self._renderer.render(context)
        return _encode_jpeg(rendered)

    def _next_frame_id(self, camera_id: str) -> int:
        frame_id = self._frame_ids.get(camera_id, 0)
        self._frame_ids[camera_id] = frame_id + 1
        return frame_id

    @property
    def _vehicle_detector(self) -> VehicleDetector:
        if self._detector is None:
            self._detector = UltralyticsVehicleDetector(
                model_path=self.options.yolo_model,
                confidence_threshold=self.options.detector_confidence,
                device=self.options.device,
            )
        return self._detector

    @property
    def _plate_reader_model(self) -> PlateReader:
        if self._plate_reader is None:
            self._plate_reader = FastAlprPlateReader(
                confidence_threshold=self.options.plate_confidence,
                device=self.options.device,
                options=self.options.fastalpr_options,
            )
        return self._plate_reader


def _decode_jpeg(jpeg: bytes) -> np.ndarray:
    data = np.frombuffer(jpeg, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("camera returned an invalid JPEG")
    return image


def _encode_jpeg(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("could not encode annotated JPEG")
    return encoded.tobytes()


def _downscale(image: np.ndarray, *, max_long_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    long_side = max(height, width)
    if long_side <= max_long_side:
        return image
    scale = max_long_side / long_side
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def _vehicle_detections(vehicles: Sequence[VehicleDetectionResult]) -> list[Detection]:
    return [
        Detection(
            bbox_xyxy=vehicle.bbox_xyxy,
            label=vehicle.label,
            confidence=vehicle.confidence,
            attributes=dict(vehicle.attributes),
        )
        for vehicle in vehicles
    ]


def _plate_detections(plates: Sequence[PlateRead]) -> list[Detection]:
    detections: list[Detection] = []
    for read in plates:
        bbox = read.bbox_xyxy or read.vehicle_bbox_xyxy
        if bbox is None:
            continue
        detections.append(
            Detection(
                bbox_xyxy=bbox,
                label=f"plate {read.text}",
                confidence=read.confidence,
                attributes={**read.attributes, "sharpness": read.sharpness},
            )
        )
    return detections

"""FastALPR-backed plate reader wrapper."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from heimdall_vision.models.base import ModelLoadError, PlateRead, VehicleDetectionResult
from heimdall_vision.pipeline.context import BBoxXYXY


class FastAlprPlateReader:
    """Thin lazy wrapper around FastALPR-style plate OCR."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.25,
        device: str = "auto",
        options: dict[str, Any] | None = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.options = options or {}
        self._reader: Any | None = None

    def read(self, image: np.ndarray, vehicles: Sequence[VehicleDetectionResult] = ()) -> list[PlateRead]:
        if not vehicles:
            return self._read_crop(image, origin=(0.0, 0.0), vehicle_bbox=None)

        reads: list[PlateRead] = []
        for vehicle in vehicles:
            crop, origin = _crop_vehicle(image, vehicle.bbox_xyxy)
            reads.extend(self._read_crop(crop, origin=origin, vehicle_bbox=vehicle.bbox_xyxy))
        return reads

    def _read_crop(
        self,
        image: np.ndarray,
        *,
        origin: tuple[float, float],
        vehicle_bbox: BBoxXYXY | None,
    ) -> list[PlateRead]:
        result = self._predict(image)
        return [
            read
            for read in _reads_from_result(
                result,
                origin=origin,
                vehicle_bbox=vehicle_bbox,
                image=image,
            )
            if read.confidence >= self.confidence_threshold
        ]

    def _predict(self, image: np.ndarray) -> Any:
        reader = self._load_reader()
        method = getattr(reader, "predict", None) or getattr(reader, "read", None) or getattr(reader, "run", None)
        if method is None:
            raise ModelLoadError("FastALPR reader exposes no predict/read/run method")
        return method(image)

    def _load_reader(self) -> Any:
        if self._reader is not None:
            return self._reader
        try:
            module = importlib.import_module("fast_alpr")
            reader_class = getattr(module, "ALPR", None) or getattr(module, "FastALPR", None)
            if reader_class is None:
                raise AttributeError("fast_alpr exposes neither ALPR nor FastALPR")
        except Exception as exc:
            raise ModelLoadError("FastALPR is not installed or could not be imported") from exc
        try:
            self._reader = reader_class(**self.options)
        except TypeError:
            self._reader = reader_class()
        return self._reader


def _reads_from_result(
    result: Any,
    *,
    origin: tuple[float, float],
    vehicle_bbox: BBoxXYXY | None,
    image: np.ndarray,
) -> list[PlateRead]:
    records = _flatten_result(result)
    reads: list[PlateRead] = []
    for record in records:
        text = _text_from_record(record)
        if text is None:
            continue
        confidence = _confidence_from_record(record)
        bbox = _offset_bbox(_bbox_from_record(record), origin)
        reads.append(
            PlateRead(
                text=str(text),
                confidence=confidence,
                bbox_xyxy=bbox,
                vehicle_bbox_xyxy=vehicle_bbox,
                sharpness=_crop_sharpness(image, _bbox_from_record(record)),
                attributes={"model": "fastalpr"},
            )
        )
    return reads


def _flatten_result(result: Any) -> list[Any]:
    if result is None:
        return []
    if isinstance(result, list):
        return result
    if isinstance(result, tuple):
        return list(result)
    plates = _get_value(result, "plates", "results", "detections")
    if isinstance(plates, list):
        return plates
    return [result]


def _get_value(record: Any, *names: str) -> Any:
    for name in names:
        if isinstance(record, dict) and name in record:
            return record[name]
        if hasattr(record, name):
            return getattr(record, name)
    return None


def _text_from_record(record: Any) -> str | None:
    direct = _get_value(record, "text", "plate", "plate_text", "number")
    if direct is not None:
        return str(direct)
    ocr = _get_value(record, "ocr")
    nested = _get_value(ocr, "text", "plate", "plate_text", "number") if ocr is not None else None
    return str(nested) if nested is not None else None


def _confidence_from_record(record: Any) -> float:
    direct = _get_value(record, "confidence", "conf", "score", "ocr_confidence")
    if direct is not None:
        return _confidence_to_float(direct)
    ocr = _get_value(record, "ocr")
    nested = _get_value(ocr, "confidence", "conf", "score", "ocr_confidence") if ocr is not None else None
    if nested is not None:
        return _confidence_to_float(nested)
    detection = _get_value(record, "detection")
    detection_confidence = _get_value(detection, "confidence", "conf", "score") if detection is not None else None
    return _confidence_to_float(detection_confidence)


def _confidence_to_float(raw: Any) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, (list, tuple)):
        values = [float(value) for value in raw]
        return sum(values) / len(values) if values else 0.0
    if hasattr(raw, "tolist"):
        return _confidence_to_float(raw.tolist())
    return float(raw)


def _bbox_from_record(record: Any) -> BBoxXYXY | None:
    raw = _get_value(record, "bbox_xyxy", "bbox", "box", "plate_bbox")
    if raw is None:
        detection = _get_value(record, "detection")
        raw = _get_value(detection, "bbox_xyxy", "bbox", "box", "plate_bbox", "bounding_box")
    if raw is None:
        return None
    if all(hasattr(raw, name) for name in ("x1", "y1", "x2", "y2")):
        return (float(raw.x1), float(raw.y1), float(raw.x2), float(raw.y2))
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    x1, y1, third, fourth = [float(value) for value in raw]
    if third >= x1 and fourth >= y1:
        return (x1, y1, third, fourth)
    return (x1, y1, x1 + third, y1 + fourth)


def _offset_bbox(bbox: BBoxXYXY | None, origin: tuple[float, float]) -> BBoxXYXY | None:
    if bbox is None:
        return None
    x_offset, y_offset = origin
    x1, y1, x2, y2 = bbox
    return (x1 + x_offset, y1 + y_offset, x2 + x_offset, y2 + y_offset)


def _crop_vehicle(image: np.ndarray, bbox: BBoxXYXY) -> tuple[np.ndarray, tuple[float, float]]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    left = max(0, min(width - 1, int(round(x1))))
    top = max(0, min(height - 1, int(round(y1))))
    right = max(left + 1, min(width, int(round(x2))))
    bottom = max(top + 1, min(height, int(round(y2))))
    return image[top:bottom, left:right], (float(left), float(top))


def _crop_sharpness(image: np.ndarray, bbox: BBoxXYXY | None) -> float:
    crop = image
    if bbox is not None:
        crop, _origin = _crop_vehicle(image, bbox)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

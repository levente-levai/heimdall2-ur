"""Ultralytics-backed vehicle detector wrapper."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

from heimdall_vision.models.base import ModelLoadError, VehicleDetectionResult


DEFAULT_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}


class UltralyticsVehicleDetector:
    """Thin lazy wrapper around Ultralytics YOLO vehicle detections."""

    def __init__(
        self,
        *,
        model_path: str | Path = "yolo11n.pt",
        confidence_threshold: float = 0.25,
        device: str = "auto",
        vehicle_classes: set[str] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.vehicle_classes = vehicle_classes or DEFAULT_VEHICLE_CLASSES
        self._model: Any | None = None

    def detect(self, image: np.ndarray) -> list[VehicleDetectionResult]:
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "source": image,
            "conf": self.confidence_threshold,
            "verbose": False,
        }
        if self.device != "auto":
            kwargs["device"] = self.device
        results = model.predict(**kwargs)
        detections: list[VehicleDetectionResult] = []
        names = getattr(model, "names", {})
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            detections.extend(self._detections_from_boxes(boxes, names))
        return detections

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            ultralytics = importlib.import_module("ultralytics")
            yolo_class = getattr(ultralytics, "YOLO")
        except Exception as exc:
            raise ModelLoadError("Ultralytics is not installed or could not be imported") from exc
        self._model = yolo_class(self.model_path)
        return self._model

    def _detections_from_boxes(self, boxes: Any, names: Any) -> list[VehicleDetectionResult]:
        xyxy_values = _to_numpy(getattr(boxes, "xyxy", []))
        confidence_values = _to_numpy(getattr(boxes, "conf", []))
        class_values = _to_numpy(getattr(boxes, "cls", []))
        detections: list[VehicleDetectionResult] = []
        for index, bbox in enumerate(xyxy_values):
            class_id = int(class_values[index]) if index < len(class_values) else -1
            label = _label_for_class(names, class_id)
            if label not in self.vehicle_classes:
                continue
            confidence = float(confidence_values[index]) if index < len(confidence_values) else 0.0
            detections.append(
                VehicleDetectionResult(
                    bbox_xyxy=tuple(float(value) for value in bbox[:4]),  # type: ignore[arg-type]
                    label=label,
                    confidence=confidence,
                    attributes={"model": "ultralytics", "class_id": class_id},
                )
            )
        return detections


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _label_for_class(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, list) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)

"""Model wrapper contracts shared by Spike 2 feature code."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from heimdall_vision.pipeline.context import BBoxXYXY


@dataclass(frozen=True, slots=True)
class VehicleDetectionResult:
    """Vehicle detector output in image coordinates."""

    bbox_xyxy: BBoxXYXY
    label: str
    confidence: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PlateRead:
    """Plate reader output in image coordinates."""

    text: str
    confidence: float
    bbox_xyxy: BBoxXYXY | None = None
    vehicle_bbox_xyxy: BBoxXYXY | None = None
    sharpness: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


class VehicleDetector(Protocol):
    """Thin vehicle-detector wrapper boundary."""

    def detect(self, image: np.ndarray) -> list[VehicleDetectionResult]:
        """Detect vehicles in one image."""


class PlateReader(Protocol):
    """Thin plate-reader wrapper boundary."""

    def read(self, image: np.ndarray, vehicles: Sequence[VehicleDetectionResult] = ()) -> list[PlateRead]:
        """Read plates in one image, optionally using vehicle detections as context."""


class ModelLoadError(RuntimeError):
    """Raised when an optional model dependency cannot be loaded."""

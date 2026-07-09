"""Model wrapper package for camera-vision spikes."""

from heimdall_vision.models.base import (
    ModelLoadError,
    PlateRead,
    PlateReader,
    VehicleDetectionResult,
    VehicleDetector,
)
from heimdall_vision.models.fakes import FakePlateReader, FakeVehicleDetector

__all__ = [
    "FakePlateReader",
    "FakeVehicleDetector",
    "ModelLoadError",
    "PlateRead",
    "PlateReader",
    "VehicleDetectionResult",
    "VehicleDetector",
]

"""Model wrapper package for camera-vision spikes."""

from heimdall_vision.models.base import (
    ModelLoadError,
    PlateRead,
    PlateReader,
    VehicleDetectionResult,
    VehicleDetector,
)
from heimdall_vision.models.fakes import FakePlateReader, FakeVehicleDetector
from heimdall_vision.models.ultralytics import UltralyticsVehicleDetector

__all__ = [
    "FakePlateReader",
    "FakeVehicleDetector",
    "ModelLoadError",
    "PlateRead",
    "PlateReader",
    "UltralyticsVehicleDetector",
    "VehicleDetectionResult",
    "VehicleDetector",
]

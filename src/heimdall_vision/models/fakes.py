"""Deterministic fake models for CI and pipeline logic tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from heimdall_vision.models.base import PlateRead, VehicleDetectionResult


class FakeVehicleDetector:
    """Return one configurable vehicle-sized box per image."""

    def __init__(
        self,
        *,
        label: str = "car",
        confidence: float = 0.95,
        bbox_fraction: tuple[float, float, float, float] = (0.2, 0.25, 0.8, 0.85),
    ) -> None:
        self.label = label
        self.confidence = confidence
        self.bbox_fraction = bbox_fraction

    def detect(self, image: np.ndarray) -> list[VehicleDetectionResult]:
        height, width = image.shape[:2]
        x1f, y1f, x2f, y2f = self.bbox_fraction
        return [
            VehicleDetectionResult(
                bbox_xyxy=(x1f * width, y1f * height, x2f * width, y2f * height),
                label=self.label,
                confidence=self.confidence,
                attributes={"model": "fake"},
            )
        ]


class FakePlateReader:
    """Return a configurable plate read for each vehicle, or one whole-frame read."""

    def __init__(
        self,
        *,
        text: str = "ABC-123",
        confidence: float = 0.9,
        sharpness: float = 100.0,
    ) -> None:
        self.text = text
        self.confidence = confidence
        self.sharpness = sharpness

    def read(self, image: np.ndarray, vehicles: Sequence[VehicleDetectionResult] = ()) -> list[PlateRead]:
        if not vehicles:
            height, width = image.shape[:2]
            bbox = (0.35 * width, 0.55 * height, 0.65 * width, 0.65 * height)
            return [
                PlateRead(
                    text=self.text,
                    confidence=self.confidence,
                    bbox_xyxy=bbox,
                    sharpness=self.sharpness,
                    attributes={"model": "fake"},
                )
            ]

        reads: list[PlateRead] = []
        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle.bbox_xyxy
            width = x2 - x1
            height = y2 - y1
            reads.append(
                PlateRead(
                    text=self.text,
                    confidence=self.confidence,
                    bbox_xyxy=(x1 + 0.35 * width, y1 + 0.7 * height, x1 + 0.65 * width, y1 + 0.82 * height),
                    vehicle_bbox_xyxy=vehicle.bbox_xyxy,
                    sharpness=self.sharpness,
                    attributes={"model": "fake"},
                )
            )
        return reads

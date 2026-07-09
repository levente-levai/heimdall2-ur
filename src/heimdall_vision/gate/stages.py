"""Gate pipeline stages that adapt model wrappers to FrameContext."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from heimdall_vision.models import PlateRead, PlateReader, VehicleDetectionResult, VehicleDetector
from heimdall_vision.pipeline import Detection, FrameContext, Stage


class VehicleDetectionStage(Stage):
    """Run a vehicle detector and append vehicle detections to the frame context."""

    name = "vehicle_detector"

    def __init__(self, detector: VehicleDetector) -> None:
        self.detector = detector

    def process(self, context: FrameContext) -> FrameContext:
        for result in self.detector.detect(context.frame.image):
            context.detections.append(
                Detection(
                    bbox_xyxy=result.bbox_xyxy,
                    label=result.label,
                    confidence=result.confidence,
                    attributes=result.attributes,
                )
            )
        return context


class PlateReaderStage(Stage):
    """Run a plate reader and hand raw reads to the aggregator in memory."""

    name = "plate_reader"

    def __init__(self, reader: PlateReader) -> None:
        self.reader = reader

    def process(self, context: FrameContext) -> FrameContext:
        vehicles = [
            VehicleDetectionResult(
                bbox_xyxy=detection.bbox_xyxy,
                label=detection.label,
                confidence=detection.confidence or 0.0,
                attributes=detection.attributes,
            )
            for detection in context.detections
            if detection.label in {"car", "truck", "bus", "motorcycle"}
        ]
        reads = self.reader.read(context.frame.image, vehicles)
        context.metadata["plate_reads"] = reads
        for read in reads:
            if read.bbox_xyxy is not None:
                context.detections.append(
                    Detection(
                        bbox_xyxy=read.bbox_xyxy,
                        label="license_plate",
                        confidence=read.confidence,
                        attributes={"sharpness": read.sharpness, **read.attributes},
                    )
                )
        return context


class NoOpVehicleDetector:
    """Vehicle detector that returns no detections."""

    def detect(self, image: np.ndarray) -> list[VehicleDetectionResult]:
        return []


class NoOpPlateReader:
    """Plate reader that returns no plate reads."""

    def read(self, image: np.ndarray, vehicles: Sequence[VehicleDetectionResult] = ()) -> list[PlateRead]:
        return []

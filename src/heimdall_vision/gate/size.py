"""Gate calibration and deterministic size estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from heimdall_vision.config import GateCalibrationConfig, GateSizeBucketConfig
from heimdall_vision.pipeline import FrameContext, Stage
from heimdall_vision.pipeline.context import BBoxXYXY


@dataclass(frozen=True, slots=True)
class SizeEstimate:
    """Approximate vehicle dimensions and size bucket."""

    size_class: str
    length_m: float
    width_m: float
    method: str

    def to_record(self) -> dict[str, float | str]:
        return {
            "size_class": self.size_class,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "method": self.method,
        }


class GateSizeEstimator:
    """Estimate size class from fixed gate calibration."""

    def __init__(
        self,
        *,
        calibration: GateCalibrationConfig,
        buckets: list[GateSizeBucketConfig],
    ) -> None:
        self.calibration = calibration
        self.buckets = buckets

    def estimate(self, bbox_xyxy: BBoxXYXY) -> SizeEstimate:
        if self.calibration.mode == "homography":
            width_m, length_m = _dimensions_from_homography(bbox_xyxy, self.calibration)
            method = "homography"
        else:
            width_m, length_m = _dimensions_from_pixel_scale(bbox_xyxy, self.calibration)
            method = "pixel_scale"
        return SizeEstimate(
            size_class=_bucket_for_dimensions(width_m=width_m, length_m=length_m, buckets=self.buckets),
            length_m=length_m,
            width_m=width_m,
            method=method,
        )


class GateSizeStage(Stage):
    """Attach a size estimate for the most confident vehicle in the frame."""

    name = "gate_size"

    def __init__(self, estimator: GateSizeEstimator) -> None:
        self.estimator = estimator

    def process(self, context: FrameContext) -> FrameContext:
        vehicles = [
            detection
            for detection in context.detections
            if detection.label in {"car", "truck", "bus", "motorcycle"}
        ]
        if not vehicles:
            return context
        vehicle = max(vehicles, key=lambda detection: detection.confidence or 0.0)
        context.metadata["size_estimate"] = self.estimator.estimate(vehicle.bbox_xyxy).to_record()
        return context


def _dimensions_from_pixel_scale(
    bbox_xyxy: BBoxXYXY,
    calibration: GateCalibrationConfig,
) -> tuple[float, float]:
    if calibration.pixel_width_m is None or calibration.pixel_height_m is None:
        raise ValueError("pixel_scale calibration requires pixel_width_m and pixel_height_m")
    x1, y1, x2, y2 = bbox_xyxy
    width_m = abs(x2 - x1) * calibration.pixel_width_m
    length_m = abs(y2 - y1) * calibration.pixel_height_m
    return width_m, length_m


def _dimensions_from_homography(
    bbox_xyxy: BBoxXYXY,
    calibration: GateCalibrationConfig,
) -> tuple[float, float]:
    if calibration.image_to_ground_homography is None:
        raise ValueError("homography calibration requires image_to_ground_homography")
    x1, y1, x2, y2 = bbox_xyxy
    image_points = np.asarray(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ],
        dtype=np.float64,
    )
    world_points = _project_points(image_points, np.asarray(calibration.image_to_ground_homography, dtype=np.float64))
    min_xy = world_points.min(axis=0)
    max_xy = world_points.max(axis=0)
    width_m = float(max_xy[0] - min_xy[0])
    length_m = float(max_xy[1] - min_xy[1])
    return width_m, length_m


def _project_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    homogeneous = np.hstack([points, ones])
    projected = homogeneous @ homography.T
    projected[:, 0] /= projected[:, 2]
    projected[:, 1] /= projected[:, 2]
    return projected[:, :2]


def _bucket_for_dimensions(
    *,
    width_m: float,
    length_m: float,
    buckets: list[GateSizeBucketConfig],
) -> str:
    for bucket in buckets:
        if length_m < bucket.min_length_m or width_m < bucket.min_width_m:
            continue
        if bucket.max_length_m is not None and length_m >= bucket.max_length_m:
            continue
        if bucket.max_width_m is not None and width_m >= bucket.max_width_m:
            continue
        return bucket.name
    return buckets[-1].name if buckets else "unknown"

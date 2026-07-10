"""Calibration helpers for intrinsics, PnP extrinsics, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from heimdall_vision.world.camera import CameraModel, intrinsics_matrix
from heimdall_vision.world.site_config import (
    CameraConfig,
    ExtrinsicsConfig,
    IntrinsicsConfig,
    Point2,
    Point3,
)

ArrayF64 = NDArray[np.float64]


class CorrespondencePoint(BaseModel):
    """One image point matched to a surveyed world point."""

    model_config = ConfigDict(extra="forbid")

    id: str
    world_xyz: Point3
    image_uv: Point2
    role: Literal["solve", "validate"] = "solve"


class CorrespondenceSet(BaseModel):
    """YAML-serializable correspondence set for one camera."""

    model_config = ConfigDict(extra="forbid")

    camera_id: str
    points: list[CorrespondencePoint] = Field(min_length=4)

    def solve_points(self) -> list[CorrespondencePoint]:
        return [point for point in self.points if point.role == "solve"]

    def validation_points(self) -> list[CorrespondencePoint]:
        return [point for point in self.points if point.role == "validate"]


@dataclass(frozen=True, slots=True)
class IntrinsicsCalibrationResult:
    """Result from checkerboard intrinsics calibration."""

    intrinsics: IntrinsicsConfig
    distortion: list[float]
    rms_error_px: float


@dataclass(frozen=True, slots=True)
class ExtrinsicsSolveResult:
    """Result from a PnP camera-pose solve."""

    extrinsics: ExtrinsicsConfig
    reprojection_error_px: float
    per_point_errors_px: ArrayF64
    solve_success: bool


def load_correspondences(path: str | Path) -> CorrespondenceSet:
    """Load a correspondence YAML file."""

    with Path(path).open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return CorrespondenceSet.model_validate(raw)


def calibrate_intrinsics_from_checkerboards(
    *,
    object_points: list[ArrayF64],
    image_points: list[ArrayF64],
    image_size: tuple[int, int],
    model_type: Literal["pinhole", "rational", "fisheye"] = "pinhole",
) -> IntrinsicsCalibrationResult:
    """Calibrate intrinsics from detected checkerboard object/image points."""

    if model_type == "fisheye":
        object_points_cv: list[Any] = [
            np.asarray(points, dtype=np.float64).reshape(-1, 1, 3) for points in object_points
        ]
        image_points_cv: list[Any] = [np.asarray(points, dtype=np.float64).reshape(-1, 1, 2) for points in image_points]
        matrix = np.eye(3, dtype=np.float64)
        distortion = np.zeros((4, 1), dtype=np.float64)
        rms, matrix_raw, distortion_raw, _rvecs, _tvecs = cv2.fisheye.calibrate(
            object_points_cv,
            image_points_cv,
            image_size,
            matrix,
            distortion,
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC,
        )
        matrix = np.asarray(matrix_raw, dtype=np.float64)
        distortion = np.asarray(distortion_raw, dtype=np.float64)
    else:
        flags = cv2.CALIB_RATIONAL_MODEL if model_type == "rational" else 0
        object_points_cv = [np.asarray(points, dtype=np.float32).reshape(-1, 3) for points in object_points]
        image_points_cv = [np.asarray(points, dtype=np.float32).reshape(-1, 2) for points in image_points]
        rms, matrix_raw, distortion_raw, _rvecs, _tvecs = cv2.calibrateCamera(
            object_points_cv,
            image_points_cv,
            image_size,
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            flags=flags,
        )
        matrix = np.asarray(matrix_raw, dtype=np.float64)
        distortion = np.asarray(distortion_raw, dtype=np.float64)
    return IntrinsicsCalibrationResult(
        intrinsics=IntrinsicsConfig(
            fx=float(matrix[0, 0]),
            fy=float(matrix[1, 1]),
            cx=float(matrix[0, 2]),
            cy=float(matrix[1, 2]),
        ),
        distortion=[float(value) for value in np.asarray(distortion, dtype=np.float64).reshape(-1)],
        rms_error_px=float(rms),
    )


def solve_extrinsics_from_correspondences(
    *,
    correspondences: CorrespondenceSet,
    intrinsics: IntrinsicsConfig,
    distortion: list[float],
    model_type: Literal["pinhole", "rational", "fisheye"] = "pinhole",
) -> ExtrinsicsSolveResult:
    """Solve a camera pose from a correspondence YAML model."""

    solve_points = correspondences.solve_points()
    if len(solve_points) < 4:
        raise ValueError("at least 4 solve correspondences are required")
    world_points = np.asarray([point.world_xyz for point in solve_points], dtype=np.float64)
    image_points = np.asarray([point.image_uv for point in solve_points], dtype=np.float64)
    return solve_extrinsics_from_points(
        world_points=world_points,
        image_points=image_points,
        intrinsics=intrinsics,
        distortion=distortion,
        model_type=model_type,
    )


def solve_extrinsics_from_points(
    *,
    world_points: ArrayF64,
    image_points: ArrayF64,
    intrinsics: IntrinsicsConfig,
    distortion: list[float],
    model_type: Literal["pinhole", "rational", "fisheye"] = "pinhole",
) -> ExtrinsicsSolveResult:
    """Solve camera extrinsics from world XYZ and image UV correspondences."""

    world_points = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if world_points.shape[0] != image_points.shape[0]:
        raise ValueError("world_points and image_points must have the same length")
    if world_points.shape[0] < 4:
        raise ValueError("at least 4 correspondences are required")

    camera_matrix = intrinsics_matrix(intrinsics)
    if model_type == "fisheye":
        normalized = cv2.fisheye.undistortPoints(
            image_points.reshape(-1, 1, 2),
            camera_matrix,
            _fisheye_distortion(distortion),
        ).reshape(-1, 2)
        pnp_matrix = np.eye(3, dtype=np.float64)
        pnp_image_points = normalized
        pnp_distortion = np.zeros((0, 1), dtype=np.float64)
    else:
        pnp_matrix = camera_matrix
        pnp_image_points = image_points
        pnp_distortion = (
            np.asarray(distortion, dtype=np.float64).reshape(-1, 1)
            if distortion
            else np.zeros((0, 1), dtype=np.float64)
        )

    success, rvec, tvec = cv2.solvePnP(
        world_points,
        pnp_image_points,
        pnp_matrix,
        pnp_distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("cv2.solvePnP did not converge")

    rotation, _ = cv2.Rodrigues(rvec)
    rotation = np.asarray(rotation, dtype=np.float64)
    camera_position = -rotation.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    extrinsics = ExtrinsicsConfig(
        rotation_rodrigues=(
            float(np.asarray(rvec, dtype=np.float64).reshape(3)[0]),
            float(np.asarray(rvec, dtype=np.float64).reshape(3)[1]),
            float(np.asarray(rvec, dtype=np.float64).reshape(3)[2]),
        ),
        translation_m=(float(camera_position[0]), float(camera_position[1]), float(camera_position[2])),
    )
    camera = CameraModel.from_config(
        CameraConfig(
            id="pnp",
            role="interior",
            image_size=(int(intrinsics.cx * 2), int(intrinsics.cy * 2)),
            model_type=model_type,
            intrinsics=intrinsics,
            distortion=distortion,
            extrinsics=extrinsics,
        )
    )
    per_point_errors = reprojection_errors_px(camera, world_points, image_points)
    return ExtrinsicsSolveResult(
        extrinsics=extrinsics,
        reprojection_error_px=float(np.mean(per_point_errors)),
        per_point_errors_px=per_point_errors,
        solve_success=bool(success),
    )


def reprojection_errors_px(camera: CameraModel, world_points: ArrayF64, image_points: ArrayF64) -> ArrayF64:
    """Return per-point pixel reprojection errors."""

    projected = camera.world_to_image(np.asarray(world_points, dtype=np.float64).reshape(-1, 3))
    observed = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    return np.linalg.norm(projected - observed, axis=1).astype(np.float64)


def _fisheye_distortion(distortion: list[float]) -> ArrayF64:
    values = np.zeros(4, dtype=np.float64)
    if distortion:
        incoming = np.asarray(distortion, dtype=np.float64).reshape(-1)
        values[: min(4, incoming.size)] = incoming[:4]
    return values.reshape(4, 1)

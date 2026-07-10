"""Controlled no-hardware mock scene for Spike 3 acceptance."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from heimdall_vision.world.calibration import solve_extrinsics_from_points
from heimdall_vision.world.camera import CameraModel
from heimdall_vision.world.geometry import Surface
from heimdall_vision.world.lut import build_ground_lut
from heimdall_vision.world.model import WorldModel
from heimdall_vision.world.site_config import (
    CalibrationMetadataConfig,
    CameraConfig,
    ExtrinsicsConfig,
    GroundMapConfig,
    IntrinsicsConfig,
    LevelConfig,
    SiteConfig,
    SurfaceConfig,
    WorldFrameConfig,
)

ArrayF64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MockCameraMetrics:
    """Acceptance metrics for one synthetic camera."""

    camera_id: str
    model_type: str
    mean_reprojection_error_px: float
    max_reprojection_error_px: float
    mean_roundtrip_error_m: float
    max_roundtrip_error_m: float


@dataclass(frozen=True, slots=True)
class MockSceneAcceptance:
    """Spike 3 mock-scene acceptance result."""

    metrics: list[MockCameraMetrics]

    @property
    def max_reprojection_error_px(self) -> float:
        return max(metric.max_reprojection_error_px for metric in self.metrics)

    @property
    def max_roundtrip_error_m(self) -> float:
        return max(metric.max_roundtrip_error_m for metric in self.metrics)


def run_mock_scene_acceptance(work_dir: str | Path) -> MockSceneAcceptance:
    """Run the controlled mock scene and return reproducible acceptance metrics."""

    output_dir = Path(work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    surface = Surface.from_config("level:0", SurfaceConfig(type="plane", z=0.0))
    coverage = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)]
    solve_points = _grid_points([-2.5, -1.25, 0.0, 1.25, 2.5], [-2.0, 0.0, 2.0])
    validation_xy = [(x, y) for x in [-2.0, -1.0, 0.0, 1.0, 2.0] for y in [-2.0, -1.0, 0.0, 1.0, 2.0]]

    metrics = []
    for truth_config in _truth_cameras():
        truth = CameraModel.from_config(truth_config)
        image_points = truth.world_to_image(solve_points)
        if truth_config.intrinsics is None:
            raise ValueError("mock cameras require intrinsics")
        result = solve_extrinsics_from_points(
            world_points=solve_points,
            image_points=image_points,
            intrinsics=truth_config.intrinsics,
            distortion=truth_config.distortion,
            model_type=truth_config.model_type,  # type: ignore[arg-type]
        )
        solved_config = truth_config.model_copy(
            update={
                "extrinsics": result.extrinsics,
                "coverage_polygon_m": coverage,
                "applicable_surfaces": ["level:0"],
                "ground_map": GroundMapConfig(
                    grid_spacing_m=0.25,
                    interp="bilinear",
                    storage=Path(f"{truth_config.id}.npz"),
                ),
                "calibration": CalibrationMetadataConfig(
                    method="mock checkerboard+pnp",
                    reprojection_error_px=result.reprojection_error_px,
                ),
            }
        )
        solved_camera = CameraModel.from_config(solved_config)
        lut = build_ground_lut(
            camera=solved_camera,
            surfaces={"level:0": surface},
            coverage_polygon_m=coverage,
            grid_spacing_m=0.25,
            inverse_spacing_px=4.0,
        )
        lut.save(output_dir / f"{truth_config.id}.npz")
        site = SiteConfig(
            site="spike3-mock-scene",
            world_frame=WorldFrameConfig(origin_note="mock origin"),
            levels=[LevelConfig(id=0, surface=SurfaceConfig(type="plane", z=0.0))],
            cameras=[solved_config],
        )
        model = WorldModel.from_config(site, base_path=output_dir)
        roundtrip_errors = []
        for xy in validation_xy:
            uv = solved_camera.world_to_image(surface.world_xyz(xy))
            projection = model.image_to_ground(truth_config.id, (float(uv[0]), float(uv[1])))
            if projection is None:
                raise RuntimeError(f"mock projection failed for camera {truth_config.id} at {xy}")
            roundtrip_errors.append(float(np.linalg.norm(projection.world_xyz[:2] - np.asarray(xy))))
        metrics.append(
            MockCameraMetrics(
                camera_id=truth_config.id,
                model_type=truth_config.model_type,
                mean_reprojection_error_px=result.reprojection_error_px,
                max_reprojection_error_px=float(np.max(result.per_point_errors_px)),
                mean_roundtrip_error_m=float(np.mean(roundtrip_errors)),
                max_roundtrip_error_m=float(np.max(roundtrip_errors)),
            )
        )
    return MockSceneAcceptance(metrics=metrics)


def render_mock_scene_report(result: MockSceneAcceptance) -> str:
    """Render a Markdown acceptance report."""

    rows = "\n".join(
        "| "
        f"{metric.camera_id} | {metric.model_type} | "
        f"{metric.mean_reprojection_error_px:.8f} | {metric.max_reprojection_error_px:.8f} | "
        f"{metric.mean_roundtrip_error_m:.8f} | {metric.max_roundtrip_error_m:.8f} |"
        for metric in result.metrics
    )
    return f"""# Spike 3 World Model Mock-Scene Report

Generated by `scripts/spike3_world_model_eval.py`.

This no-hardware acceptance scene validates the Spike 3 calibration/runtime path on a controlled
flat level with one pinhole camera and one distorted fisheye camera. Each camera is solved from
synthetic surveyed floor correspondences, gets an `.npz` ground LUT, then round-trips held-out
world points through `world_to_image` and `image_to_ground`.

| Camera | Model | Mean reproj px | Max reproj px | Mean round-trip m | Max round-trip m |
|---|---:|---:|---:|---:|---:|
{rows}

Acceptance notes:

- The inverse LUT is validated as a cache of the parametric path: undistort image point, cast a
  world ray, intersect the level plane, and compare against the original world point.
- The mock scene target is intentionally tighter than the real-site design target (~0.3 m).
- BLE, routing, and dome LPR remain out of scope for this Spike 3 implementation.
"""


def _truth_cameras() -> list[CameraConfig]:
    return [
        CameraConfig(
            id="mock-pinhole",
            role="interior",
            image_size=(320, 240),
            model_type="pinhole",
            intrinsics=IntrinsicsConfig(fx=180.0, fy=176.0, cx=160.0, cy=120.0),
            distortion=[0.02, -0.004, 0.0001, 0.0002, 0.0],
            extrinsics=ExtrinsicsConfig(rotation_rodrigues=(pi, 0.02, -0.01), translation_m=(0.2, -0.1, 9.0)),
        ),
        CameraConfig(
            id="mock-fisheye",
            role="dome",
            image_size=(320, 240),
            model_type="fisheye",
            intrinsics=IntrinsicsConfig(fx=170.0, fy=168.0, cx=160.0, cy=120.0),
            distortion=[0.04, -0.012, 0.001, -0.0001],
            extrinsics=ExtrinsicsConfig(rotation_rodrigues=(pi, -0.015, 0.025), translation_m=(-0.4, 0.3, 8.5)),
        ),
    ]


def _grid_points(xs: list[float], ys: list[float]) -> ArrayF64:
    return np.asarray([[x, y, 0.0] for x in xs for y in ys], dtype=np.float64)

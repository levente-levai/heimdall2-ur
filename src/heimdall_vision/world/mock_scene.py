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
    RampConfig,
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
    pixel_noise_sigma: float
    mean_reprojection_error_px: float
    max_reprojection_error_px: float
    mean_parametric_world_error_m: float
    max_parametric_world_error_m: float
    mean_lut_interpolation_error_m: float
    max_lut_interpolation_error_m: float


@dataclass(frozen=True, slots=True)
class MockSceneAcceptance:
    """Spike 3 mock-scene acceptance result."""

    metrics: list[MockCameraMetrics]

    @property
    def max_reprojection_error_px(self) -> float:
        return max(metric.max_reprojection_error_px for metric in self.metrics)

    @property
    def max_roundtrip_error_m(self) -> float:
        return self.max_parametric_world_error_m

    @property
    def max_parametric_world_error_m(self) -> float:
        return max(metric.max_parametric_world_error_m for metric in self.metrics)

    @property
    def max_lut_interpolation_error_m(self) -> float:
        return max(metric.max_lut_interpolation_error_m for metric in self.metrics)


def run_mock_scene_acceptance(
    work_dir: str | Path,
    *,
    pixel_noise_sigma: float = 0.0,
    seed: int = 11,
) -> MockSceneAcceptance:
    """Run the controlled mock scene and return reproducible acceptance metrics."""

    output_dir = Path(work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    level_surface = Surface.from_config("level:0", _level_surface_config())
    ramp_surface = Surface.from_config("ramp:r1", _ramp_surface_config())
    surfaces = {"level:0": level_surface, "ramp:r1": ramp_surface}
    coverage = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)]
    solve_points = _calibration_points(surfaces)
    validation_points = _validation_points(surfaces)

    metrics = []
    for truth_config in _truth_cameras():
        truth = CameraModel.from_config(truth_config)
        image_points = truth.world_to_image(solve_points)
        if pixel_noise_sigma > 0.0:
            image_points = image_points + rng.normal(0.0, pixel_noise_sigma, image_points.shape)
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
                "applicable_surfaces": ["level:0", "ramp:r1"],
                "ground_map": GroundMapConfig(
                    grid_spacing_m=0.25,
                    inverse_spacing_px=4.0,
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
        site = SiteConfig(
            site="spike3-mock-scene",
            world_frame=WorldFrameConfig(origin_note="mock origin"),
            levels=[LevelConfig(id=0, surface=_level_surface_config())],
            ramps=[_ramp_config()],
            cameras=[solved_config],
        )
        resolver_model = WorldModel.from_config(site)
        lut = build_ground_lut(
            camera=solved_camera,
            surfaces=resolver_model.surfaces_for_camera(truth_config.id),
            coverage_polygon_m=coverage,
            grid_spacing_m=0.25,
            inverse_spacing_px=4.0,
            surface_resolver=resolver_model.surface_resolver,
        )
        lut.save(output_dir / f"{truth_config.id}.npz")
        model = WorldModel.from_config(site, base_path=output_dir)
        parametric_world_errors = []
        lut_interpolation_errors = []
        for world_xyz in validation_points:
            uv = truth.world_to_image(world_xyz)
            projection = model.image_to_ground(truth_config.id, (float(uv[0]), float(uv[1])))
            if projection is None:
                raise RuntimeError(f"mock projection failed for camera {truth_config.id} at {world_xyz.tolist()}")
            parametric_world_errors.append(float(np.linalg.norm(projection.world_xyz - world_xyz)))
            lut_sample = model.luts[truth_config.id].image_to_ground((float(uv[0]), float(uv[1])))
            if lut_sample is not None:
                lut_interpolation_errors.append(float(np.linalg.norm(lut_sample - projection.world_xyz)))
        metrics.append(
            MockCameraMetrics(
                camera_id=truth_config.id,
                model_type=truth_config.model_type,
                pixel_noise_sigma=pixel_noise_sigma,
                mean_reprojection_error_px=result.reprojection_error_px,
                max_reprojection_error_px=float(np.max(result.per_point_errors_px)),
                mean_parametric_world_error_m=float(np.mean(parametric_world_errors)),
                max_parametric_world_error_m=float(np.max(parametric_world_errors)),
                mean_lut_interpolation_error_m=float(np.mean(lut_interpolation_errors)),
                max_lut_interpolation_error_m=float(np.max(lut_interpolation_errors)),
            )
        )
    return MockSceneAcceptance(metrics=metrics)


def render_mock_scene_report(result: MockSceneAcceptance) -> str:
    """Render a Markdown acceptance report."""

    header = (
        "| Camera | Model | Noise sigma px | Mean reproj px | Max reproj px | "
        "Mean parametric world m | Max parametric world m | Mean LUT interp m | Max LUT interp m |"
    )
    rows = "\n".join(
        "| "
        f"{metric.camera_id} | {metric.model_type} | {metric.pixel_noise_sigma:.2f} | "
        f"{metric.mean_reprojection_error_px:.8f} | {metric.max_reprojection_error_px:.8f} | "
        f"{metric.mean_parametric_world_error_m:.8f} | {metric.max_parametric_world_error_m:.8f} | "
        f"{metric.mean_lut_interpolation_error_m:.8f} | {metric.max_lut_interpolation_error_m:.8f} |"
        for metric in result.metrics
    )
    return f"""# Spike 3 World Model Mock-Scene Report

Generated by `scripts/spike3_world_model_eval.py`.

This no-hardware acceptance scene validates the Spike 3 calibration/runtime path on a controlled
level plus tilted ramp with one pinhole camera and one distorted fisheye camera. Each camera is
solved from synthetic surveyed floor correspondences, gets an `.npz` ground LUT, then maps
held-out truth image points through `image_to_ground`.

{header}
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

Acceptance notes:

- Rows with `Noise sigma px = 0.00` are noiseless self-consistency checks, not calibration accuracy
  claims. Noisy rows exercise graceful degradation when detected correspondences are perturbed.
- Point queries use the exact parametric path: undistort image point, cast a world ray, intersect
  the applicable level/ramp surface, and compare against the original world point.
- LUT interpolation error is reported separately because the inverse LUT is an interpolated dense
  cache for bulk operations, not the point-query source of truth.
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


def _level_surface_config() -> SurfaceConfig:
    return SurfaceConfig(type="plane", z=0.0)


def _ramp_surface_config() -> SurfaceConfig:
    return SurfaceConfig(type="tilted_plane", normal=(0.0, -0.5, 1.0), point=(0.0, 0.0, 0.0))


def _ramp_config() -> RampConfig:
    return RampConfig(
        id="r1",
        connects=(0, -1),
        surface=_ramp_surface_config(),
        centerline_polyline=[(0.0, 0.0, 0.0), (0.0, 2.0, 1.0)],
        footprint_polygon=[(-1.0, 0.0), (1.0, 0.0), (1.0, 2.0), (-1.0, 2.0)],
    )


def _calibration_points(surfaces: dict[str, Surface]) -> ArrayF64:
    level_points = [surfaces["level:0"].world_xyz((x, y)) for x in [-2.5, -1.25, 0.0, 1.25, 2.5] for y in [-2.0, -1.0]]
    ramp_points = [surfaces["ramp:r1"].world_xyz((x, y)) for x in [-0.75, 0.0, 0.75] for y in [0.5, 1.25, 1.75]]
    return np.asarray([*level_points, *ramp_points], dtype=np.float64)


def _validation_points(surfaces: dict[str, Surface]) -> list[ArrayF64]:
    level_points = [surfaces["level:0"].world_xyz((x, y)) for x in [-2.0, -1.0, 1.0, 2.0] for y in [-2.0, -1.0]]
    ramp_points = [surfaces["ramp:r1"].world_xyz((x, y)) for x in [-0.5, 0.0, 0.5] for y in [0.75, 1.5]]
    return [*level_points, *ramp_points]

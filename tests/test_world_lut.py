from math import pi
from pathlib import Path

import numpy as np
import pytest

from heimdall_vision.world import (
    CameraConfig,
    CameraModel,
    ExtrinsicsConfig,
    GroundLUT,
    IntrinsicsConfig,
    Surface,
    SurfaceConfig,
    SurfaceResolver,
    build_ground_lut,
    intersect_image_ray_with_surfaces,
)


def _downward_camera() -> CameraModel:
    return CameraModel.from_config(
        CameraConfig(
            id="down",
            role="interior",
            image_size=(100, 100),
            model_type="pinhole",
            intrinsics=IntrinsicsConfig(fx=100.0, fy=100.0, cx=50.0, cy=50.0),
            extrinsics=ExtrinsicsConfig(rotation_rodrigues=(pi, 0.0, 0.0), translation_m=(0.0, 0.0, 10.0)),
        )
    )


def test_parametric_inverse_intersects_surface() -> None:
    camera = _downward_camera()
    surface = Surface.from_config("level:0", SurfaceConfig(type="plane", z=0.0))

    hit = intersect_image_ray_with_surfaces(
        camera=camera,
        uv=(60.0, 40.0),
        surfaces={"level:0": surface},
        coverage_polygon_m=[(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)],
    )

    assert hit is not None
    assert hit.surface_id == "level:0"
    assert hit.world_xyz.tolist() == pytest.approx([1.0, 1.0, 0.0])


def test_ground_lut_samples_forward_and_parametric_inverse(tmp_path: Path) -> None:
    camera = _downward_camera()
    surface = Surface.from_config("level:0", SurfaceConfig(type="plane", z=0.0))
    coverage = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]

    lut = build_ground_lut(
        camera=camera,
        surfaces={"level:0": surface},
        coverage_polygon_m=coverage,
        grid_spacing_m=1.0,
        inverse_spacing_px=10.0,
    )

    assert lut.world_to_image((0.0, 0.0)) is not None
    assert lut.world_to_image((0.0, 0.0)).tolist() == pytest.approx([50.0, 50.0])
    assert lut.image_to_ground((60.0, 40.0)) is not None
    assert lut.image_to_ground((60.0, 40.0)).tolist() == pytest.approx([1.0, 1.0, 0.0])

    path = tmp_path / "lut.npz"
    lut.save(path)
    loaded = GroundLUT.load(path)

    assert loaded.camera_id == "down"
    assert np.array_equal(loaded.forward_valid, lut.forward_valid)
    assert loaded.image_to_ground((60.0, 40.0)).tolist() == pytest.approx([1.0, 1.0, 0.0])


def test_lut_interpolation_stays_bounded_against_parametric_projection() -> None:
    camera = _downward_camera()
    surface = Surface.from_config("level:0", SurfaceConfig(type="plane", z=0.0))
    surfaces = {"level:0": surface}
    coverage = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    lut = build_ground_lut(
        camera=camera,
        surfaces=surfaces,
        coverage_polygon_m=coverage,
        grid_spacing_m=1.0,
        inverse_spacing_px=10.0,
    )

    inverse_errors_m = []
    for u in np.linspace(35.0, 65.0, 7):
        for v in np.linspace(35.0, 65.0, 7):
            cached = lut.image_to_ground((float(u), float(v)))
            hit = intersect_image_ray_with_surfaces(
                camera=camera,
                uv=(float(u), float(v)),
                surfaces=surfaces,
                coverage_polygon_m=coverage,
            )
            if cached is not None and hit is not None:
                inverse_errors_m.append(float(np.linalg.norm(cached - hit.world_xyz)))

    forward_errors_px = []
    for x in np.linspace(-1.5, 1.5, 7):
        for y in np.linspace(-1.5, 1.5, 7):
            cached = lut.world_to_image((float(x), float(y)))
            exact = camera.world_to_image(surface.world_xyz((float(x), float(y))))
            if cached is not None:
                forward_errors_px.append(float(np.linalg.norm(cached - exact)))

    assert max(inverse_errors_m) < 1e-9
    assert max(forward_errors_px) < 1e-9


def test_ground_lut_resolves_forward_surface_per_grid_cell() -> None:
    camera = _downward_camera()
    level = Surface.from_config("level:0", SurfaceConfig(type="plane", z=0.0))
    ramp = Surface.from_config(
        "ramp:r1",
        SurfaceConfig(type="tilted_plane", normal=(0.0, -0.5, 1.0), point=(0.0, 0.0, 0.0)),
    )
    surfaces = {"level:0": level, "ramp:r1": ramp}
    resolver = SurfaceResolver(
        surfaces=surfaces,
        surface_kinds={"level:0": "level", "ramp:r1": "ramp"},
        ramp_footprints={"ramp:r1": [(-1.0, 0.0), (1.0, 0.0), (1.0, 2.0), (-1.0, 2.0)]},
    )
    lut = build_ground_lut(
        camera=camera,
        surfaces=surfaces,
        coverage_polygon_m=[(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)],
        grid_spacing_m=0.5,
        inverse_spacing_px=10.0,
        surface_resolver=resolver,
    )

    ramp_uv = lut.world_to_image((0.0, 1.0))
    level_uv = lut.world_to_image((0.0, -1.0))

    assert ramp_uv is not None
    assert ramp_uv.tolist() == pytest.approx(camera.world_to_image(ramp.world_xyz((0.0, 1.0))).tolist())
    assert level_uv is not None
    assert level_uv.tolist() == pytest.approx(camera.world_to_image(level.world_xyz((0.0, -1.0))).tolist())

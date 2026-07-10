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

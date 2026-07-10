from math import pi
from pathlib import Path

import pytest

from heimdall_vision.world import (
    CameraConfig,
    CameraModel,
    ExtrinsicsConfig,
    GroundMapConfig,
    IntrinsicsConfig,
    LevelConfig,
    SiteConfig,
    Surface,
    SurfaceConfig,
    WorldFrameConfig,
    WorldModel,
    build_ground_lut,
)


def _site(lut_path: str | None = None) -> SiteConfig:
    return SiteConfig(
        site="runtime-test",
        world_frame=WorldFrameConfig(origin_note="origin"),
        levels=[LevelConfig(id=0, surface=SurfaceConfig(type="plane", z=0.0))],
        cameras=[
            CameraConfig(
                id="down",
                role="interior",
                image_size=(100, 100),
                model_type="pinhole",
                intrinsics=IntrinsicsConfig(fx=100.0, fy=100.0, cx=50.0, cy=50.0),
                extrinsics=ExtrinsicsConfig(rotation_rodrigues=(pi, 0.0, 0.0), translation_m=(0.0, 0.0, 10.0)),
                applicable_surfaces=["level:0"],
                coverage_polygon_m=[(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)],
                ground_map=GroundMapConfig(storage=lut_path) if lut_path is not None else None,
            )
        ],
    )


def test_world_model_projects_with_parametric_fallback() -> None:
    model = WorldModel.from_config(_site())

    projection = model.image_to_ground("down", (60.0, 40.0))
    assert projection is not None
    assert projection.method == "parametric"
    assert projection.surface_id == "level:0"
    assert projection.world_xyz.tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert model.world_to_image("down", (1.0, 1.0)).tolist() == pytest.approx([60.0, 40.0])


def test_world_model_loads_lut_relative_to_site_config(tmp_path: Path) -> None:
    site = _site()
    camera = CameraModel.from_config(site.cameras[0])
    surface = Surface.from_config("level:0", site.levels[0].surface)
    lut = build_ground_lut(
        camera=camera,
        surfaces={"level:0": surface},
        coverage_polygon_m=site.cameras[0].coverage_polygon_m,
        grid_spacing_m=1.0,
        inverse_spacing_px=10.0,
    )
    (tmp_path / "lut").mkdir()
    lut.save(tmp_path / "lut" / "down.npz")
    site_with_lut = _site("lut/down.npz")
    site_path = tmp_path / "site.yaml"
    site_path.write_text(site_with_lut.model_dump_json(), encoding="utf-8")

    model = WorldModel.load(site_path)

    projection = model.image_to_ground("down", (60.0, 40.0))
    assert projection is not None
    assert projection.method == "parametric"
    assert projection.world_xyz.tolist() == pytest.approx([1.0, 1.0, 0.0])
    direct_lut_sample = model.luts["down"].image_to_ground((60.0, 40.0))
    assert direct_lut_sample is not None
    assert direct_lut_sample.tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert model.project_detection_ground_point("down", (50.0, 20.0, 70.0, 40.0)).world_xy == pytest.approx(
        (1.0, 1.0)
    )

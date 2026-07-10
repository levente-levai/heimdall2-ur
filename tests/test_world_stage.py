from math import pi

import numpy as np
import pytest

from heimdall_vision.pipeline import Detection, Frame, FrameContext, Track
from heimdall_vision.world import (
    CameraConfig,
    ExtrinsicsConfig,
    IntrinsicsConfig,
    LevelConfig,
    SiteConfig,
    SurfaceConfig,
    WorldFrameConfig,
    WorldModel,
    WorldProjectionStage,
)


def _model() -> WorldModel:
    site = SiteConfig(
        site="stage-test",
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
            )
        ],
    )
    return WorldModel.from_config(site)


def test_world_projection_stage_enriches_detections_and_tracks() -> None:
    context = FrameContext(
        frame=Frame(0, 0.0, np.zeros((100, 100, 3), dtype=np.uint8), "stream-1"),
        detections=[Detection(bbox_xyxy=(50.0, 20.0, 70.0, 40.0), label="car", confidence=0.9)],
        tracks=[Track(track_id="t1", bbox_xyxy=(50.0, 20.0, 70.0, 40.0), label="car")],
    )

    WorldProjectionStage(_model(), source_to_camera={"stream-1": "down"}).process(context)

    assert context.world["camera_id"] == "down"
    assert context.world["detections"][0]["world_xy"] == pytest.approx([1.0, 1.0])
    assert context.world["tracks"][0]["world_xy"] == pytest.approx([1.0, 1.0])
    assert context.detections[0].attributes["world"]["surface_id"] == "level:0"


def test_world_projection_stage_records_mapping_errors() -> None:
    context = FrameContext(
        frame=Frame(0, 0.0, np.zeros((100, 100, 3), dtype=np.uint8), "missing"),
        detections=[Detection(bbox_xyxy=(50.0, 20.0, 70.0, 40.0), label="car", confidence=0.9)],
    )

    WorldProjectionStage(_model()).process(context)

    assert "projection_error" in context.world

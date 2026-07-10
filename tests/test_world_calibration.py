from pathlib import Path

import numpy as np
import pytest

from heimdall_vision.world import (
    CameraConfig,
    CameraModel,
    CorrespondenceSet,
    ExtrinsicsConfig,
    IntrinsicsConfig,
    load_correspondences,
    solve_extrinsics_from_correspondences,
    solve_extrinsics_from_points,
)


def _intrinsics() -> IntrinsicsConfig:
    return IntrinsicsConfig(fx=420.0, fy=410.0, cx=320.0, cy=240.0)


def _truth_camera(*, model_type: str = "pinhole", distortion: list[float] | None = None) -> CameraModel:
    return CameraModel.from_config(
        CameraConfig(
            id="truth",
            role="interior",
            image_size=(640, 480),
            model_type=model_type,  # type: ignore[arg-type]
            intrinsics=_intrinsics(),
            distortion=distortion or [],
            extrinsics=ExtrinsicsConfig(rotation_rodrigues=(0.03, -0.04, 0.02), translation_m=(1.0, -2.0, 8.0)),
        )
    )


def _world_points() -> np.ndarray:
    return np.array(
        [
            [-1.0, -1.0, 18.0],
            [1.0, -1.0, 19.0],
            [2.0, 0.5, 21.0],
            [-2.0, 1.0, 20.0],
            [0.5, 1.5, 22.0],
            [1.5, -2.0, 23.0],
        ],
        dtype=np.float64,
    )


def test_solve_pnp_recovers_pinhole_camera_pose() -> None:
    truth = _truth_camera()
    world_points = _world_points()
    image_points = truth.world_to_image(world_points)

    result = solve_extrinsics_from_points(
        world_points=world_points,
        image_points=image_points,
        intrinsics=_intrinsics(),
        distortion=[],
        model_type="pinhole",
    )

    assert result.solve_success
    assert result.reprojection_error_px < 1e-6
    assert result.extrinsics.translation_m == pytest.approx((1.0, -2.0, 8.0), abs=1e-6)


def test_solve_pnp_recovers_fisheye_camera_pose() -> None:
    distortion = [0.01, -0.002, 0.0001, 0.0]
    truth = _truth_camera(model_type="fisheye", distortion=distortion)
    world_points = _world_points()
    image_points = truth.world_to_image(world_points)

    result = solve_extrinsics_from_points(
        world_points=world_points,
        image_points=image_points,
        intrinsics=_intrinsics(),
        distortion=distortion,
        model_type="fisheye",
    )

    assert result.reprojection_error_px < 1e-6
    assert result.extrinsics.translation_m == pytest.approx((1.0, -2.0, 8.0), abs=1e-6)


def test_correspondence_yaml_loads_and_solves(tmp_path: Path) -> None:
    truth = _truth_camera()
    world_points = _world_points()
    image_points = truth.world_to_image(world_points)
    point_lines = "\n".join(
        (
            f"  - id: p{index}\n"
            f"    world_xyz: [{world[0]}, {world[1]}, {world[2]}]\n"
            f"    image_uv: [{image[0]}, {image[1]}]"
        )
        for index, (world, image) in enumerate(zip(world_points, image_points, strict=True))
    )
    path = tmp_path / "correspondences.yaml"
    path.write_text(f"camera_id: cam-1\npoints:\n{point_lines}\n", encoding="utf-8")

    correspondences = load_correspondences(path)
    result = solve_extrinsics_from_correspondences(
        correspondences=correspondences,
        intrinsics=_intrinsics(),
        distortion=[],
        model_type="pinhole",
    )

    assert isinstance(correspondences, CorrespondenceSet)
    assert correspondences.camera_id == "cam-1"
    assert result.reprojection_error_px < 1e-6

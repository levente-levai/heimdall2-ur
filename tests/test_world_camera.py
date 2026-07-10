import numpy as np
import pytest

from heimdall_vision.world import CameraConfig, CameraModel, ExtrinsicsConfig, IntrinsicsConfig


def _camera_config(*, model_type: str = "pinhole", distortion: list[float] | None = None) -> CameraConfig:
    return CameraConfig(
        id="cam-1",
        role="interior",
        image_size=(640, 480),
        model_type=model_type,  # type: ignore[arg-type]
        intrinsics=IntrinsicsConfig(fx=200.0, fy=200.0, cx=320.0, cy=240.0),
        distortion=distortion or [],
        extrinsics=ExtrinsicsConfig(rotation_rodrigues=(0.0, 0.0, 0.0), translation_m=(0.0, 0.0, 10.0)),
    )


def test_pinhole_projection_uses_world_camera_position() -> None:
    camera = CameraModel.from_config(_camera_config())

    assert camera.pose.camera_position_world.tolist() == pytest.approx([0.0, 0.0, 10.0])
    assert camera.world_to_image(np.array([0.0, 0.0, 20.0])).tolist() == pytest.approx([320.0, 240.0])
    assert camera.world_to_image(np.array([1.0, 0.5, 20.0])).tolist() == pytest.approx([340.0, 250.0])


def test_pinhole_image_ray_back_projects_normalized_direction() -> None:
    camera = CameraModel.from_config(_camera_config())

    center_ray = camera.image_ray((320.0, 240.0))
    assert center_ray.origin.tolist() == pytest.approx([0.0, 0.0, 10.0])
    assert center_ray.direction.tolist() == pytest.approx([0.0, 0.0, 1.0])

    side_ray = camera.image_ray((340.0, 240.0))
    expected = np.array([0.1, 0.0, 1.0], dtype=np.float64)
    expected /= np.linalg.norm(expected)
    assert side_ray.direction.tolist() == pytest.approx(expected.tolist())


def test_quaternion_rotation_form_is_supported() -> None:
    config = CameraConfig(
        id="cam-quat",
        role="gate",
        image_size=(640, 480),
        model_type="pinhole",
        intrinsics=IntrinsicsConfig(fx=200.0, fy=200.0, cx=320.0, cy=240.0),
        extrinsics=ExtrinsicsConfig(rotation_quat=(1.0, 0.0, 0.0, 0.0), translation_m=(0.0, 0.0, 10.0)),
    )

    camera = CameraModel.from_config(config)

    assert camera.pose.view_direction_world.tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_fisheye_projection_round_trips_through_image_ray() -> None:
    camera = CameraModel.from_config(_camera_config(model_type="fisheye", distortion=[0.01, -0.001, 0.0, 0.0]))
    world_point = np.array([0.5, -0.25, 20.0], dtype=np.float64)

    uv = camera.world_to_image(world_point)
    ray = camera.image_ray(uv)

    expected = world_point - camera.pose.camera_position_world
    expected /= np.linalg.norm(expected)
    assert ray.direction.tolist() == pytest.approx(expected.tolist(), abs=1e-8)


def test_omnidir_is_explicitly_deferred() -> None:
    with pytest.raises(NotImplementedError):
        CameraModel.from_config(_camera_config(model_type="omnidir"))

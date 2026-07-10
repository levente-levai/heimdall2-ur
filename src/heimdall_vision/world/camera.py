"""Camera projection models for world/image conversion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from heimdall_vision.world.geometry import Ray, normalize, point3
from heimdall_vision.world.site_config import CameraConfig, IntrinsicsConfig

ArrayF64 = NDArray[np.float64]


def intrinsics_matrix(intrinsics: IntrinsicsConfig) -> ArrayF64:
    """Build a 3x3 OpenCV camera matrix."""

    return np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def quaternion_to_matrix(quat_wxyz: tuple[float, float, float, float]) -> ArrayF64:
    """Convert a unit or non-unit wxyz quaternion to a rotation matrix."""

    quat = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm == 0.0:
        raise ValueError("rotation quaternion cannot be zero")
    w, x, y, z = quat / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class CameraPose:
    """Camera pose: world-to-camera rotation plus world-frame camera centre."""

    rotation_world_to_camera: ArrayF64
    camera_position_world: ArrayF64

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation_world_to_camera, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError("rotation_world_to_camera must be a 3x3 matrix")
        object.__setattr__(self, "rotation_world_to_camera", rotation)
        object.__setattr__(self, "camera_position_world", point3(self.camera_position_world))

    @classmethod
    def from_config(cls, camera: CameraConfig) -> CameraPose:
        if camera.extrinsics is None:
            raise ValueError(f"camera {camera.id!r} has no extrinsics")
        if camera.extrinsics.rotation_rodrigues is not None:
            rotation_raw, _ = cv2.Rodrigues(np.asarray(camera.extrinsics.rotation_rodrigues, dtype=np.float64))
            rotation = np.asarray(rotation_raw, dtype=np.float64)
        elif camera.extrinsics.rotation_quat is not None:
            rotation = quaternion_to_matrix(camera.extrinsics.rotation_quat)
        else:
            raise ValueError(f"camera {camera.id!r} has no rotation")
        return cls(rotation_world_to_camera=rotation, camera_position_world=np.asarray(camera.extrinsics.translation_m))

    @property
    def rodrigues(self) -> ArrayF64:
        rvec, _ = cv2.Rodrigues(self.rotation_world_to_camera)
        return rvec.reshape(3).astype(np.float64)

    @property
    def opencv_tvec(self) -> ArrayF64:
        return (-self.rotation_world_to_camera @ self.camera_position_world).reshape(3).astype(np.float64)

    @property
    def view_direction_world(self) -> ArrayF64:
        return normalize(self.rotation_world_to_camera.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64))

    def camera_to_world_direction(self, direction_camera: ArrayF64) -> ArrayF64:
        return normalize(self.rotation_world_to_camera.T @ normalize(direction_camera))


@dataclass(frozen=True, slots=True)
class CameraModel:
    """Projection and ray-casting adapter for one calibrated camera."""

    id: str
    model_type: str
    image_size: tuple[int, int]
    matrix: ArrayF64
    distortion: ArrayF64
    pose: CameraPose

    @classmethod
    def from_config(cls, camera: CameraConfig) -> CameraModel:
        if camera.model_type == "omnidir":
            raise NotImplementedError("OpenCV omnidir requires contrib; this path is deferred")
        if camera.intrinsics is None:
            raise ValueError(f"camera {camera.id!r} has no intrinsics")
        return cls(
            id=camera.id,
            model_type=camera.model_type,
            image_size=camera.image_size,
            matrix=intrinsics_matrix(camera.intrinsics),
            distortion=np.asarray(camera.distortion, dtype=np.float64),
            pose=CameraPose.from_config(camera),
        )

    def world_to_image(self, world_xyz: ArrayF64) -> ArrayF64:
        """Project one or more world XYZ points to image UV pixels."""

        points = np.asarray(world_xyz, dtype=np.float64)
        single = points.ndim == 1
        points = points.reshape(-1, 3)
        rvec = self.pose.rodrigues.reshape(3, 1)
        tvec = self.pose.opencv_tvec.reshape(3, 1)
        if self.model_type == "fisheye":
            image_points, _ = cv2.fisheye.projectPoints(
                points.reshape(-1, 1, 3),
                rvec,
                tvec,
                self.matrix,
                self._fisheye_distortion(),
            )
        else:
            image_points, _ = cv2.projectPoints(points, rvec, tvec, self.matrix, self._pinhole_distortion())
        uv = image_points.reshape(-1, 2).astype(np.float64)
        return uv[0] if single else uv

    def image_ray(self, uv: tuple[float, float] | ArrayF64) -> Ray:
        """Back-project an image pixel to a normalized world-space ray."""

        image_point = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        if self.model_type == "fisheye":
            normalized = cv2.fisheye.undistortPoints(image_point, self.matrix, self._fisheye_distortion())
        else:
            normalized = cv2.undistortPoints(image_point, self.matrix, self._pinhole_distortion())
        x, y = normalized.reshape(2)
        direction_camera = normalize(np.array([x, y, 1.0], dtype=np.float64))
        direction_world = self.pose.camera_to_world_direction(direction_camera)
        return Ray(origin=self.pose.camera_position_world, direction=direction_world)

    def _pinhole_distortion(self) -> ArrayF64:
        return self.distortion.reshape(-1, 1) if self.distortion.size else np.zeros((0, 1), dtype=np.float64)

    def _fisheye_distortion(self) -> ArrayF64:
        distortion = np.zeros(4, dtype=np.float64)
        if self.distortion.size:
            distortion[: min(4, self.distortion.size)] = self.distortion[:4]
        return distortion.reshape(4, 1)

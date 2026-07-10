"""Metric geometry primitives for the site world model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import cos, radians, sin, sqrt

import numpy as np
from numpy.typing import NDArray

from heimdall_vision.world.site_config import OBBConfig, Point2, Point3, SurfaceConfig

ArrayF64 = NDArray[np.float64]


def point2(value: Point2 | Iterable[float]) -> ArrayF64:
    """Return a 2D float vector."""

    array = np.asarray(tuple(value), dtype=np.float64)
    if array.shape != (2,):
        raise ValueError("expected a 2D point")
    return array


def point3(value: Point3 | Iterable[float]) -> ArrayF64:
    """Return a 3D float vector."""

    array = np.asarray(tuple(value), dtype=np.float64)
    if array.shape != (3,):
        raise ValueError("expected a 3D point")
    return array


def normalize(vector: ArrayF64) -> ArrayF64:
    """Return a unit-length copy of a vector."""

    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("cannot normalize zero vector")
    return vector / norm


@dataclass(frozen=True, slots=True)
class Ray:
    """3D ray in world coordinates."""

    origin: ArrayF64
    direction: ArrayF64

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", point3(self.origin))
        object.__setattr__(self, "direction", normalize(point3(self.direction)))


@dataclass(frozen=True, slots=True)
class Surface:
    """Plane-like ground surface in world coordinates."""

    id: str
    normal: ArrayF64
    point: ArrayF64

    def __post_init__(self) -> None:
        object.__setattr__(self, "normal", normalize(point3(self.normal)))
        object.__setattr__(self, "point", point3(self.point))

    @classmethod
    def from_config(cls, surface_id: str, config: SurfaceConfig) -> Surface:
        if config.type == "plane":
            if config.z is None:
                raise ValueError("plane surface requires z")
            return cls(id=surface_id, normal=np.array([0.0, 0.0, 1.0]), point=np.array([0.0, 0.0, config.z]))
        if config.normal is None or config.point is None:
            raise ValueError("tilted_plane surface requires normal and point")
        return cls(id=surface_id, normal=point3(config.normal), point=point3(config.point))

    def intersect_ray(self, ray: Ray, *, min_t: float = 0.0) -> ArrayF64 | None:
        """Intersect a ray with the surface, returning None for parallel/behind hits."""

        denom = float(np.dot(self.normal, ray.direction))
        if abs(denom) < 1e-9:
            return None
        distance = float(np.dot(self.normal, self.point - ray.origin) / denom)
        if distance < min_t:
            return None
        return ray.origin + distance * ray.direction

    def z_at_xy(self, xy: Point2 | Iterable[float]) -> float:
        """Compute the surface Z at a world XY coordinate."""

        x, y = point2(xy)
        if abs(float(self.normal[2])) < 1e-9:
            raise ValueError("surface is vertical; z is not defined by xy")
        xy_offset = self.normal[0] * (x - self.point[0]) + self.normal[1] * (y - self.point[1])
        z = self.point[2] - xy_offset / self.normal[2]
        return float(z)

    def world_xyz(self, xy: Point2 | Iterable[float]) -> ArrayF64:
        """Lift a world XY point onto this surface."""

        x, y = point2(xy)
        return np.array([x, y, self.z_at_xy((float(x), float(y)))], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class OrientedBox:
    """Oriented box in world XY coordinates."""

    center: ArrayF64
    size: ArrayF64
    yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        center = point2(self.center)
        size = point2(self.size)
        if np.any(size <= 0.0):
            raise ValueError("oriented box size values must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "size", size)

    @classmethod
    def from_config(cls, config: OBBConfig) -> OrientedBox:
        return cls(center=point2(config.center), size=point2(config.size), yaw_deg=config.yaw_deg)

    @property
    def rotation(self) -> ArrayF64:
        yaw = radians(self.yaw_deg)
        return np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]], dtype=np.float64)

    def corners(self) -> ArrayF64:
        """Return the four corners in clockwise order."""

        half_w, half_l = self.size / 2.0
        local = np.array(
            [
                [-half_w, -half_l],
                [half_w, -half_l],
                [half_w, half_l],
                [-half_w, half_l],
            ],
            dtype=np.float64,
        )
        return local @ self.rotation.T + self.center

    def contains(self, xy: Point2 | Iterable[float], *, tolerance_m: float = 1e-9) -> bool:
        """Return true when a point is inside or on the OBB."""

        local = (point2(xy) - self.center) @ self.rotation
        half = self.size / 2.0 + tolerance_m
        return bool(abs(float(local[0])) <= half[0] and abs(float(local[1])) <= half[1])


def polyline_length(points: list[Point2] | list[Point3]) -> float:
    """Compute total Euclidean length of a 2D or 3D sampled polyline."""

    if len(points) < 2:
        return 0.0
    array = np.asarray(points, dtype=np.float64)
    diffs = np.diff(array, axis=0)
    return float(np.linalg.norm(diffs, axis=1).sum())


def polygon_contains_point(polygon: list[Point2], xy: Point2 | Iterable[float]) -> bool:
    """Ray-casting point-in-polygon test for world XY polygons."""

    if len(polygon) < 3:
        return False
    x, y = point2(xy)
    inside = False
    previous = polygon[-1]
    for current in polygon:
        xi, yi = current
        xj, yj = previous
        crosses_y = (yi > y) != (yj > y)
        if crosses_y:
            x_intersection = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x <= x_intersection:
                inside = not inside
        previous = current
    return inside


def nearest_point_distance(points: list[Point2] | list[Point3], target: Point2 | Point3) -> float:
    """Return the distance from a target to the nearest sampled point."""

    if not points:
        return float("inf")
    array = np.asarray(points, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if array.shape[1] != target_array.shape[0]:
        raise ValueError("polyline and target dimensions differ")
    return float(np.linalg.norm(array - target_array, axis=1).min())


def polygon_area(polygon: list[Point2]) -> float:
    """Signed area magnitude of a world XY polygon."""

    if len(polygon) < 3:
        return 0.0
    array = np.asarray(polygon, dtype=np.float64)
    x = array[:, 0]
    y = array[:, 1]
    return abs(float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))


def distance_2d(a: Point2 | Iterable[float], b: Point2 | Iterable[float]) -> float:
    """Euclidean distance in world XY metres."""

    dx, dy = point2(a) - point2(b)
    return sqrt(float(dx * dx + dy * dy))

"""Dense ground lookup-table generation and bilinear sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from heimdall_vision.world.camera import CameraModel
from heimdall_vision.world.geometry import Ray, Surface, polygon_contains_point
from heimdall_vision.world.site_config import Point2
from heimdall_vision.world.surface_resolution import SurfaceResolver

ArrayF64 = NDArray[np.float64]
ArrayBool = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class SurfaceHit:
    """A ray/surface intersection selected for image-to-ground mapping."""

    surface_id: str
    world_xyz: ArrayF64
    distance_m: float


@dataclass(frozen=True, slots=True)
class GroundLUT:
    """Forward and inverse dense lookup cache for one camera."""

    camera_id: str
    grid_spacing_m: float
    inverse_spacing_px: float
    forward_origin_xy: ArrayF64
    forward_uv: ArrayF64
    forward_valid: ArrayBool
    inverse_origin_uv: ArrayF64
    inverse_world_xyz: ArrayF64
    inverse_valid: ArrayBool

    def world_to_image(self, xy: Point2) -> ArrayF64 | None:
        """Bilinearly sample the forward world-XY to image-UV grid."""

        col, row = (np.asarray(xy, dtype=np.float64) - self.forward_origin_xy) / self.grid_spacing_m
        return _bilinear_sample(self.forward_uv, self.forward_valid, float(col), float(row))

    def image_to_ground(self, uv: Point2) -> ArrayF64 | None:
        """Bilinearly sample the inverse image-UV to world-XYZ grid."""

        col, row = (np.asarray(uv, dtype=np.float64) - self.inverse_origin_uv) / self.inverse_spacing_px
        return _bilinear_sample(self.inverse_world_xyz, self.inverse_valid, float(col), float(row))

    def save(self, path: str | Path) -> None:
        """Persist the LUT as a compressed npz sidecar."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            camera_id=np.array(self.camera_id),
            grid_spacing_m=np.array(self.grid_spacing_m, dtype=np.float64),
            inverse_spacing_px=np.array(self.inverse_spacing_px, dtype=np.float64),
            forward_origin_xy=self.forward_origin_xy,
            forward_uv=self.forward_uv,
            forward_valid=self.forward_valid,
            inverse_origin_uv=self.inverse_origin_uv,
            inverse_world_xyz=self.inverse_world_xyz,
            inverse_valid=self.inverse_valid,
        )

    @classmethod
    def load(cls, path: str | Path) -> GroundLUT:
        """Load a compressed npz LUT sidecar."""

        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                camera_id=str(data["camera_id"].item()),
                grid_spacing_m=float(data["grid_spacing_m"].item()),
                inverse_spacing_px=float(data["inverse_spacing_px"].item()),
                forward_origin_xy=np.asarray(data["forward_origin_xy"], dtype=np.float64),
                forward_uv=np.asarray(data["forward_uv"], dtype=np.float64),
                forward_valid=np.asarray(data["forward_valid"], dtype=np.bool_),
                inverse_origin_uv=np.asarray(data["inverse_origin_uv"], dtype=np.float64),
                inverse_world_xyz=np.asarray(data["inverse_world_xyz"], dtype=np.float64),
                inverse_valid=np.asarray(data["inverse_valid"], dtype=np.bool_),
            )


def build_ground_lut(
    *,
    camera: CameraModel,
    surfaces: Mapping[str, Surface],
    coverage_polygon_m: Sequence[Point2],
    grid_spacing_m: float = 0.5,
    inverse_spacing_px: float = 8.0,
    surface_resolver: SurfaceResolver | None = None,
) -> GroundLUT:
    """Build forward and parametric inverse ground lookup caches."""

    if not surfaces:
        raise ValueError("at least one surface is required")
    if grid_spacing_m <= 0.0:
        raise ValueError("grid_spacing_m must be positive")
    if inverse_spacing_px <= 0.0:
        raise ValueError("inverse_spacing_px must be positive")
    if len(coverage_polygon_m) < 3:
        raise ValueError("coverage_polygon_m must contain at least 3 points")

    coverage = list(coverage_polygon_m)
    forward_origin, xs, ys = _world_grid(coverage, grid_spacing_m)
    forward_uv = np.zeros((len(ys), len(xs), 2), dtype=np.float64)
    forward_valid = np.zeros((len(ys), len(xs)), dtype=np.bool_)
    surface_map = dict(surfaces)
    resolver = surface_resolver or SurfaceResolver.from_surfaces(surface_map)
    surface_ids = list(surface_map)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            xy = (float(x), float(y))
            if not polygon_contains_point(coverage, xy):
                continue
            resolved = resolver.resolve_xy(xy, surface_ids=surface_ids)
            if resolved is None:
                continue
            world_xyz = resolved.surface.world_xyz(xy)
            forward_uv[row, col] = camera.world_to_image(world_xyz)
            forward_valid[row, col] = True

    width, height = camera.image_size
    image_xs = np.arange(0.0, float(width) + inverse_spacing_px * 0.5, inverse_spacing_px, dtype=np.float64)
    image_ys = np.arange(0.0, float(height) + inverse_spacing_px * 0.5, inverse_spacing_px, dtype=np.float64)
    inverse_world_xyz = np.zeros((len(image_ys), len(image_xs), 3), dtype=np.float64)
    inverse_valid = np.zeros((len(image_ys), len(image_xs)), dtype=np.bool_)
    for row, v in enumerate(image_ys):
        for col, u in enumerate(image_xs):
            hit = intersect_image_ray_with_surfaces(
                camera=camera,
                uv=(float(u), float(v)),
                surfaces=surfaces,
                coverage_polygon_m=coverage,
            )
            if hit is None:
                continue
            inverse_world_xyz[row, col] = hit.world_xyz
            inverse_valid[row, col] = True

    return GroundLUT(
        camera_id=camera.id,
        grid_spacing_m=grid_spacing_m,
        inverse_spacing_px=inverse_spacing_px,
        forward_origin_xy=forward_origin,
        forward_uv=forward_uv,
        forward_valid=forward_valid,
        inverse_origin_uv=np.array([0.0, 0.0], dtype=np.float64),
        inverse_world_xyz=inverse_world_xyz,
        inverse_valid=inverse_valid,
    )


def intersect_image_ray_with_surfaces(
    *,
    camera: CameraModel,
    uv: Point2,
    surfaces: Mapping[str, Surface],
    coverage_polygon_m: Sequence[Point2] = (),
    surface_hint: str | None = None,
) -> SurfaceHit | None:
    """Map an image point to ground parametrically via ray/surface intersection."""

    ray = camera.image_ray(uv)
    candidate_items: Sequence[tuple[str, Surface]] = list(surfaces.items())
    if surface_hint is not None:
        if surface_hint not in surfaces:
            raise KeyError(f"Unknown surface hint: {surface_hint}")
        candidate_items = [(surface_hint, surfaces[surface_hint])]

    hits: list[SurfaceHit] = []
    for surface_id, surface in candidate_items:
        hit = _surface_hit(surface_id, surface, ray)
        if hit is None:
            continue
        if coverage_polygon_m and not polygon_contains_point(
            list(coverage_polygon_m),
            (float(hit.world_xyz[0]), float(hit.world_xyz[1])),
        ):
            continue
        hits.append(hit)
    if not hits:
        return None
    return min(hits, key=lambda hit: hit.distance_m)


def _surface_hit(surface_id: str, surface: Surface, ray: Ray) -> SurfaceHit | None:
    world_xyz = surface.intersect_ray(ray)
    if world_xyz is None:
        return None
    distance = float(np.linalg.norm(world_xyz - ray.origin))
    return SurfaceHit(surface_id=surface_id, world_xyz=world_xyz, distance_m=distance)


def _world_grid(coverage_polygon_m: Sequence[Point2], spacing_m: float) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    polygon = np.asarray(coverage_polygon_m, dtype=np.float64)
    min_xy = polygon.min(axis=0)
    max_xy = polygon.max(axis=0)
    xs = np.arange(min_xy[0], max_xy[0] + spacing_m * 0.5, spacing_m, dtype=np.float64)
    ys = np.arange(min_xy[1], max_xy[1] + spacing_m * 0.5, spacing_m, dtype=np.float64)
    return min_xy.astype(np.float64), xs, ys


def _bilinear_sample(values: ArrayF64, valid: ArrayBool, col: float, row: float) -> ArrayF64 | None:
    if col < 0.0 or row < 0.0:
        return None
    col0 = int(np.floor(col))
    row0 = int(np.floor(row))
    col1 = col0 + 1
    row1 = row0 + 1
    if row1 >= values.shape[0] or col1 >= values.shape[1]:
        return None
    if not bool(valid[row0, col0] and valid[row0, col1] and valid[row1, col0] and valid[row1, col1]):
        return None
    tx = col - col0
    ty = row - row0
    top = values[row0, col0] * (1.0 - tx) + values[row0, col1] * tx
    bottom = values[row1, col0] * (1.0 - tx) + values[row1, col1] * tx
    return (top * (1.0 - ty) + bottom * ty).astype(np.float64)

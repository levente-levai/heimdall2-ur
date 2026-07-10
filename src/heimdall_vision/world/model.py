"""Runtime world-model API consumed by later camera-vision spikes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from heimdall_vision.pipeline.context import BBoxXYXY
from heimdall_vision.world.camera import CameraModel
from heimdall_vision.world.geometry import Surface
from heimdall_vision.world.lut import GroundLUT, intersect_image_ray_with_surfaces
from heimdall_vision.world.site_config import CameraConfig, Point2, Point3, SiteConfig, load_site_config
from heimdall_vision.world.surface_resolution import SurfaceResolver

ArrayF64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GroundProjection:
    """Image detection projected into the shared world frame."""

    camera_id: str
    world_xyz: ArrayF64
    surface_id: str | None
    method: str

    @property
    def world_xy(self) -> tuple[float, float]:
        return (float(self.world_xyz[0]), float(self.world_xyz[1]))

    def to_record(self) -> dict[str, object]:
        return {
            "camera_id": self.camera_id,
            "world_xyz": [float(value) for value in self.world_xyz],
            "world_xy": [float(self.world_xyz[0]), float(self.world_xyz[1])],
            "surface_id": self.surface_id,
            "method": self.method,
        }


class WorldModel:
    """Runtime loader and query API for calibrated site-configs."""

    def __init__(self, site: SiteConfig, *, base_path: Path | None = None) -> None:
        self.site = site
        self.base_path = base_path
        self.surfaces = _build_surfaces(site)
        self.surface_resolver = SurfaceResolver.from_site(site, self.surfaces)
        self.cameras = {camera.id: CameraModel.from_config(camera) for camera in site.cameras if camera.extrinsics}
        self.camera_configs = {camera.id: camera for camera in site.cameras}
        self.luts = _load_luts(site, base_path=base_path)

    @classmethod
    def load(cls, path: str | Path) -> WorldModel:
        config_path = Path(path)
        return cls(load_site_config(config_path), base_path=config_path.parent)

    @classmethod
    def from_config(cls, site: SiteConfig, *, base_path: str | Path | None = None) -> WorldModel:
        return cls(site, base_path=Path(base_path) if base_path is not None else None)

    def image_to_ground(
        self,
        camera_id: str,
        uv: Point2,
        *,
        surface_hint: str | None = None,
    ) -> GroundProjection | None:
        """Map image UV pixels to a ground point in the shared world frame."""

        camera = self._camera(camera_id)
        surfaces = self._camera_surfaces(camera_id)
        coverage = self.camera_coverage(camera_id)
        surface_hit = intersect_image_ray_with_surfaces(
            camera=camera,
            uv=uv,
            surfaces=surfaces,
            coverage_polygon_m=coverage,
            surface_hint=surface_hint,
        )

        if surface_hit is None:
            return None
        return GroundProjection(
            camera_id=camera_id,
            world_xyz=surface_hit.world_xyz,
            surface_id=surface_hit.surface_id,
            method="parametric",
        )

    def world_to_image(
        self,
        camera_id: str,
        xy: Point2,
        *,
        surface_hint: str | None = None,
    ) -> ArrayF64 | None:
        """Map a world XY ground point to image UV pixels."""

        if surface_hint is None:
            lut = self.luts.get(camera_id)
            if lut is not None:
                cached = lut.world_to_image(xy)
                if cached is not None:
                    return cached

        camera = self._camera(camera_id)
        surface = self._surface_for_world_point(camera_id, xy, surface_hint=surface_hint)
        if surface is None:
            return None
        return camera.world_to_image(surface.surface.world_xyz(xy))

    def world_point_to_image(self, camera_id: str, world_xyz: Point3 | ArrayF64) -> ArrayF64:
        """Project an unambiguous 3D world point directly, bypassing LUTs and surface selection."""

        return self._camera(camera_id).world_to_image(np.asarray(world_xyz, dtype=np.float64))

    def project_detection_ground_point(
        self,
        camera_id: str,
        bbox_xyxy: BBoxXYXY,
        *,
        surface_hint: str | None = None,
    ) -> GroundProjection | None:
        """Project a detection bbox bottom-centre point to the ground."""

        x1, _y1, x2, y2 = bbox_xyxy
        uv = ((x1 + x2) / 2.0, y2)
        return self.image_to_ground(camera_id, uv, surface_hint=surface_hint)

    def camera_coverage(self, camera_id: str) -> list[Point2]:
        return list(self.camera_configs[camera_id].coverage_polygon_m)

    def surfaces_for_camera(self, camera_id: str) -> dict[str, Surface]:
        return self._camera_surfaces(camera_id)

    def _camera(self, camera_id: str) -> CameraModel:
        if camera_id not in self.cameras:
            raise KeyError(f"Unknown calibrated camera id: {camera_id}")
        return self.cameras[camera_id]

    def _camera_surfaces(self, camera_id: str) -> dict[str, Surface]:
        config = self.camera_configs[camera_id]
        surface_ids = config.applicable_surfaces or list(self.surfaces)
        return {surface_id: self.surfaces[surface_id] for surface_id in surface_ids if surface_id in self.surfaces}

    def _surface_for_world_point(
        self,
        camera_id: str,
        xy: Point2,
        *,
        surface_hint: str | None = None,
    ):
        surface_ids = self._camera_surface_ids(camera_id)
        if surface_hint is not None:
            return self.surface_resolver.resolve_xy(xy, surface_ids=surface_ids, surface_hint=surface_hint)
        coverage = self.camera_coverage(camera_id)
        if coverage and not _point_in_camera_coverage(xy, coverage):
            return None
        return self.surface_resolver.resolve_xy(xy, surface_ids=surface_ids)

    def _camera_surface_ids(self, camera_id: str) -> list[str]:
        config = self.camera_configs[camera_id]
        return list(config.applicable_surfaces or self.surfaces)


def _build_surfaces(site: SiteConfig) -> dict[str, Surface]:
    surfaces: dict[str, Surface] = {}
    for level in site.levels:
        surface_id = f"level:{level.id}"
        surfaces[surface_id] = Surface.from_config(surface_id, level.surface)
    for ramp in site.ramps:
        surface_id = f"ramp:{ramp.id}"
        surfaces[surface_id] = Surface.from_config(surface_id, ramp.surface)
    return surfaces


def _load_luts(site: SiteConfig, *, base_path: Path | None) -> dict[str, GroundLUT]:
    luts: dict[str, GroundLUT] = {}
    for camera in site.cameras:
        path = _lut_path(camera, base_path=base_path)
        if path is None or not path.exists():
            continue
        luts[camera.id] = GroundLUT.load(path)
    return luts


def _lut_path(camera: CameraConfig, *, base_path: Path | None) -> Path | None:
    if camera.ground_map is None or camera.ground_map.storage is None:
        return None
    storage = Path(camera.ground_map.storage)
    if storage.is_absolute() or base_path is None:
        return storage
    return base_path / storage


def _point_in_camera_coverage(xy: Point2, coverage: list[Point2]) -> bool:
    from heimdall_vision.world.geometry import polygon_contains_point

    return polygon_contains_point(coverage, xy)

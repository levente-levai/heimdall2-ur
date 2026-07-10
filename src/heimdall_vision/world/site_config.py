"""Typed shared site configuration for world-model consumers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypeAlias

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LevelId: TypeAlias = int | str
Point2: TypeAlias = tuple[float, float]
Point3: TypeAlias = tuple[float, float, float]


class WorldFrameConfig(BaseModel):
    """One metric world frame shared by cameras, bays, ramps, and later sensors."""

    model_config = ConfigDict(extra="forbid")

    units: Literal["m"] = "m"
    origin_note: str
    z_up: bool = True


class ControlPointConfig(BaseModel):
    """Surveyed point used for floor-plan georeferencing and calibration validation."""

    model_config = ConfigDict(extra="forbid")

    id: str
    world_xyz: Point3
    floorplan_px: Point2 | None = None
    level: LevelId | None = None


class SurfaceConfig(BaseModel):
    """Ground surface model for a level or ramp."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["plane", "tilted_plane"]
    z: float | None = None
    normal: Point3 | None = None
    point: Point3 | None = None

    @model_validator(mode="after")
    def required_surface_fields(self) -> SurfaceConfig:
        if self.type == "plane" and self.z is None:
            raise ValueError("plane surfaces require z")
        if self.type == "tilted_plane" and (self.normal is None or self.point is None):
            raise ValueError("tilted_plane surfaces require normal and point")
        return self


class FloorPlanConfig(BaseModel):
    """Tracked floor-plan raster metadata, without requiring the image to exist locally."""

    model_config = ConfigDict(extra="forbid")

    image: Path
    scale_m_per_px: float = Field(gt=0.0)


class LevelConfig(BaseModel):
    """A level's horizontal ground surface and optional floor-plan raster."""

    model_config = ConfigDict(extra="forbid")

    id: LevelId
    surface: SurfaceConfig
    floor_plan: FloorPlanConfig | None = None


class RampConfig(BaseModel):
    """A tilted-plane ramp bridging two levels."""

    model_config = ConfigDict(extra="forbid")

    id: str
    connects: tuple[LevelId, LevelId]
    surface: SurfaceConfig
    centerline_polyline: list[Point3] = Field(min_length=2)
    footprint_polygon: list[Point2] = Field(min_length=3)

    @field_validator("surface")
    @classmethod
    def ramp_surface_is_tilted(cls, value: SurfaceConfig) -> SurfaceConfig:
        if value.type != "tilted_plane":
            raise ValueError("ramps require a tilted_plane surface")
        return value


class OBBConfig(BaseModel):
    """Parking bay oriented bounding box in world XY metres."""

    model_config = ConfigDict(extra="forbid")

    center: Point2
    size: Point2
    yaw_deg: float = 0.0

    @field_validator("size")
    @classmethod
    def size_is_positive(cls, value: Point2) -> Point2:
        if value[0] <= 0.0 or value[1] <= 0.0:
            raise ValueError("obb size values must be positive")
        return value


class ParkingBayConfig(BaseModel):
    """Semantic parking bay geometry reserved for camera and later beacon occupancy."""

    model_config = ConfigDict(extra="forbid")

    id: str
    level: LevelId
    obb: OBBConfig
    attrs: dict[str, Any] = Field(default_factory=dict)
    occupancy_sources: list[str] = Field(default_factory=lambda: ["camera"])


class LaneConfig(BaseModel):
    """Traffic-lane geometry stored as sampled polylines."""

    model_config = ConfigDict(extra="forbid")

    id: str
    level: LevelId
    polyline: list[Point2] = Field(min_length=2)
    direction: Literal["one_way", "two_way"] = "two_way"
    width_m: float = Field(gt=0.0)


class IntrinsicsConfig(BaseModel):
    """Camera matrix parameters in pixels."""

    model_config = ConfigDict(extra="forbid")

    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float
    cy: float


class ExtrinsicsConfig(BaseModel):
    """Camera pose as world-to-camera rotation plus world-frame camera centre."""

    model_config = ConfigDict(extra="forbid")

    rotation_quat: tuple[float, float, float, float] | None = None
    rotation_rodrigues: Point3 | None = None
    translation_m: Point3

    @model_validator(mode="after")
    def one_rotation_form(self) -> ExtrinsicsConfig:
        if (self.rotation_quat is None) == (self.rotation_rodrigues is None):
            raise ValueError("extrinsics require exactly one of rotation_quat or rotation_rodrigues")
        return self


class GroundMapConfig(BaseModel):
    """Dense ground lookup sidecar metadata."""

    model_config = ConfigDict(extra="forbid")

    grid_spacing_m: float = Field(default=0.5, gt=0.0)
    inverse_spacing_px: float = Field(default=8.0, gt=0.0)
    interp: Literal["bilinear"] = "bilinear"
    storage: Path | None = None
    forward: str | None = None
    inverse: str | None = None


class CalibrationMetadataConfig(BaseModel):
    """Calibration provenance and quality metadata."""

    model_config = ConfigDict(extra="allow")

    date: str | None = None
    method: str | None = None
    reprojection_error_m: float | None = Field(default=None, ge=0.0)
    reprojection_error_px: float | None = Field(default=None, ge=0.0)
    board: dict[str, Any] = Field(default_factory=dict)


class CameraConfig(BaseModel):
    """Camera model, pose, coverage, and optional runtime ground map."""

    model_config = ConfigDict(extra="forbid")

    id: str
    role: Literal["gate", "interior", "dome"]
    image_size: tuple[int, int]
    model_type: Literal["pinhole", "rational", "fisheye", "omnidir"]
    intrinsics: IntrinsicsConfig | None = None
    distortion: list[float] = Field(default_factory=list)
    extrinsics: ExtrinsicsConfig | None = None
    view_direction_world: Point3 | None = None
    applicable_surfaces: list[str] = Field(default_factory=list)
    ground_map: GroundMapConfig | None = None
    coverage_polygon_m: list[Point2] = Field(default_factory=list)
    calibration: CalibrationMetadataConfig | None = None

    @field_validator("image_size")
    @classmethod
    def image_size_is_positive(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("image_size values must be positive")
        return value


class BeaconConfig(BaseModel):
    """Reserved BLE/geomag anchor slot; not used by Spike 3 runtime logic."""

    model_config = ConfigDict(extra="forbid")

    id: str
    world_xyz: Point3
    type: str = "geomag"
    beacon_calibration: dict[str, Any] = Field(default_factory=dict)
    attrs: dict[str, Any] = Field(default_factory=dict)


class CaptureConfig(BaseModel):
    """Issue #5 capture index entry layered onto the same site config."""

    model_config = ConfigDict(extra="forbid")

    camera_id: str
    media: Path
    started_at: str
    calibration_ref: str | None = None


class SiteConfig(BaseModel):
    """Top-level shared site configuration."""

    model_config = ConfigDict(extra="forbid")

    site: str
    world_frame: WorldFrameConfig
    control_points: list[ControlPointConfig] = Field(default_factory=list)
    levels: list[LevelConfig] = Field(default_factory=list)
    ramps: list[RampConfig] = Field(default_factory=list)
    parking_bays: list[ParkingBayConfig] = Field(default_factory=list)
    lanes: list[LaneConfig] = Field(default_factory=list)
    cameras: list[CameraConfig] = Field(default_factory=list)
    beacons: list[BeaconConfig] = Field(default_factory=list)
    captures: list[CaptureConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def ramp_footprints_do_not_overlap(self) -> SiteConfig:
        for index, ramp in enumerate(self.ramps):
            for other in self.ramps[index + 1 :]:
                if _polygons_overlap(ramp.footprint_polygon, other.footprint_polygon):
                    raise ValueError(f"ramp footprints overlap: {ramp.id} and {other.id}")
        return self

    def camera_by_id(self, camera_id: str) -> CameraConfig:
        for camera in self.cameras:
            if camera.id == camera_id:
                return camera
        raise KeyError(f"Unknown camera id: {camera_id}")


def load_site_config(path: str | Path) -> SiteConfig:
    """Load and validate a site-config YAML file."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return SiteConfig.model_validate(raw)


def _polygons_overlap(first: list[Point2], second: list[Point2]) -> bool:
    return (
        any(_point_in_polygon(point, second) for point in first)
        or any(_point_in_polygon(point, first) for point in second)
        or any(
            _segments_intersect(a1, a2, b1, b2)
            for a1, a2 in _polygon_edges(first)
            for b1, b2 in _polygon_edges(second)
        )
    )


def _polygon_edges(polygon: list[Point2]) -> list[tuple[Point2, Point2]]:
    return list(zip(polygon, [*polygon[1:], polygon[0]], strict=True))


def _point_in_polygon(point: Point2, polygon: list[Point2]) -> bool:
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        xi, yi = current
        xj, yj = previous
        if _point_on_segment(point, current, previous):
            return True
        crosses_y = (yi > y) != (yj > y)
        if crosses_y:
            x_intersection = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x <= x_intersection:
                inside = not inside
        previous = current
    return inside


def _segments_intersect(a1: Point2, a2: Point2, b1: Point2, b2: Point2) -> bool:
    d1 = _orientation(a1, a2, b1)
    d2 = _orientation(a1, a2, b2)
    d3 = _orientation(b1, b2, a1)
    d4 = _orientation(b1, b2, a2)
    if d1 == 0.0 and _point_on_segment(b1, a1, a2):
        return True
    if d2 == 0.0 and _point_on_segment(b2, a1, a2):
        return True
    if d3 == 0.0 and _point_on_segment(a1, b1, b2):
        return True
    if d4 == 0.0 and _point_on_segment(a2, b1, b2):
        return True
    return (d1 > 0.0) != (d2 > 0.0) and (d3 > 0.0) != (d4 > 0.0)


def _orientation(a: Point2, b: Point2, c: Point2) -> float:
    value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 0.0 if abs(value) < 1e-12 else value


def _point_on_segment(point: Point2, start: Point2, end: Point2) -> bool:
    cross = (point[1] - start[1]) * (end[0] - start[0]) - (point[0] - start[0]) * (end[1] - start[1])
    if abs(cross) > 1e-12:
        return False
    return (
        min(start[0], end[0]) - 1e-12 <= point[0] <= max(start[0], end[0]) + 1e-12
        and min(start[1], end[1]) - 1e-12 <= point[1] <= max(start[1], end[1]) + 1e-12
    )

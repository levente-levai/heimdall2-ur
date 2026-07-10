"""Shared surface resolution for world XY queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from heimdall_vision.world.geometry import Surface, polygon_contains_point
from heimdall_vision.world.site_config import Point2, SiteConfig

SurfaceKind = Literal["level", "ramp"]


@dataclass(frozen=True, slots=True)
class ResolvedSurface:
    """A selected surface and its configured id."""

    surface_id: str
    surface: Surface


@dataclass(frozen=True, slots=True)
class SurfaceResolver:
    """Resolve ambiguous world XY queries against level and ramp surfaces."""

    surfaces: dict[str, Surface]
    surface_kinds: dict[str, SurfaceKind]
    ramp_footprints: dict[str, list[Point2]]

    @classmethod
    def from_site(cls, site: SiteConfig, surfaces: dict[str, Surface]) -> SurfaceResolver:
        kinds: dict[str, SurfaceKind] = {}
        footprints: dict[str, list[Point2]] = {}
        for level in site.levels:
            kinds[f"level:{level.id}"] = "level"
        for ramp in site.ramps:
            surface_id = f"ramp:{ramp.id}"
            kinds[surface_id] = "ramp"
            footprints[surface_id] = list(ramp.footprint_polygon)
        return cls(surfaces=dict(surfaces), surface_kinds=kinds, ramp_footprints=footprints)

    @classmethod
    def from_surfaces(cls, surfaces: dict[str, Surface]) -> SurfaceResolver:
        return cls(
            surfaces=dict(surfaces),
            surface_kinds={surface_id: "level" for surface_id in surfaces},
            ramp_footprints={},
        )

    def resolve_xy(
        self,
        xy: Point2,
        *,
        surface_ids: list[str],
        surface_hint: str | None = None,
    ) -> ResolvedSurface | None:
        """Resolve XY to a ramp footprint first, otherwise to the level catch-all."""

        candidate_ids = [surface_id for surface_id in surface_ids if surface_id in self.surfaces]
        if surface_hint is not None:
            if surface_hint not in candidate_ids:
                raise KeyError(f"Surface hint {surface_hint!r} is not applicable")
            return ResolvedSurface(surface_id=surface_hint, surface=self.surfaces[surface_hint])

        ramp_ids = [
            surface_id
            for surface_id in candidate_ids
            if self.surface_kinds.get(surface_id) == "ramp"
            and polygon_contains_point(self.ramp_footprints.get(surface_id, []), xy)
        ]
        if ramp_ids:
            surface_id = ramp_ids[0]
            return ResolvedSurface(surface_id=surface_id, surface=self.surfaces[surface_id])

        level_ids = [surface_id for surface_id in candidate_ids if self.surface_kinds.get(surface_id) == "level"]
        if len(level_ids) == 1:
            surface_id = level_ids[0]
            return ResolvedSurface(surface_id=surface_id, surface=self.surfaces[surface_id])
        if len(level_ids) > 1:
            raise ValueError("world XY is ambiguous across multiple level surfaces; use world_point_to_image")
        return None

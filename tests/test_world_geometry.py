import numpy as np
import pytest

from heimdall_vision.world import (
    OBBConfig,
    OrientedBox,
    Ray,
    Surface,
    SurfaceConfig,
    nearest_point_distance,
    polygon_area,
    polygon_contains_point,
    polyline_length,
)


def test_plane_surface_intersects_downward_ray() -> None:
    surface = Surface.from_config("level:0", SurfaceConfig(type="plane", z=0.0))
    ray = Ray(origin=np.array([1.0, 2.0, 3.0]), direction=np.array([0.0, 0.0, -1.0]))

    hit = surface.intersect_ray(ray)

    assert hit is not None
    assert hit.tolist() == pytest.approx([1.0, 2.0, 0.0])
    assert surface.z_at_xy((5.0, 6.0)) == pytest.approx(0.0)


def test_tilted_surface_lifts_xy_and_intersects_ray() -> None:
    surface = Surface.from_config(
        "ramp:ramp-1",
        SurfaceConfig(type="tilted_plane", normal=(0.0, -0.3, 1.0), point=(0.0, 0.0, 0.0)),
    )

    assert surface.z_at_xy((2.0, 10.0)) == pytest.approx(3.0)
    assert surface.world_xyz((2.0, 10.0)).tolist() == pytest.approx([2.0, 10.0, 3.0])

    hit = surface.intersect_ray(Ray(origin=np.array([2.0, 10.0, 10.0]), direction=np.array([0.0, 0.0, -1.0])))
    assert hit is not None
    assert hit.tolist() == pytest.approx([2.0, 10.0, 3.0])


def test_obb_corners_and_contains_point() -> None:
    box = OrientedBox.from_config(OBBConfig(center=(0.0, 0.0), size=(2.0, 4.0), yaw_deg=90.0))

    assert box.contains((0.0, 0.0))
    assert box.contains((1.9, 0.9))
    assert not box.contains((2.2, 0.0))
    assert polygon_area([(float(x), float(y)) for x, y in box.corners()]) == pytest.approx(8.0)


def test_polygon_and_polyline_helpers() -> None:
    polygon = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    assert polygon_contains_point(polygon, (2.0, 2.0))
    assert not polygon_contains_point(polygon, (5.0, 2.0))
    assert polygon_area(polygon) == pytest.approx(16.0)
    assert polyline_length([(0.0, 0.0), (3.0, 4.0), (6.0, 4.0)]) == pytest.approx(8.0)
    assert nearest_point_distance([(0.0, 0.0), (3.0, 4.0)], (3.0, 5.0)) == pytest.approx(1.0)

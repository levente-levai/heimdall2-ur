import pytest
from pydantic import ValidationError

from heimdall_vision.world import OBBConfig, SiteConfig, SurfaceConfig, load_site_config


def test_site_config_fixture_loads() -> None:
    site = load_site_config("tests/fixtures/world/site-config.yaml")

    assert site.site == "mock-garage"
    assert site.world_frame.units == "m"
    assert site.levels[0].surface.z == 0.0
    assert site.ramps[0].surface.type == "tilted_plane"
    assert site.parking_bays[0].obb.size == (2.5, 5.0)
    assert site.cameras[0].ground_map is not None
    assert site.beacons[0].type == "geomag"
    assert site.captures[0].camera_id == "gate-1"


def test_site_config_camera_lookup() -> None:
    site = load_site_config("tests/fixtures/world/site-config.yaml")

    assert site.camera_by_id("gate-1").role == "gate"
    with pytest.raises(KeyError):
        site.camera_by_id("missing")


def test_surface_requires_expected_fields() -> None:
    with pytest.raises(ValidationError):
        SurfaceConfig.model_validate({"type": "plane"})

    with pytest.raises(ValidationError):
        SurfaceConfig.model_validate({"type": "tilted_plane", "normal": [0.0, 0.0, 1.0]})


def test_obb_size_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        OBBConfig.model_validate({"center": [0.0, 0.0], "size": [0.0, 1.0]})


def test_site_config_forbids_unknown_top_level_keys() -> None:
    with pytest.raises(ValidationError):
        SiteConfig.model_validate(
            {
                "site": "bad",
                "world_frame": {"origin_note": "origin"},
                "unexpected": True,
            }
        )

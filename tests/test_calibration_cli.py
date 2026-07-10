from pathlib import Path

import numpy as np
import pytest
import yaml

from heimdall_vision.calibration_cli import build_parser, main
from heimdall_vision.world import CameraConfig, CameraModel, ExtrinsicsConfig, IntrinsicsConfig


def _intrinsics_yaml(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "model_type": "pinhole",
                "intrinsics": {"fx": 420.0, "fy": 410.0, "cx": 320.0, "cy": 240.0},
                "distortion": [],
            }
        ),
        encoding="utf-8",
    )


def _correspondences_yaml(path: Path) -> None:
    camera = CameraModel.from_config(
        CameraConfig(
            id="truth",
            role="interior",
            image_size=(640, 480),
            model_type="pinhole",
            intrinsics=IntrinsicsConfig(fx=420.0, fy=410.0, cx=320.0, cy=240.0),
            extrinsics=ExtrinsicsConfig(rotation_rodrigues=(0.03, -0.04, 0.02), translation_m=(1.0, -2.0, 8.0)),
        )
    )
    world_points = np.array(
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
    image_points = camera.world_to_image(world_points)
    path.write_text(
        yaml.safe_dump(
            {
                "camera_id": "down",
                "points": [
                    {
                        "id": f"p{index}",
                        "world_xyz": [float(value) for value in world],
                        "image_uv": [float(value) for value in image],
                    }
                    for index, (world, image) in enumerate(zip(world_points, image_points, strict=True))
                ],
            }
        ),
        encoding="utf-8",
    )


def _site_yaml(path: Path) -> None:
    path.write_text(
        """
site: cli-calibration-test
world_frame:
  origin_note: origin
levels:
  - id: 0
    surface: {type: plane, z: 0.0}
cameras:
  - id: down
    role: interior
    image_size: [100, 100]
    model_type: pinhole
    intrinsics: {fx: 100.0, fy: 100.0, cx: 50.0, cy: 50.0}
    extrinsics:
      rotation_rodrigues: [3.141592653589793, 0.0, 0.0]
      translation_m: [0.0, 0.0, 10.0]
    applicable_surfaces: ["level:0"]
    coverage_polygon_m:
      - [-2.0, -2.0]
      - [2.0, -2.0]
      - [2.0, 2.0]
      - [-2.0, 2.0]
""",
        encoding="utf-8",
    )


def test_calibration_cli_help_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0


def test_solve_extrinsics_cli_writes_result(tmp_path: Path) -> None:
    intrinsics = tmp_path / "intrinsics.yaml"
    correspondences = tmp_path / "correspondences.yaml"
    output = tmp_path / "extrinsics.yaml"
    _intrinsics_yaml(intrinsics)
    _correspondences_yaml(correspondences)

    assert (
        main(
            [
                "solve-extrinsics",
                "--correspondences",
                str(correspondences),
                "--intrinsics-yaml",
                str(intrinsics),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    solved = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert solved["reprojection_error_px"] < 1e-6


def test_build_lut_cli_writes_npz(tmp_path: Path) -> None:
    site = tmp_path / "site.yaml"
    output = tmp_path / "lut" / "down.npz"
    _site_yaml(site)

    assert (
        main(
            [
                "build-lut",
                "--site-config",
                str(site),
                "--camera-id",
                "down",
                "--grid-spacing-m",
                "1.0",
                "--inverse-spacing-px",
                "10.0",
                "--output",
                str(output),
            ]
        )
        == 0
    )

    assert output.exists()

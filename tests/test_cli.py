from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.cli import _decode_target_from_config, build_pipeline, main
from heimdall_vision.config import RunConfig


def test_cli_runs_image_pass_through(tmp_path: Path) -> None:
    image_path = tmp_path / "image.jpg"
    cv2.imwrite(str(image_path), np.zeros((16, 20, 3), dtype=np.uint8))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
name: cli-test
input:
  kind: image
  location: {image_path}
output:
  jsonl_path: {tmp_path / "results.jsonl"}
  annotated_dir: {tmp_path / "annotated"}
eval:
  enabled: true
  report_path: {tmp_path / "report.md"}
device:
  type: cpu
""",
        encoding="utf-8",
    )

    assert main(["--config", str(config_path)]) == 0
    assert (tmp_path / "results.jsonl").exists()
    assert (tmp_path / "annotated" / "000000.jpg").exists()
    assert (tmp_path / "report.md").exists()


def test_cli_decode_target_selection_for_live_sources() -> None:
    usb_config = RunConfig.model_validate({"input": {"kind": "usb", "location": 0}})
    rtsp_config = RunConfig.model_validate({"input": {"kind": "rtsp", "location": "rtsp://example/stream"}})
    video_config = RunConfig.model_validate({"input": {"kind": "video", "location": "clip.mp4"}})
    image_config = RunConfig.model_validate({"input": {"kind": "image", "location": "image.jpg"}})

    assert _decode_target_from_config(usb_config) == 0
    assert _decode_target_from_config(rtsp_config) == "rtsp://example/stream"
    assert _decode_target_from_config(video_config) == "clip.mp4"
    assert _decode_target_from_config(image_config) is None


def test_build_pipeline_uses_gate_stages() -> None:
    config = RunConfig.model_validate(
        {
            "pipeline": "gate",
            "input": {"kind": "image", "location": "image.jpg"},
            "gate": {
                "calibration": {"mode": "pixel_scale", "pixel_width_m": 0.01, "pixel_height_m": 0.02},
            },
        }
    )

    pipeline = build_pipeline(config)

    assert [stage.name for stage in pipeline.stages] == [
        "vehicle_detector",
        "gate_size",
        "plate_reader",
        "gate_event_aggregator",
        "gate_access",
    ]


def test_build_pipeline_inserts_world_projection_when_configured(tmp_path: Path) -> None:
    site_path = tmp_path / "site.yaml"
    site_path.write_text(
        """
site: cli-world-test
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
    config = RunConfig.model_validate(
        {
            "pipeline": "gate",
            "input": {"kind": "image", "location": "image.jpg", "source_id": "stream-1"},
            "gate": {
                "calibration": {"mode": "pixel_scale", "pixel_width_m": 0.01, "pixel_height_m": 0.02},
            },
            "world": {
                "site_config_path": str(site_path),
                "source_to_camera": {"stream-1": "down"},
            },
        }
    )

    pipeline = build_pipeline(config)

    assert [stage.name for stage in pipeline.stages] == [
        "vehicle_detector",
        "world_projection",
        "gate_size",
        "plate_reader",
        "gate_event_aggregator",
        "gate_access",
    ]


def test_cli_runs_gate_pipeline_with_fakes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HEIMDALL_PLATE_HASH_SALT", "test-salt")
    image_path = tmp_path / "image.jpg"
    cv2.imwrite(str(image_path), np.zeros((80, 100, 3), dtype=np.uint8))
    config_path = tmp_path / "config.yaml"
    frames_path = tmp_path / "frames.jsonl"
    events_path = tmp_path / "gate-events.jsonl"
    config_path.write_text(
        f"""
name: gate-cli-test
pipeline: gate
input:
  kind: image
  location: {image_path}
output:
  jsonl_path: {frames_path}
  gate_events_jsonl_path: {events_path}
eval:
  enabled: false
device:
  type: cpu
gate:
  vehicle_model:
    provider: fake
  plate_model:
    provider: fake
    options:
      plate_text: AA CT-910
  calibration:
    mode: pixel_scale
    pixel_width_m: 0.01
    pixel_height_m: 0.02
  access:
    allowlist: [AA CT-910]
""",
        encoding="utf-8",
    )

    assert main(["--config", str(config_path)]) == 0

    assert frames_path.exists()
    event_text = events_path.read_text(encoding="utf-8")
    assert "gate_event" in event_text
    assert "AA CT-910" not in event_text
    assert "<plate:redacted>" in event_text

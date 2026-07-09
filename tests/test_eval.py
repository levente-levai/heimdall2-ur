from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.config import load_config
from heimdall_vision.eval import RodoSolAlprDatasetAdapter, RunMetrics, run_primitive_benchmarks, write_report
from heimdall_vision.pipeline import Frame, FrameContext


def test_dataset_adapter_sidecar_fixture(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    image_path = images / "sample.jpg"
    cv2.imwrite(str(image_path), np.zeros((10, 12, 3), dtype=np.uint8))
    image_path.with_suffix(".txt").write_text(
        "plate: ABC123\nposition_plate: 1 2 3 4\nposition_vehicle: 0 1 8 9\n",
        encoding="utf-8",
    )

    samples = RodoSolAlprDatasetAdapter(tmp_path).load()
    assert len(samples) == 1
    assert samples[0].plate_text == "ABC123"
    assert samples[0].plate_bbox_xyxy == (1.0, 2.0, 4.0, 6.0)


def test_primitive_benchmarks_include_decode() -> None:
    results = run_primitive_benchmarks(iterations=1, width=64, height=48)
    names = {result.name for result in results}
    assert {"mask_alpha_overlay", "resize", "cvtColor", "decode_fps"} <= names


def test_report_writer(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
name: report-test
input:
  kind: image
  location: {tmp_path / "image.jpg"}
eval:
  enabled: true
device:
  type: cpu
""",
        encoding="utf-8",
    )
    config = load_config(config_path)
    metrics = RunMetrics()
    metrics.start()
    metrics.record(
        FrameContext(
            frame=Frame(
                frame_id=0,
                timestamp_s=0.0,
                image=np.zeros((4, 4, 3), dtype=np.uint8),
                source_id="test",
            )
        )
    )
    metrics.finish()

    report_path = write_report(path=tmp_path / "report.md", config=config, metrics=metrics)
    assert report_path.exists()
    assert report_path.with_suffix(".html").exists()
    assert "report-test" in report_path.read_text(encoding="utf-8")


from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.config import load_config
from heimdall_vision.eval import (
    RodoSolAlprDatasetAdapter,
    RunMetrics,
    UnidataAlprDatasetAdapter,
    load_dataset,
    run_primitive_benchmarks,
    write_report,
)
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


def test_unidata_adapter_loads_string_level_records(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    image_path = images / "sample.png"
    cv2.imwrite(str(image_path), np.zeros((10, 12, 3), dtype=np.uint8))
    (tmp_path / "annotations.json").write_text(
        """
{
  "samples": [
    {
      "file_name": "images/sample.png",
      "image_id": "sample",
      "plate_text": "ABC-123",
      "metadata": {"country": "Hungary", "source": "unidata"}
    }
  ]
}
""",
        encoding="utf-8",
    )

    samples = UnidataAlprDatasetAdapter(tmp_path).load()

    assert len(samples) == 1
    assert samples[0].image_path == image_path
    assert samples[0].plate_text == "ABC-123"
    assert samples[0].plate_bbox_xyxy is None
    assert samples[0].vehicle_bbox_xyxy is None
    assert samples[0].metadata["dataset"] == "unidata"


def test_load_dataset_maps_unidata(tmp_path: Path) -> None:
    config = load_config_dict({"dataset": {"kind": "unidata", "root": str(tmp_path)}})

    assert isinstance(load_dataset(config.dataset), UnidataAlprDatasetAdapter)


def test_primitive_benchmarks_include_decode() -> None:
    results = run_primitive_benchmarks(iterations=1, width=64, height=48)
    names = {result.name for result in results}
    assert {"mask_alpha_overlay", "resize", "cvtColor", "decode_fps"} <= names


def test_decode_benchmark_uses_reachable_target(monkeypatch) -> None:
    class FakeCapture:
        def __init__(self, target):
            self.target = target
            self.read_count = 0

        def isOpened(self):
            return True

        def read(self):
            if self.read_count >= 2:
                return False, None
            self.read_count += 1
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr("heimdall_vision.eval.benchmarks.cv2.VideoCapture", FakeCapture)

    results = run_primitive_benchmarks(iterations=2, decode_target="rtsp://ok", width=64, height=48)
    decode_result = next(result for result in results if result.name == "decode_fps")

    assert decode_result.iterations == 2
    assert decode_result.metadata["source"] == "rtsp://ok"
    assert decode_result.metadata["requested_source"] == "rtsp://ok"
    assert decode_result.metadata["fallback"] is False


def test_decode_benchmark_falls_back_when_target_unavailable(monkeypatch) -> None:
    requested_source = "rtsp://missing"

    class FakeCapture:
        def __init__(self, target):
            self.target = target
            self.read_count = 0

        def isOpened(self):
            return self.target != requested_source

        def read(self):
            if self.read_count >= 1:
                return False, None
            self.read_count += 1
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr("heimdall_vision.eval.benchmarks.cv2.VideoCapture", FakeCapture)

    results = run_primitive_benchmarks(iterations=1, decode_target=requested_source, width=64, height=48)
    decode_result = next(result for result in results if result.name == "decode_fps")

    assert decode_result.iterations == 1
    assert decode_result.metadata["source"] == "synthetic"
    assert decode_result.metadata["requested_source"] == requested_source
    assert decode_result.metadata["fallback"] is True
    assert "Could not open" in str(decode_result.metadata["fallback_reason"])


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


def load_config_dict(raw: dict) -> object:
    from heimdall_vision.config import RunConfig

    return RunConfig.model_validate({"input": {"kind": "image", "location": "image.jpg"}, **raw})

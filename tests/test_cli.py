from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.cli import main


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


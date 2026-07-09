import json
from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.output import JsonlSink, OutputManager, OverlayRenderer
from heimdall_vision.pipeline import Detection, Frame, FrameContext


def _context() -> FrameContext:
    frame = Frame(
        frame_id=0,
        timestamp_s=0.0,
        image=np.zeros((80, 80, 3), dtype=np.uint8),
        source_id="test",
    )
    mask = np.zeros((80, 80), dtype=bool)
    mask[50:60, 50:60] = True
    return FrameContext(
        frame=frame,
        detections=[Detection(bbox_xyxy=(45, 45, 65, 65), label="car", confidence=0.9, mask=mask)],
    )


def test_jsonl_sink_writes_context(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    with JsonlSink(path) as sink:
        sink.write_context(_context())

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["frame_id"] == 0
    assert record["detections"][0]["label"] == "car"


def test_overlay_mask_composition_changes_masked_pixels() -> None:
    context = _context()
    rendered = OverlayRenderer().render(context)
    assert rendered[55, 55].sum() > 0
    assert rendered.shape == context.frame.image.shape


def test_output_manager_writes_annotated_image(tmp_path: Path) -> None:
    annotated_dir = tmp_path / "annotated"
    with OutputManager(annotated_dir=annotated_dir) as outputs:
        outputs.write(_context())

    image_path = annotated_dir / "000000.jpg"
    assert image_path.exists()
    assert cv2.imread(str(image_path)) is not None

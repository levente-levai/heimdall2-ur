import json
from pathlib import Path

import cv2
import numpy as np
import pytest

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


def test_output_manager_writes_gate_event_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "gate-events.jsonl"
    context = _context()
    context.add_event("gate_event", {"event_id": "gate-1", "plate_hash": "abc"})
    context.add_event("debug", {"ignored": True})

    with OutputManager(gate_events_jsonl_path=path) as outputs:
        outputs.write(context)

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["kind"] == "gate_event"
    assert record["payload"]["event_id"] == "gate-1"
    assert "ignored" not in record["payload"]


def test_output_manager_events_only_context_skips_frame_jsonl(tmp_path: Path) -> None:
    frames_path = tmp_path / "frames.jsonl"
    events_path = tmp_path / "gate-events.jsonl"
    context = _context()
    context.metadata["events_only"] = True
    context.add_event("gate_event", {"event_id": "gate-1"})

    with OutputManager(jsonl_path=frames_path, gate_events_jsonl_path=events_path) as outputs:
        outputs.write(context)

    assert frames_path.read_text(encoding="utf-8") == ""
    assert "gate-1" in events_path.read_text(encoding="utf-8")


def test_output_manager_rejects_existing_jsonl_when_overwrite_false(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "results.jsonl"
    jsonl_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="output.overwrite: true"):
        OutputManager(jsonl_path=jsonl_path, overwrite=False).open()


def test_output_manager_rejects_existing_video_when_overwrite_false(tmp_path: Path) -> None:
    video_path = tmp_path / "annotated.mp4"
    video_path.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match=str(video_path)):
        OutputManager(video_path=video_path, overwrite=False).open()


def test_output_manager_rejects_nonempty_annotated_dir_when_overwrite_false(tmp_path: Path) -> None:
    annotated_dir = tmp_path / "annotated"
    annotated_dir.mkdir()
    (annotated_dir / "000000.jpg").write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="clear the path"):
        OutputManager(annotated_dir=annotated_dir, overwrite=False).open()

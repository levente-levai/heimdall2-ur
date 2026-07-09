import numpy as np

from heimdall_vision.gate import GateEventAggregator
from heimdall_vision.models import PlateRead
from heimdall_vision.pipeline import Detection, Frame, FrameContext


def _context(frame_id: int, detections: list[Detection] | None = None, reads: list[PlateRead] | None = None):
    context = FrameContext(
        frame=Frame(
            frame_id=frame_id,
            timestamp_s=float(frame_id),
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            source_id="gate",
        ),
        detections=detections or [],
    )
    if reads is not None:
        context.metadata["plate_reads"] = reads
    return context


def test_gate_event_aggregator_deduplicates_and_votes_plate_text() -> None:
    aggregator = GateEventAggregator(iou_threshold=0.2, max_missing_frames=1, min_event_frames=2)
    vehicle_1 = Detection(bbox_xyxy=(10, 10, 50, 50), label="car", confidence=0.8)
    vehicle_2 = Detection(bbox_xyxy=(12, 10, 52, 50), label="car", confidence=0.9)

    first = _context(
        1,
        [vehicle_1],
        [PlateRead(text="ABC-123", confidence=0.8, vehicle_bbox_xyxy=vehicle_1.bbox_xyxy, sharpness=10.0)],
    )
    second = _context(
        2,
        [vehicle_2],
        [PlateRead(text="ABC-128", confidence=0.7, vehicle_bbox_xyxy=vehicle_2.bbox_xyxy, sharpness=20.0)],
    )
    aggregator.process(first)
    aggregator.process(second)
    completed = aggregator.process(_context(3))

    assert "plate_reads" not in first.metadata
    assert not completed.events

    completed = aggregator.process(_context(4))
    event = completed.events[0]

    assert event.kind == "gate_event"
    assert event.payload["frame_count"] == 2
    assert event.payload["best_plate_text"] == "ABC-123"
    assert event.payload["voted_plate_text"] == "ABC-123"


def test_gate_event_aggregator_flushes_final_track_events_only() -> None:
    aggregator = GateEventAggregator(max_missing_frames=5)
    vehicle = Detection(bbox_xyxy=(10, 10, 50, 50), label="car", confidence=0.8)
    aggregator.process(
        _context(
            1,
            [vehicle],
            [PlateRead(text="AA CT-910", confidence=0.95, vehicle_bbox_xyxy=vehicle.bbox_xyxy)],
        )
    )

    finalized = aggregator.finalize()

    assert finalized[0].metadata["events_only"] is True
    assert finalized[0].events[0].payload["best_plate_text"] == "AA CT-910"


def test_gate_event_aggregator_finalize_does_not_reemit_last_context_events() -> None:
    aggregator = GateEventAggregator(max_missing_frames=0)
    vehicle = Detection(bbox_xyxy=(10, 10, 50, 50), label="car", confidence=0.8)
    aggregator.process(
        _context(
            1,
            [vehicle],
            [PlateRead(text="AA CT-910", confidence=0.95, vehicle_bbox_xyxy=vehicle.bbox_xyxy)],
        )
    )
    last_processed = aggregator.process(_context(2))
    finalized = aggregator.finalize()
    event_ids = [
        event.payload["event_id"]
        for context in [last_processed, *finalized]
        for event in context.events
        if event.kind == "gate_event"
    ]

    assert event_ids == ["gate-1"]
    assert len(event_ids) == len(set(event_ids))

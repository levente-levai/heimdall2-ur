"""Gate-event aggregation and de-duplication."""

from __future__ import annotations

from dataclasses import dataclass, field

from heimdall_vision.models import PlateRead
from heimdall_vision.pipeline import Detection, FrameContext, Stage
from heimdall_vision.pipeline.context import BBoxXYXY

VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}


@dataclass(slots=True)
class _Observation:
    frame_id: int
    timestamp_s: float
    bbox_xyxy: BBoxXYXY
    label: str
    confidence: float | None
    plate_reads: list[PlateRead] = field(default_factory=list)
    size_estimate: dict | None = None
    access_decision: dict | None = None


@dataclass(slots=True)
class _TrackState:
    track_id: str
    observations: list[_Observation] = field(default_factory=list)
    missing_frames: int = 0

    @property
    def latest_bbox(self) -> BBoxXYXY:
        return self.observations[-1].bbox_xyxy


class GateEventAggregator(Stage):
    """Aggregate per-frame vehicle/plate observations into one gate event."""

    name = "gate_event_aggregator"

    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        max_missing_frames: int = 3,
        min_event_frames: int = 1,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.min_event_frames = min_event_frames
        self._tracks: list[_TrackState] = []
        self._next_track_id = 1
        self._last_context: FrameContext | None = None

    def process(self, context: FrameContext) -> FrameContext:
        self._last_context = context
        plate_reads = _coerce_plate_reads(context.metadata.pop("plate_reads", []))
        vehicle_detections = [detection for detection in context.detections if detection.label in VEHICLE_LABELS]
        matched_track_ids: set[str] = set()

        for detection in vehicle_detections:
            track = self._match_track(detection)
            if track is None:
                track = self._new_track()
                self._tracks.append(track)
            matched_track_ids.add(track.track_id)
            track.missing_frames = 0
            track.observations.append(
                _Observation(
                    frame_id=context.frame.frame_id,
                    timestamp_s=context.frame.timestamp_s,
                    bbox_xyxy=detection.bbox_xyxy,
                    label=detection.label,
                    confidence=detection.confidence,
                    plate_reads=_reads_for_detection(plate_reads, detection),
                    size_estimate=context.metadata.get("size_estimate"),
                    access_decision=context.metadata.get("access_decision"),
                )
            )

        for track in list(self._tracks):
            if track.track_id in matched_track_ids:
                continue
            track.missing_frames += 1
            if track.missing_frames > self.max_missing_frames:
                self._emit_if_ready(context, track)
                self._tracks.remove(track)
        return context

    def finalize(self) -> list[FrameContext]:
        if self._last_context is None:
            return []
        context = FrameContext(
            frame=self._last_context.frame,
            metadata={"events_only": True},
        )
        for track in list(self._tracks):
            self._emit_if_ready(context, track)
            self._tracks.remove(track)
        return [context] if context.events else []

    def _match_track(self, detection: Detection) -> _TrackState | None:
        best_track: _TrackState | None = None
        best_iou = 0.0
        for track in self._tracks:
            iou = _bbox_iou(track.latest_bbox, detection.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_track = track
        if best_track is None or best_iou < self.iou_threshold:
            return None
        return best_track

    def _new_track(self) -> _TrackState:
        track = _TrackState(track_id=f"gate-{self._next_track_id}")
        self._next_track_id += 1
        return track

    def _emit_if_ready(self, context: FrameContext, track: _TrackState) -> None:
        if len(track.observations) < self.min_event_frames:
            return
        payload = _event_payload(track)
        context.add_event("gate_event", payload=payload, confidence=payload.get("vehicle_confidence"))


def _event_payload(track: _TrackState) -> dict:
    first = track.observations[0]
    last = track.observations[-1]
    best_plate = _best_plate_read(track)
    payload = {
        "event_id": track.track_id,
        "track_id": track.track_id,
        "start_frame_id": first.frame_id,
        "end_frame_id": last.frame_id,
        "start_timestamp_s": first.timestamp_s,
        "end_timestamp_s": last.timestamp_s,
        "frame_count": len(track.observations),
        "vehicle_label": last.label,
        "vehicle_confidence": last.confidence,
        "bbox_xyxy": list(last.bbox_xyxy),
    }
    if best_plate is not None:
        payload["best_plate_text"] = best_plate.text
        payload["best_plate_confidence"] = best_plate.confidence
        payload["best_plate_sharpness"] = best_plate.sharpness
        payload["voted_plate_text"] = _majority_vote_plate_text(track) or best_plate.text
    if last.size_estimate is not None:
        payload["size_estimate"] = last.size_estimate
    if last.access_decision is not None:
        payload["access_decision"] = last.access_decision
    return payload


def _best_plate_read(track: _TrackState) -> PlateRead | None:
    reads = [read for observation in track.observations for read in observation.plate_reads]
    if not reads:
        return None
    return max(reads, key=lambda read: (read.confidence, read.sharpness or 0.0))


def _majority_vote_plate_text(track: _TrackState) -> str | None:
    texts = [read.text for observation in track.observations for read in observation.plate_reads if read.text]
    if not texts:
        return None
    lengths = {len(text) for text in texts}
    if len(lengths) != 1:
        return max(texts, key=texts.count)
    voted_chars = []
    for index in range(len(texts[0])):
        chars = [text[index] for text in texts]
        voted_chars.append(max(sorted(set(chars)), key=chars.count))
    return "".join(voted_chars)


def _reads_for_detection(plate_reads: list[PlateRead], detection: Detection) -> list[PlateRead]:
    matched: list[PlateRead] = []
    for read in plate_reads:
        if read.vehicle_bbox_xyxy is not None and _bbox_iou(read.vehicle_bbox_xyxy, detection.bbox_xyxy) > 0.5:
            matched.append(read)
        elif read.bbox_xyxy is not None and _bbox_intersects(read.bbox_xyxy, detection.bbox_xyxy):
            matched.append(read)
    return matched


def _coerce_plate_reads(raw_reads: object) -> list[PlateRead]:
    if not isinstance(raw_reads, list):
        return []
    reads: list[PlateRead] = []
    for raw in raw_reads:
        if isinstance(raw, PlateRead):
            reads.append(raw)
        elif isinstance(raw, dict) and raw.get("text"):
            reads.append(
                PlateRead(
                    text=str(raw["text"]),
                    confidence=float(raw.get("confidence", 0.0)),
                    bbox_xyxy=tuple(raw["bbox_xyxy"]) if raw.get("bbox_xyxy") else None,
                    vehicle_bbox_xyxy=tuple(raw["vehicle_bbox_xyxy"]) if raw.get("vehicle_bbox_xyxy") else None,
                    sharpness=float(raw["sharpness"]) if raw.get("sharpness") is not None else None,
                    attributes=dict(raw.get("attributes", {})),
                )
            )
    return reads


def _bbox_iou(left: BBoxXYXY, right: BBoxXYXY) -> float:
    left_x1, left_y1, left_x2, left_y2 = left
    right_x1, right_y1, right_x2, right_y2 = right
    inter_x1 = max(left_x1, right_x1)
    inter_y1 = max(left_y1, right_y1)
    inter_x2 = min(left_x2, right_x2)
    inter_y2 = min(left_y2, right_y2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0
    left_area = max(0.0, left_x2 - left_x1) * max(0.0, left_y2 - left_y1)
    right_area = max(0.0, right_x2 - right_x1) * max(0.0, right_y2 - right_y1)
    union = left_area + right_area - inter_area
    return inter_area / union if union else 0.0


def _bbox_intersects(left: BBoxXYXY, right: BBoxXYXY) -> bool:
    return not (left[2] <= right[0] or right[2] <= left[0] or left[3] <= right[1] or right[3] <= left[1])

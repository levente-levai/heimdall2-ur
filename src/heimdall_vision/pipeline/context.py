"""Per-frame data structures for the vision pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


BBoxXYXY = tuple[float, float, float, float]


@dataclass(slots=True)
class Frame:
    """One decoded image/frame emitted by a media source."""

    frame_id: int
    timestamp_s: float
    image: np.ndarray
    source_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Detection:
    """Forward-compatible object detection placeholder."""

    bbox_xyxy: BBoxXYXY
    label: str
    confidence: float | None = None
    mask: np.ndarray | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "bbox_xyxy": list(self.bbox_xyxy),
            "label": self.label,
            "confidence": self.confidence,
            "attributes": self.attributes,
        }
        if self.mask is not None:
            record["mask"] = {"shape": list(self.mask.shape), "dtype": str(self.mask.dtype)}
        return record


@dataclass(slots=True)
class Track:
    """Forward-compatible tracking placeholder."""

    track_id: str
    bbox_xyxy: BBoxXYXY | None = None
    label: str | None = None
    confidence: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox_xyxy": list(self.bbox_xyxy) if self.bbox_xyxy is not None else None,
            "label": self.label,
            "confidence": self.confidence,
            "attributes": self.attributes,
        }


@dataclass(slots=True)
class Event:
    """Structured event emitted by stages."""

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "payload": self.payload,
            "confidence": self.confidence,
        }


@dataclass(slots=True)
class FrameContext:
    """Mutable context enriched by each pipeline stage."""

    frame: Frame
    detections: list[Detection] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    world: dict[str, Any] = field(default_factory=dict)
    stage_latencies_ms: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_event(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        confidence: float | None = None,
    ) -> None:
        self.events.append(Event(kind=kind, payload=payload or {}, confidence=confidence))

    def to_record(self) -> dict[str, Any]:
        """Serialize frame-level results without embedding pixel data."""

        image = self.frame.image
        return {
            "frame_id": self.frame.frame_id,
            "timestamp_s": self.frame.timestamp_s,
            "source_id": self.frame.source_id,
            "image": {
                "height": int(image.shape[0]),
                "width": int(image.shape[1]),
                "channels": int(image.shape[2]) if image.ndim == 3 else 1,
                "dtype": str(image.dtype),
            },
            "source_metadata": self.frame.metadata,
            "detections": [detection.to_record() for detection in self.detections],
            "tracks": [track.to_record() for track in self.tracks],
            "events": [event.to_record() for event in self.events],
            "world": self.world,
            "stage_latencies_ms": self.stage_latencies_ms,
            "metadata": self.metadata,
        }


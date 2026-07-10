"""Pipeline stages that enrich frame contexts with world-frame data."""

from __future__ import annotations

from heimdall_vision.pipeline import FrameContext, Stage
from heimdall_vision.world.model import WorldModel


class WorldProjectionStage(Stage):
    """Project detection and track ground-contact points into the world frame."""

    name = "world_projection"

    def __init__(self, world_model: WorldModel, *, source_to_camera: dict[str, str] | None = None) -> None:
        self.world_model = world_model
        self.source_to_camera = source_to_camera or {}

    def process(self, context: FrameContext) -> FrameContext:
        camera_id = self.source_to_camera.get(context.frame.source_id, context.frame.source_id)
        context.world["camera_id"] = camera_id
        detection_records = []
        track_records = []
        try:
            for index, detection in enumerate(context.detections):
                projection = self.world_model.project_detection_ground_point(camera_id, detection.bbox_xyxy)
                if projection is None:
                    continue
                record = {
                    "detection_index": index,
                    "label": detection.label,
                    **projection.to_record(),
                }
                detection.attributes["world"] = projection.to_record()
                detection_records.append(record)
            for index, track in enumerate(context.tracks):
                if track.bbox_xyxy is None:
                    continue
                projection = self.world_model.project_detection_ground_point(camera_id, track.bbox_xyxy)
                if projection is None:
                    continue
                record = {
                    "track_index": index,
                    "track_id": track.track_id,
                    **projection.to_record(),
                }
                track.attributes["world"] = projection.to_record()
                track_records.append(record)
        except KeyError as exc:
            context.world["projection_error"] = str(exc)
            return context

        context.world["detections"] = detection_records
        context.world["tracks"] = track_records
        return context

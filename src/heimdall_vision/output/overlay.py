"""Annotated-frame rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from heimdall_vision.output.jsonl import JsonlSink
from heimdall_vision.pipeline import Detection, FrameContext, Track

ColorBGR = tuple[int, int, int]


@dataclass(slots=True)
class OverlayOptions:
    bbox_color: ColorBGR = (0, 220, 255)
    track_color: ColorBGR = (80, 255, 80)
    mask_color: ColorBGR = (255, 80, 80)
    text_color: ColorBGR = (255, 255, 255)
    text_bg_color: ColorBGR = (0, 0, 0)
    mask_alpha: float = 0.35
    line_thickness: int = 2
    font_scale: float = 0.5
    show_frame_id: bool = True


class OverlayRenderer:
    """Renders pipeline annotations onto a copy of the frame."""

    def __init__(self, options: OverlayOptions | None = None) -> None:
        self.options = options or OverlayOptions()

    def render(self, context: FrameContext) -> np.ndarray:
        image = context.frame.image.copy()
        for detection in context.detections:
            self._draw_detection(image, detection)
        for track in context.tracks:
            self._draw_track(image, track)
        if self.options.show_frame_id:
            self._draw_label(image, f"frame {context.frame.frame_id}", (8, 20))
        return image

    def _draw_detection(self, image: np.ndarray, detection: Detection) -> None:
        if detection.mask is not None:
            self._composite_mask(image, detection.mask, self.options.mask_color)
        x1, y1, x2, y2 = _bbox_to_ints(detection.bbox_xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), self.options.bbox_color, self.options.line_thickness)
        label = detection.label
        if detection.confidence is not None:
            label = f"{label} {detection.confidence:.2f}"
        self._draw_label(image, label, (x1, max(12, y1 - 6)))

    def _draw_track(self, image: np.ndarray, track: Track) -> None:
        if track.bbox_xyxy is not None:
            x1, y1, x2, y2 = _bbox_to_ints(track.bbox_xyxy)
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                self.options.track_color,
                self.options.line_thickness,
            )
            self._draw_label(image, f"id {track.track_id}", (x1, min(image.shape[0] - 4, y2 + 16)))

    def _draw_label(self, image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
        x, y = origin
        (width, height), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.options.font_scale,
            1,
        )
        y_top = max(0, y - height - baseline)
        cv2.rectangle(
            image,
            (x, y_top),
            (min(image.shape[1] - 1, x + width + 4), min(image.shape[0] - 1, y + baseline + 2)),
            self.options.text_bg_color,
            thickness=-1,
        )
        cv2.putText(
            image,
            text,
            (x + 2, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.options.font_scale,
            self.options.text_color,
            1,
            cv2.LINE_AA,
        )

    def _composite_mask(self, image: np.ndarray, mask: np.ndarray, color: ColorBGR) -> None:
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(
                mask.astype("uint8"),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        mask_bool = mask.astype(bool)
        if not mask_bool.any():
            return
        # TODO(spike-4): real instance masks need an ROI-bounded blend, likely
        # cv2.addWeighted or an in-place blend, to avoid full-frame boolean scatter cost.
        color_array = np.asarray(color, dtype=np.float32)
        alpha = np.float32(self.options.mask_alpha)
        pixels = image[mask_bool].astype(np.float32)
        image[mask_bool] = ((1.0 - alpha) * pixels + alpha * color_array).astype(np.uint8)


def _bbox_to_ints(bbox_xyxy: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox_xyxy
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


class OutputManager:
    """Writes configured structured and visual outputs for a run."""

    def __init__(
        self,
        *,
        jsonl_path: str | Path | None = None,
        gate_events_jsonl_path: str | Path | None = None,
        annotated_dir: str | Path | None = None,
        video_path: str | Path | None = None,
        display: bool = False,
        overwrite: bool = True,
        renderer: OverlayRenderer | None = None,
    ) -> None:
        self.jsonl_sink = JsonlSink(jsonl_path) if jsonl_path else None
        self.gate_events_sink = JsonlSink(gate_events_jsonl_path) if gate_events_jsonl_path else None
        self.annotated_dir = Path(annotated_dir) if annotated_dir else None
        self.video_path = Path(video_path) if video_path else None
        self.display = display
        self.overwrite = overwrite
        self.renderer = renderer or OverlayRenderer()
        self._video_writer: cv2.VideoWriter | None = None

    def open(self) -> OutputManager:
        self._check_overwrite_allowed()
        if self.jsonl_sink is not None:
            self.jsonl_sink.open()
        if self.gate_events_sink is not None:
            self.gate_events_sink.open()
        if self.annotated_dir is not None:
            self.annotated_dir.mkdir(parents=True, exist_ok=True)
        if self.video_path is not None:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def write(self, context: FrameContext) -> None:
        if context.metadata.get("events_only"):
            if self.gate_events_sink is not None:
                self._write_gate_events(context)
            return

        if self.jsonl_sink is not None:
            self.jsonl_sink.write_context(context)
        if self.gate_events_sink is not None:
            self._write_gate_events(context)

        if not self._needs_overlay():
            return

        rendered = self.renderer.render(context)
        if self.annotated_dir is not None:
            path = self.annotated_dir / f"{context.frame.frame_id:06d}.jpg"
            cv2.imwrite(str(path), rendered)
        if self.video_path is not None:
            self._write_video_frame(rendered, context)
        if self.display:
            self._display_frame(rendered)

    def close(self) -> None:
        if self.jsonl_sink is not None:
            self.jsonl_sink.close()
        if self.gate_events_sink is not None:
            self.gate_events_sink.close()
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        if self.display:
            cv2.destroyAllWindows()

    def _needs_overlay(self) -> bool:
        return self.annotated_dir is not None or self.video_path is not None or self.display

    def _check_overwrite_allowed(self) -> None:
        if self.overwrite:
            return
        if self.jsonl_sink is not None and self.jsonl_sink.path.exists():
            _raise_overwrite_error(self.jsonl_sink.path)
        if self.gate_events_sink is not None and self.gate_events_sink.path.exists():
            _raise_overwrite_error(self.gate_events_sink.path)
        if self.video_path is not None and self.video_path.exists():
            _raise_overwrite_error(self.video_path)
        if self.annotated_dir is not None and self.annotated_dir.exists() and any(self.annotated_dir.iterdir()):
            _raise_overwrite_error(self.annotated_dir)

    def _write_video_frame(self, image: np.ndarray, context: FrameContext) -> None:
        if self.video_path is None:
            return
        if self._video_writer is None:
            fps = float(context.frame.metadata.get("fps", 0.0) or 0.0) or 30.0
            height, width = image.shape[:2]
            video_writer_fourcc = getattr(cv2, "VideoWriter_fourcc")
            fourcc = video_writer_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(str(self.video_path), fourcc, fps, (width, height))
            if not self._video_writer.isOpened():
                raise RuntimeError(f"Could not open video writer: {self.video_path}")
        self._video_writer.write(image)

    def _write_gate_events(self, context: FrameContext) -> None:
        if self.gate_events_sink is None:
            return
        for event in context.events:
            if event.kind != "gate_event":
                continue
            self.gate_events_sink.write_record(
                {
                    "frame_id": context.frame.frame_id,
                    "timestamp_s": context.frame.timestamp_s,
                    "source_id": context.frame.source_id,
                    **event.to_record(),
                }
            )

    def _display_frame(self, image: np.ndarray) -> None:
        try:
            cv2.imshow("heimdall-vision", image)
            cv2.waitKey(1)
        except cv2.error as exc:
            raise RuntimeError("Display output requires an OpenCV build with GUI support") from exc

    def __enter__(self) -> OutputManager:
        return self.open()

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _raise_overwrite_error(path: Path) -> None:
    raise FileExistsError(
        f"Output path already exists and overwrite is false: {path}. "
        "Set output.overwrite: true or clear the path before rerunning."
    )

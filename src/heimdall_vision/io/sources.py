"""Media sources backed by OpenCV decode today and replaceable later."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import cv2

from heimdall_vision.pipeline import Frame


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class MediaSource(ABC):
    """Source of decoded frames.

    This is the decode boundary for the rest of the application. OpenCV is the
    first implementation, but later hardware-decode backends should preserve this
    iterator contract.
    """

    def __init__(self, source_id: str, max_frames: int | None = None) -> None:
        self.source_id = source_id
        self.max_frames = max_frames

    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Yield decoded frames with monotonic ids and timestamps."""

    def __iter__(self) -> Iterator[Frame]:
        return self.frames()

    def _limit_reached(self, frame_id: int) -> bool:
        return self.max_frames is not None and frame_id >= self.max_frames


class ImageSource(MediaSource):
    """Single-image source."""

    def __init__(self, path: str | Path, source_id: str | None = None) -> None:
        self.path = Path(path)
        super().__init__(source_id=source_id or self.path.stem, max_frames=1)

    def frames(self) -> Iterator[Frame]:
        image = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {self.path}")
        yield Frame(
            frame_id=0,
            timestamp_s=0.0,
            image=image,
            source_id=self.source_id,
            metadata={"path": str(self.path), "source_type": "image"},
        )


class ImageDirectorySource(MediaSource):
    """Sorted image-directory source."""

    def __init__(
        self,
        path: str | Path,
        source_id: str | None = None,
        fps: float = 1.0,
        max_frames: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.fps = fps
        super().__init__(source_id=source_id or self.path.name, max_frames=max_frames)

    def frames(self) -> Iterator[Frame]:
        if not self.path.is_dir():
            raise NotADirectoryError(f"Image directory does not exist: {self.path}")
        image_paths = sorted(
            path
            for path in self.path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise FileNotFoundError(f"No supported images found in: {self.path}")

        timestamp_step = 1.0 / self.fps if self.fps > 0 else 0.0
        frame_id = 0
        for image_path in image_paths:
            if self._limit_reached(frame_id):
                break
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            yield Frame(
                frame_id=frame_id,
                timestamp_s=frame_id * timestamp_step,
                image=image,
                source_id=self.source_id,
                metadata={
                    "path": str(image_path),
                    "source_type": "image_directory",
                    "directory": str(self.path),
                },
            )
            frame_id += 1


class OpenCVCaptureSource(MediaSource):
    """Base class for OpenCV VideoCapture-backed sources."""

    source_type = "capture"

    def __init__(
        self,
        capture_target: str | int,
        source_id: str,
        max_frames: int | None = None,
    ) -> None:
        self.capture_target = capture_target
        super().__init__(source_id=source_id, max_frames=max_frames)

    def _open(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self.capture_target)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open media source: {self.capture_target}")
        return capture

    def _capture_metadata(self, capture: cv2.VideoCapture) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "capture_target": str(self.capture_target),
            "decoder": "opencv_ffmpeg_cpu",
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
            "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        }

    def frames(self) -> Iterator[Frame]:
        capture = self._open()
        metadata = self._capture_metadata(capture)
        fps = metadata["fps"]
        try:
            frame_id = 0
            started = monotonic()
            while not self._limit_reached(frame_id):
                ok, image = capture.read()
                if not ok:
                    break
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp_ms and timestamp_ms > 0:
                    timestamp_s = float(timestamp_ms) / 1000.0
                elif fps > 0:
                    timestamp_s = frame_id / fps
                else:
                    timestamp_s = monotonic() - started
                yield Frame(
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    image=image,
                    source_id=self.source_id,
                    metadata=metadata.copy(),
                )
                frame_id += 1
        finally:
            capture.release()


class VideoFileSource(OpenCVCaptureSource):
    """Video-file source."""

    source_type = "video_file"

    def __init__(
        self,
        path: str | Path,
        source_id: str | None = None,
        max_frames: int | None = None,
    ) -> None:
        self.path = Path(path)
        super().__init__(
            capture_target=str(self.path),
            source_id=source_id or self.path.stem,
            max_frames=max_frames,
        )

    def _open(self) -> cv2.VideoCapture:
        if not self.path.exists():
            raise FileNotFoundError(f"Video file does not exist: {self.path}")
        return super()._open()


class USBCameraSource(OpenCVCaptureSource):
    """USB camera source by device index."""

    source_type = "usb_camera"

    def __init__(
        self,
        index: int,
        source_id: str | None = None,
        max_frames: int | None = None,
    ) -> None:
        super().__init__(
            capture_target=index,
            source_id=source_id or f"usb_{index}",
            max_frames=max_frames,
        )


class RTSPSource(OpenCVCaptureSource):
    """RTSP source with simple reconnect attempts."""

    source_type = "rtsp"

    def __init__(
        self,
        url: str,
        source_id: str | None = None,
        max_frames: int | None = None,
        reconnect_attempts: int = 3,
        reconnect_delay_s: float = 1.0,
    ) -> None:
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_delay_s = reconnect_delay_s
        super().__init__(
            capture_target=url,
            source_id=source_id or "rtsp",
            max_frames=max_frames,
        )

    def frames(self) -> Iterator[Frame]:
        frame_id = 0
        attempts_left = self.reconnect_attempts
        capture: cv2.VideoCapture | None = None
        metadata: dict[str, Any] | None = None
        started = monotonic()
        try:
            while not self._limit_reached(frame_id):
                if capture is None:
                    capture = self._open()
                    metadata = self._capture_metadata(capture)
                    metadata["reconnect_attempts"] = self.reconnect_attempts

                ok, image = capture.read()
                if not ok:
                    capture.release()
                    capture = None
                    if attempts_left <= 0:
                        break
                    attempts_left -= 1
                    sleep(self.reconnect_delay_s)
                    continue

                attempts_left = self.reconnect_attempts
                fps = float(metadata.get("fps", 0.0)) if metadata else 0.0
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp_ms and timestamp_ms > 0:
                    timestamp_s = float(timestamp_ms) / 1000.0
                elif fps > 0:
                    timestamp_s = frame_id / fps
                else:
                    timestamp_s = monotonic() - started

                yield Frame(
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    image=image,
                    source_id=self.source_id,
                    metadata=(metadata or {}).copy(),
                )
                frame_id += 1
        finally:
            if capture is not None:
                capture.release()


def create_media_source(
    kind: str,
    location: str | int,
    *,
    source_id: str | None = None,
    max_frames: int | None = None,
    directory_fps: float = 1.0,
    reconnect_attempts: int = 3,
    reconnect_delay_s: float = 1.0,
) -> MediaSource:
    """Factory used by config and CLI wiring."""

    normalized = kind.lower().replace("-", "_")
    if normalized == "image":
        return ImageSource(path=str(location), source_id=source_id)
    if normalized in {"image_dir", "directory"}:
        return ImageDirectorySource(
            path=str(location),
            source_id=source_id,
            fps=directory_fps,
            max_frames=max_frames,
        )
    if normalized == "video":
        return VideoFileSource(path=str(location), source_id=source_id, max_frames=max_frames)
    if normalized in {"usb", "webcam"}:
        return USBCameraSource(index=int(location), source_id=source_id, max_frames=max_frames)
    if normalized == "rtsp":
        return RTSPSource(
            url=str(location),
            source_id=source_id,
            max_frames=max_frames,
            reconnect_attempts=reconnect_attempts,
            reconnect_delay_s=reconnect_delay_s,
        )
    raise ValueError(f"Unsupported media source kind: {kind}")

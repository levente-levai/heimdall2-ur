from pathlib import Path

import cv2
import numpy as np
import pytest

from heimdall_vision.io import (
    ImageDirectorySource,
    ImageSource,
    RTSPSource,
    USBCameraSource,
    VideoFileSource,
)


def _write_image(path: Path, value: int = 40) -> None:
    image = np.full((16, 20, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_image_and_directory_sources(tmp_path: Path) -> None:
    image_path = tmp_path / "single.jpg"
    _write_image(image_path)
    frame = next(iter(ImageSource(image_path)))
    assert frame.frame_id == 0
    assert frame.metadata["source_type"] == "image"

    image_dir = tmp_path / "frames"
    image_dir.mkdir()
    _write_image(image_dir / "b.jpg", value=2)
    _write_image(image_dir / "a.jpg", value=1)
    frames = list(ImageDirectorySource(image_dir, fps=2.0))
    assert [frame.frame_id for frame in frames] == [0, 1]
    assert [frame.timestamp_s for frame in frames] == [0.0, 0.5]


def test_image_directory_source_skips_unreadable_files_without_frame_id_gaps(tmp_path: Path) -> None:
    image_dir = tmp_path / "frames"
    image_dir.mkdir()
    _write_image(image_dir / "00.jpg", value=1)
    (image_dir / "01.jpg").write_text("not an image", encoding="utf-8")
    _write_image(image_dir / "02.jpg", value=2)

    frames = list(ImageDirectorySource(image_dir, fps=4.0))

    assert [frame.frame_id for frame in frames] == [0, 1]
    assert [frame.timestamp_s for frame in frames] == [0.0, 0.25]


def test_video_file_source(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (20, 16))
    assert writer.isOpened()
    for index in range(3):
        writer.write(np.full((16, 20, 3), index, dtype=np.uint8))
    writer.release()

    frames = list(VideoFileSource(video_path, max_frames=2))
    assert len(frames) == 2
    assert frames[0].metadata["source_type"] == "video_file"
    assert frames[0].metadata["decoder"] == "opencv_ffmpeg_cpu"


def test_usb_and_rtsp_sources_use_capture_boundary(monkeypatch) -> None:
    class FakeCapture:
        def __init__(self, target):
            self.target = target
            self.read_count = 0
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            if self.read_count >= 2:
                return False, None
            self.read_count += 1
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def get(self, _prop):
            return 0

        def release(self):
            self.released = True

    monkeypatch.setattr("heimdall_vision.io.sources.cv2.VideoCapture", FakeCapture)

    usb_frames = list(USBCameraSource(index=0, max_frames=1))
    assert len(usb_frames) == 1
    assert usb_frames[0].metadata["source_type"] == "usb_camera"

    rtsp_frames = list(RTSPSource(url="rtsp://example.local/stream", max_frames=1))
    assert len(rtsp_frames) == 1
    assert rtsp_frames[0].metadata["source_type"] == "rtsp"


def test_rtsp_reconnect_budget_resets_after_success(monkeypatch) -> None:
    outcomes = iter([True, False, True, False, True, False, True])

    class FakeCapture:
        def __init__(self, _target):
            pass

        def isOpened(self):
            return True

        def read(self):
            try:
                ok = next(outcomes)
            except StopIteration:
                pytest.fail("RTSP source requested more frames than expected")
            if not ok:
                return False, None
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def get(self, _prop):
            return 0

        def release(self):
            pass

    monkeypatch.setattr("heimdall_vision.io.sources.cv2.VideoCapture", FakeCapture)

    frames = list(
        RTSPSource(
            url="rtsp://example.local/stream",
            max_frames=4,
            reconnect_attempts=1,
            reconnect_delay_s=0,
        )
    )

    assert [frame.frame_id for frame in frames] == [0, 1, 2, 3]


def test_rtsp_reconnect_budget_stops_after_consecutive_failures(monkeypatch) -> None:
    outcomes = iter([True, False, False, False, True])

    class FakeCapture:
        def __init__(self, _target):
            pass

        def isOpened(self):
            return True

        def read(self):
            try:
                ok = next(outcomes)
            except StopIteration:
                pytest.fail("RTSP source requested more frames than expected")
            if not ok:
                return False, None
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def get(self, _prop):
            return 0

        def release(self):
            pass

    monkeypatch.setattr("heimdall_vision.io.sources.cv2.VideoCapture", FakeCapture)

    frames = list(
        RTSPSource(
            url="rtsp://example.local/stream",
            max_frames=2,
            reconnect_attempts=2,
            reconnect_delay_s=0,
        )
    )

    assert [frame.frame_id for frame in frames] == [0]

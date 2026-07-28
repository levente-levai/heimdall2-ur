"""Camera configuration, selection, and snapshot access."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

from heimdall_vision.showcase.discovery import CameraCandidate, discover_cameras

CAMERA_IDS = ("camera-1", "camera-2")
STREAM_CHANNELS = {"main": "101", "sub": "102"}


@dataclass(frozen=True, slots=True)
class ShowcaseConfig:
    """Environment-backed showcase server configuration."""

    data_dir: Path = Path("/data/experiments")
    camera_user: str = "admin"
    camera_password: str = ""
    cam1_host: str = ""
    cam2_host: str = ""
    port: int = 8000
    infer_stream: str = "sub"
    poll_ms: int = 1500
    yolo_model: str = "yolo11n.pt"
    models_dir: Path = Path("/models")
    fastalpr_options: dict[str, Any] = field(default_factory=dict)
    plate_hash_salt: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ShowcaseConfig:
        values = env or os.environ
        return cls(
            data_dir=Path(values.get("HEIMDALL_SHOWCASE_DATA_DIR", "/data/experiments")),
            camera_user=values.get("HEIMDALL_SHOWCASE_CAMERA_USER", "admin"),
            camera_password=values.get("HEIMDALL_SHOWCASE_CAMERA_PASSWORD", ""),
            cam1_host=values.get("HEIMDALL_SHOWCASE_CAM1_HOST", ""),
            cam2_host=values.get("HEIMDALL_SHOWCASE_CAM2_HOST", ""),
            port=_int_env(values, "HEIMDALL_SHOWCASE_PORT", 8000),
            infer_stream=_stream_env(values.get("HEIMDALL_SHOWCASE_INFER_STREAM", "sub")),
            poll_ms=_int_env(values, "HEIMDALL_SHOWCASE_POLL_MS", 1500),
            yolo_model=values.get("HEIMDALL_SHOWCASE_YOLO_MODEL", "yolo11n.pt"),
            models_dir=Path(values.get("HEIMDALL_SHOWCASE_MODELS_DIR", "/models")),
            fastalpr_options=_json_env(values.get("HEIMDALL_SHOWCASE_FASTALPR_OPTIONS_JSON", "{}")),
            plate_hash_salt=values.get("HEIMDALL_PLATE_HASH_SALT", ""),
        )


class CameraRegistry:
    """Mutable two-slot camera selection state."""

    def __init__(self, config: ShowcaseConfig) -> None:
        self.config = config
        self._hosts = {
            "camera-1": config.cam1_host,
            "camera-2": config.cam2_host,
        }

    def records(self) -> list[dict[str, object]]:
        return [
            {
                "id": camera_id,
                "host": self._hosts[camera_id],
                "connected": bool(self._hosts[camera_id]),
                "stream": self.config.infer_stream,
            }
            for camera_id in CAMERA_IDS
        ]

    def host_for(self, camera_id: str) -> str:
        _validate_camera_id(camera_id)
        return self._hosts[camera_id]

    def select(self, *, camera_1_host: str = "", camera_2_host: str = "") -> list[dict[str, object]]:
        self._hosts["camera-1"] = camera_1_host.strip()
        self._hosts["camera-2"] = camera_2_host.strip()
        return self.records()

    def discover(self) -> list[dict[str, object]]:
        candidates = discover_cameras()
        records = [candidate.to_api_record() for candidate in candidates]
        pinned = [
            CameraCandidate(host=host).to_api_record()
            for host in (self.config.cam1_host, self.config.cam2_host)
            if host and all(record.get("host") != host for record in records)
        ]
        return [*pinned, *records]


class HikvisionCameraClient:
    """HTTP/RTSP URL construction and ISAPI snapshot fetches."""

    def __init__(self, *, user: str, password: str, timeout_s: float = 5.0) -> None:
        self.user = user
        self.password = password
        self.timeout_s = timeout_s

    def snapshot_url(self, host: str, stream: str) -> str:
        channel = _channel_for_stream(stream)
        return f"http://{host}/ISAPI/Streaming/channels/{channel}/picture"

    def rtsp_url(self, host: str, stream: str = "main") -> str:
        channel = _channel_for_stream(stream)
        return f"rtsp://{self.user}:{self.password}@{host}:554/Streaming/Channels/{channel}"

    def fetch_snapshot(self, host: str, stream: str) -> bytes:
        if not host:
            raise CameraSnapshotError("camera host is not selected")
        response = requests.get(
            self.snapshot_url(host, stream),
            auth=HTTPDigestAuth(self.user, self.password),
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "jpeg" not in content_type.lower() and not response.content.startswith(b"\xff\xd8"):
            raise CameraSnapshotError(f"camera returned non-JPEG content: {content_type or 'unknown'}")
        return bytes(response.content)


class CameraSnapshotError(RuntimeError):
    """Raised when a snapshot cannot be fetched or decoded."""


def placeholder_jpeg(message: str, *, width: int = 960, height: int = 540) -> bytes:
    """Render a simple JPEG placeholder for unavailable cameras."""

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (24, 27, 33)
    cv2.rectangle(image, (0, 0), (width - 1, height - 1), (52, 60, 72), 2)
    cv2.putText(image, "Heimdall showcase", (32, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 233, 238), 2, cv2.LINE_AA)
    for index, line in enumerate(_wrap_message(message, max_chars=48)):
        cv2.putText(
            image,
            line,
            (32, 132 + 42 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (139, 149, 163),
            2,
            cv2.LINE_AA,
        )
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise CameraSnapshotError("could not encode placeholder JPEG")
    return encoded.tobytes()


def _wrap_message(message: str, *, max_chars: int) -> list[str]:
    words = message.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word[:max_chars]
    if current:
        lines.append(current)
    return lines or ["Camera unavailable"]


def _validate_camera_id(camera_id: str) -> None:
    if camera_id not in CAMERA_IDS:
        raise KeyError(camera_id)


def _channel_for_stream(stream: str) -> str:
    normalized = _stream_env(stream)
    return STREAM_CHANNELS[normalized]


def _stream_env(value: str) -> str:
    if value not in STREAM_CHANNELS:
        return "sub"
    return value


def _int_env(values: Mapping[str, str], name: str, default: int) -> int:
    raw = values.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _json_env(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}

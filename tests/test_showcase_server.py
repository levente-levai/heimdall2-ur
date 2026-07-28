from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from heimdall_vision.models import FakePlateReader, FakeVehicleDetector
from heimdall_vision.showcase.cameras import CameraRegistry, ShowcaseConfig, placeholder_jpeg
from heimdall_vision.showcase.inference import CameraInferenceService
from heimdall_vision.showcase.server import create_app


class _SnapshotClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.requests: list[tuple[str, str]] = []

    def fetch_snapshot(self, host: str, stream: str) -> bytes:
        self.requests.append((host, stream))
        if self.fail:
            raise RuntimeError("camera offline")
        return placeholder_jpeg(f"{host} {stream}", width=320, height=180)


def test_server_exposes_camera_config_and_selection(tmp_path: Path) -> None:
    config = ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41", poll_ms=1234)
    client = TestClient(create_app(config=config, camera_client=_SnapshotClient()))

    assert client.get("/").status_code == 200
    assert client.get("/api/config").json() == {
        "data_dir": str(tmp_path),
        "poll_ms": 1234,
        "infer_stream": "sub",
        "models_dir": "/models",
    }
    assert client.get("/api/cameras").json()[0]["host"] == "192.168.50.41"

    response = client.post(
        "/api/cameras/select",
        json={"camera_1_host": "192.168.50.42", "camera_2_host": "192.168.50.43"},
    )

    assert response.status_code == 200
    assert [record["host"] for record in response.json()] == ["192.168.50.42", "192.168.50.43"]


def test_ui_contains_hungarian_contract_elements(tmp_path: Path) -> None:
    client = TestClient(create_app(config=ShowcaseConfig(data_dir=tmp_path), camera_client=_SnapshotClient()))

    html = client.get("/").text

    assert 'id="save"' in html
    assert 'id="record-both"' in html
    assert 'data-cam="camera-1"' in html
    assert 'data-cam="camera-2"' in html
    assert "Mindkét kamera felvétele" in html
    assert "Magasság (z)" in html
    assert "Jelölések" in html


def test_raw_frame_fetches_isapi_snapshot(tmp_path: Path) -> None:
    snapshot_client = _SnapshotClient()
    config = ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41")
    client = TestClient(create_app(config=config, camera_client=snapshot_client))

    response = client.get("/api/cameras/camera-1/frame?annotate=0&stream=main")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert snapshot_client.requests == [("192.168.50.41", "main")]
    assert _decode_jpeg(response.content) is not None


def test_raw_frame_returns_placeholder_when_camera_is_unavailable(tmp_path: Path) -> None:
    config = ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41")
    client = TestClient(create_app(config=config, camera_client=_SnapshotClient(fail=True)))

    response = client.get("/api/cameras/camera-1/frame?annotate=0&stream=sub")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert _decode_jpeg(response.content) is not None


def test_annotated_frame_uses_inference_service(tmp_path: Path) -> None:
    config = ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41")
    inference = CameraInferenceService(detector=FakeVehicleDetector(), plate_reader=FakePlateReader(text="ABC-123"))
    client = TestClient(create_app(config=config, camera_client=_SnapshotClient(), inference_service=inference))

    response = client.get("/api/cameras/camera-1/frame?annotate=1&stream=sub")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert _decode_jpeg(response.content) is not None


def test_unknown_camera_returns_404(tmp_path: Path) -> None:
    client = TestClient(create_app(config=ShowcaseConfig(data_dir=tmp_path), registry=CameraRegistry(ShowcaseConfig())))

    assert client.get("/api/cameras/camera-9/frame").status_code == 404


def _decode_jpeg(content: bytes) -> np.ndarray | None:
    data = np.frombuffer(content, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

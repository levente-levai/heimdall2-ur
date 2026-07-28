import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from heimdall_vision.models import FakePlateReader, FakeVehicleDetector
from heimdall_vision.showcase.cameras import ShowcaseConfig
from heimdall_vision.showcase.inference import CameraInferenceService
from heimdall_vision.showcase.recording import RecordingManager
from heimdall_vision.showcase.server import create_app


def test_showcase_end_to_end_smoke_with_fakes(tmp_path: Path) -> None:
    recording = RecordingManager(popen_factory=_ProcessFactory(), clock=_Clock())
    app = create_app(
        config=ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41", cam2_host="192.168.50.42"),
        camera_client=_CameraClient(),
        inference_service=CameraInferenceService(detector=FakeVehicleDetector(), plate_reader=FakePlateReader()),
        recording_manager=recording,
    )
    client = TestClient(app)

    assert "Mindkét kamera felvétele" in client.get("/").text
    assert _is_jpeg(client.get("/api/cameras/camera-1/frame?annotate=0&stream=sub").content)
    assert _is_jpeg(client.get("/api/cameras/camera-1/frame?annotate=1&stream=sub").content)

    started = client.post(
        "/api/recording",
        json={"enabled": True, "experiment_dir": str(tmp_path / "captures"), "experiment_name": "Smoke trial"},
    ).json()
    stopped = client.post("/api/recording", json={"enabled": False}).json()

    assert started["camera-1"]["recording"] is True
    assert started["camera-1"]["pair_id"] == started["camera-2"]["pair_id"]
    assert started["camera-1"]["started_at"] != started["camera-2"]["started_at"]
    assert stopped["camera-1"]["status"] == "stopped"
    assert stopped["camera-2"]["status"] == "stopped"

    saved = client.post(
        "/api/experiment",
        json={
            "experiment_dir": str(tmp_path / "captures"),
            "experiment": {"name": "Smoke trial", "datetime": "2026-07-11T09:00", "description": "fake path"},
            "cameras": {
                "camera-1": {"position_m": [0, 0, 2.7], "direction_deg": {"alpha": 90, "beta": -20}},
                "camera-2": {"position_m": [4, 0, 2.7], "direction_deg": {"alpha": 90, "beta": -17}},
            },
        },
    ).json()
    document = json.loads(Path(saved["path"]).read_text(encoding="utf-8"))

    assert document["experiment"]["name_slug"] == "smoke_trial"
    assert document["cameras"]["camera-1"]["recordings"][0]["pair_id"] == started["camera-1"]["pair_id"]
    assert document["cameras"]["camera-2"]["recordings"][0]["pair_id"] == started["camera-1"]["pair_id"]
    assert document["cameras"]["camera-1"]["recordings"][0]["file"].endswith(".mp4")


def test_showcase_model_smoke_no_inference(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/showcase_model_smoke.py",
            "--no-inference",
            "--strict",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "PYTHONPATH": "src",
            "HEIMDALL_SHOWCASE_MODELS_DIR": str(tmp_path / "models"),
            "HEIMDALL_SHOWCASE_YOLO_MODEL": "/models/yolo11n.pt",
            "HEIMDALL_SHOWCASE_FASTALPR_OPTIONS_JSON": "{}",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["config"]["yolo_model"] == "/models/yolo11n.pt"
    assert payload["inference"]["attempted"] is False


class _CameraClient:
    def fetch_snapshot(self, host: str, stream: str) -> bytes:
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        image[:] = (30, 30, 30)
        cv2.putText(image, f"{host} {stream}", (16, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        ok, encoded = cv2.imencode(".jpg", image)
        assert ok
        return encoded.tobytes()

    def rtsp_url(self, host: str, stream: str = "main") -> str:
        return f"rtsp://admin:secret@{host}:554/{stream}"


class _Process:
    returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, _sig: object) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.returncode = -15


class _ProcessFactory:
    def __call__(self, _command: list[str]) -> _Process:
        return _Process()


class _Clock:
    def __init__(self) -> None:
        self.value = datetime(2026, 7, 11, 9, 0, 12, 482000, tzinfo=UTC)

    def __call__(self) -> datetime:
        value = self.value
        self.value = value + timedelta(milliseconds=1)
        return value


def _is_jpeg(content: bytes) -> bool:
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image is not None

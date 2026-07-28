import signal
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from heimdall_vision.showcase.cameras import ShowcaseConfig
from heimdall_vision.showcase.recording import RecordingManager, RecordingStart, slugify_experiment_name
from heimdall_vision.showcase.server import create_app


def test_start_creates_directory_and_uses_fragmented_mp4(tmp_path: Path) -> None:
    factory = _ProcessFactory()
    manager = RecordingManager(popen_factory=factory, clock=_Clock("2026-07-11T09:00:12.123Z"))
    experiment_dir = tmp_path / "new-experiment"

    record = manager.start(
        RecordingStart(
            camera_id="camera-1",
            rtsp_url="rtsp://camera-1/main",
            experiment_dir=experiment_dir,
            experiment_name="Kavezo proba",
        )
    )

    assert experiment_dir.exists()
    assert record.file == "kavezo_proba__camera-1__2026-07-11T090012123Z.mp4"
    movflags_index = factory.commands[0].index("-movflags")
    assert factory.commands[0][movflags_index + 1] == "+frag_keyframe+empty_moov"
    assert "+faststart" not in factory.commands[0]
    assert factory.commands[0][-1] == str(experiment_dir / record.file)


def test_record_both_uses_concurrent_spawn_shared_pair_id_and_measured_starts(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)
    factory = _ProcessFactory(barrier=barrier)
    manager = RecordingManager(popen_factory=factory, clock=_Clock("2026-07-11T09:00:12.482Z"))

    status = manager.start_many(
        [
            RecordingStart("camera-1", "rtsp://camera-1/main", tmp_path, "Gate trial"),
            RecordingStart("camera-2", "rtsp://camera-2/main", tmp_path, "Gate trial"),
        ]
    )

    assert status["camera-1"]["pair_id"] == "2026-07-11T090012482Z"
    assert status["camera-2"]["pair_id"] == "2026-07-11T090012482Z"
    assert status["camera-1"]["started_at"] != status["camera-2"]["started_at"]
    assert len(factory.commands) == 2
    assert barrier.n_waiting == 0


def test_status_marks_unexpected_process_exit_as_failed(tmp_path: Path) -> None:
    factory = _ProcessFactory()
    manager = RecordingManager(popen_factory=factory, clock=_Clock("2026-07-11T09:00:12.100Z"))
    manager.start(RecordingStart("camera-1", "rtsp://camera-1/main", tmp_path, "Gate trial"))
    factory.processes[0].returncode = 255

    status = manager.status()

    assert status["camera-1"]["recording"] is False
    assert status["camera-1"]["status"] == "failed"
    assert status["camera-1"]["stopped_at"] == "2026-07-11T09:00:12.102Z"
    assert manager.history("camera-1")[0].status == "failed"


def test_stop_marks_capture_stopped(tmp_path: Path) -> None:
    factory = _ProcessFactory()
    manager = RecordingManager(popen_factory=factory, clock=_Clock("2026-07-11T09:00:12.100Z"))
    manager.start(RecordingStart("camera-1", "rtsp://camera-1/main", tmp_path, "Gate trial"))

    record = manager.stop("camera-1")

    assert record is not None
    assert record.status == "stopped"
    assert factory.processes[0].signals == [signal.SIGINT]
    assert manager.status()["camera-1"]["recording"] is False


def test_recording_endpoints_start_both_and_stop_both(tmp_path: Path) -> None:
    factory = _ProcessFactory()
    manager = RecordingManager(popen_factory=factory, clock=_Clock("2026-07-11T09:00:12.200Z"))
    app = create_app(
        config=ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41", cam2_host="192.168.50.42"),
        camera_client=_RtspClient(),
        recording_manager=manager,
    )
    client = TestClient(app)

    started = client.post(
        "/api/recording",
        json={"enabled": True, "experiment_dir": str(tmp_path / "captures"), "experiment_name": "Gate trial"},
    ).json()
    stopped = client.post("/api/recording", json={"enabled": False}).json()

    assert started["camera-1"]["recording"] is True
    assert started["camera-2"]["recording"] is True
    assert started["camera-1"]["pair_id"] == started["camera-2"]["pair_id"]
    assert stopped["camera-1"]["status"] == "stopped"
    assert stopped["camera-2"]["status"] == "stopped"


def test_slugify_experiment_name_documents_solo_pair_id_semantics() -> None:
    assert slugify_experiment_name("Kavezo -- kapu #1") == "kavezo_kapu_1"
    assert slugify_experiment_name("!!!") == "experiment"


class _Clock:
    def __init__(self, start: str) -> None:
        self._current = _parse_utc(start)
        self._lock = threading.Lock()

    def __call__(self) -> datetime:
        with self._lock:
            value = self._current
            self._current = value + timedelta(milliseconds=1)
            return value


class _Process:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.signals: list[signal.Signals] = []

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, sig: signal.Signals) -> None:
        self.signals.append(sig)

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15


class _ProcessFactory:
    def __init__(self, *, barrier: threading.Barrier | None = None) -> None:
        self.barrier = barrier
        self.commands: list[list[str]] = []
        self.processes: list[_Process] = []
        self._lock = threading.Lock()

    def __call__(self, command: list[str]) -> _Process:
        if self.barrier is not None:
            self.barrier.wait(timeout=2)
        process = _Process()
        with self._lock:
            self.commands.append(command)
            self.processes.append(process)
        return process


class _RtspClient:
    def rtsp_url(self, host: str, stream: str = "main") -> str:
        return f"rtsp://admin:secret@{host}:554/{stream}"


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)

"""RTSP recording lifecycle for the showcase server."""

from __future__ import annotations

import re
import signal
import subprocess
import threading
import unicodedata
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

CAMERA_IDS = ("camera-1", "camera-2")
CaptureStatus = Literal["recording", "stopped", "failed"]


class RecordingProcess(Protocol):
    """Subset of subprocess.Popen used by the recording manager."""

    def poll(self) -> int | None: ...

    def send_signal(self, sig: signal.Signals) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...


@dataclass(slots=True)
class CaptureRecord:
    """One attempted camera recording."""

    camera_id: str
    file: str
    path: Path
    pair_id: str
    started_at: datetime
    stopped_at: datetime | None = None
    status: CaptureStatus = "recording"
    returncode: int | None = None

    def to_api_record(self) -> dict[str, object]:
        return {
            "recording": self.status == "recording",
            "status": self.status,
            "file": self.file,
            "pair_id": self.pair_id,
            "started_at": format_utc_timestamp(self.started_at),
            "stopped_at": format_utc_timestamp(self.stopped_at) if self.stopped_at else None,
            "returncode": self.returncode,
        }

    def to_metadata_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "file": self.file,
            "pair_id": self.pair_id,
            "started_at": format_utc_timestamp(self.started_at),
        }
        if self.stopped_at is not None:
            record["stopped_at"] = format_utc_timestamp(self.stopped_at)
        if self.status == "failed":
            record["status"] = "failed"
        return record


@dataclass(slots=True)
class ActiveCapture:
    """Running process plus its capture record."""

    record: CaptureRecord
    process: RecordingProcess
    stop_requested: bool = False


@dataclass(frozen=True, slots=True)
class RecordingStart:
    """Inputs needed to start one capture."""

    camera_id: str
    rtsp_url: str
    experiment_dir: Path
    experiment_name: str


class RecordingManager:
    """Own ffmpeg subprocesses and session-level capture history."""

    def __init__(
        self,
        *,
        popen_factory: Callable[[list[str]], RecordingProcess] | None = None,
        clock: Callable[[], datetime] | None = None,
        stop_timeout_s: float = 10.0,
    ) -> None:
        self._popen_factory = popen_factory or _popen
        self._clock = clock or _utc_now
        self._stop_timeout_s = stop_timeout_s
        self._active: dict[str, ActiveCapture] = {}
        self._history: dict[str, list[CaptureRecord]] = {camera_id: [] for camera_id in CAMERA_IDS}
        self._lock = threading.RLock()

    def start(self, start: RecordingStart, *, pair_id: str | None = None) -> CaptureRecord:
        """Start one camera recording."""

        with self._lock:
            self.refresh_liveness()
            active = self._active.get(start.camera_id)
            if active is not None:
                return active.record
            capture_pair_id = pair_id or format_pair_id(self._clock())
            return self._start_locked(start, pair_id=capture_pair_id)

    def start_many(self, starts: Iterable[RecordingStart]) -> dict[str, dict[str, object]]:
        """Start multiple recordings with one pair id and concurrent process spawns."""

        start_list = list(starts)
        if not start_list:
            return self.status()
        pair_id = format_pair_id(self._clock())
        with self._lock:
            self.refresh_liveness()
            pending = [start for start in start_list if start.camera_id not in self._active]
        with ThreadPoolExecutor(max_workers=max(1, len(pending))) as pool:
            futures = [pool.submit(self._spawn_capture, start, pair_id=pair_id) for start in pending]
            for future in futures:
                record, process = future.result()
                with self._lock:
                    self._active[record.camera_id] = ActiveCapture(record=record, process=process)
                    self._history.setdefault(record.camera_id, []).append(record)
        return self.status()

    def stop(self, camera_id: str) -> CaptureRecord | None:
        """Stop one active recording."""

        with self._lock:
            self.refresh_liveness()
            active = self._active.get(camera_id)
            if active is None:
                return self._last_record(camera_id)
            active.stop_requested = True
            active.process.send_signal(signal.SIGINT)
        try:
            returncode = active.process.wait(timeout=self._stop_timeout_s)
        except subprocess.TimeoutExpired:
            active.process.terminate()
            returncode = active.process.wait(timeout=self._stop_timeout_s)
        with self._lock:
            active.record.returncode = returncode
            active.record.stopped_at = self._clock()
            active.record.status = "stopped"
            self._active.pop(camera_id, None)
            return active.record

    def stop_many(self, camera_ids: Iterable[str] = CAMERA_IDS) -> dict[str, dict[str, object]]:
        for camera_id in camera_ids:
            self.stop(camera_id)
        return self.status()

    def status(self) -> dict[str, dict[str, object]]:
        with self._lock:
            self.refresh_liveness()
            return {camera_id: self._status_for(camera_id) for camera_id in CAMERA_IDS}

    def history(self, camera_id: str) -> list[CaptureRecord]:
        with self._lock:
            self.refresh_liveness()
            return list(self._history.get(camera_id, []))

    def all_history(self) -> dict[str, list[CaptureRecord]]:
        with self._lock:
            self.refresh_liveness()
            return {camera_id: list(records) for camera_id, records in self._history.items()}

    def refresh_liveness(self) -> None:
        for camera_id, active in list(self._active.items()):
            returncode = active.process.poll()
            if returncode is None:
                continue
            active.record.returncode = returncode
            active.record.stopped_at = self._clock()
            active.record.status = "stopped" if active.stop_requested else "failed"
            self._active.pop(camera_id, None)

    def _start_locked(self, start: RecordingStart, *, pair_id: str) -> CaptureRecord:
        record, process = self._spawn_capture(start, pair_id=pair_id)
        self._active[start.camera_id] = ActiveCapture(record=record, process=process)
        self._history.setdefault(start.camera_id, []).append(record)
        return record

    def _spawn_capture(self, start: RecordingStart, *, pair_id: str) -> tuple[CaptureRecord, RecordingProcess]:
        start.experiment_dir.mkdir(parents=True, exist_ok=True)
        name_slug = slugify_experiment_name(start.experiment_name)
        file_name = f"{name_slug}__{start.camera_id}__{pair_id}.mp4"
        path = start.experiment_dir / file_name
        process = self._popen_factory(ffmpeg_command(start.rtsp_url, path))
        record = CaptureRecord(
            camera_id=start.camera_id,
            file=file_name,
            path=path,
            pair_id=pair_id,
            started_at=self._clock(),
        )
        return record, process

    def _status_for(self, camera_id: str) -> dict[str, object]:
        active = self._active.get(camera_id)
        if active is not None:
            return active.record.to_api_record()
        last = self._last_record(camera_id)
        if last is not None:
            return last.to_api_record()
        return {
            "recording": False,
            "status": "idle",
            "file": None,
            "pair_id": None,
            "started_at": None,
            "stopped_at": None,
            "returncode": None,
        }

    def _last_record(self, camera_id: str) -> CaptureRecord | None:
        records = self._history.get(camera_id, [])
        return records[-1] if records else None


def ffmpeg_command(rtsp_url: str, path: Path) -> list[str]:
    return [
        "ffmpeg",
        "-rtsp_transport",
        "tcp",
        "-i",
        rtsp_url,
        "-c",
        "copy",
        "-f",
        "mp4",
        "-movflags",
        "+frag_keyframe+empty_moov",
        str(path),
    ]


def slugify_experiment_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "experiment"


def format_pair_id(value: datetime) -> str:
    utc = _as_utc(value)
    return utc.strftime("%Y-%m-%dT%H%M%S") + f"{utc.microsecond // 1000:03d}Z"


def format_utc_timestamp(value: datetime) -> str:
    utc = _as_utc(value)
    return utc.strftime("%Y-%m-%dT%H:%M:%S") + f".{utc.microsecond // 1000:03d}Z"


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _popen(command: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

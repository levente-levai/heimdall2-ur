"""Run metrics for the foundation harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

from heimdall_vision.pipeline import FrameContext


@dataclass(slots=True)
class RunMetrics:
    """Accumulates frame count, fps, and per-stage latency."""

    frame_count: int = 0
    stage_latencies_ms: dict[str, list[float]] = field(default_factory=dict)
    started_at: float | None = None
    finished_at: float | None = None

    def start(self) -> None:
        self.started_at = perf_counter()
        self.finished_at = None

    def record(self, context: FrameContext) -> None:
        self.frame_count += 1
        for stage_name, latency_ms in context.stage_latencies_ms.items():
            self.stage_latencies_ms.setdefault(stage_name, []).append(latency_ms)

    def finish(self) -> None:
        self.finished_at = perf_counter()

    @property
    def duration_s(self) -> float:
        if self.started_at is None:
            return 0.0
        ended = self.finished_at if self.finished_at is not None else perf_counter()
        return max(0.0, ended - self.started_at)

    @property
    def fps(self) -> float:
        duration = self.duration_s
        return self.frame_count / duration if duration > 0 else 0.0

    def stage_means_ms(self) -> dict[str, float]:
        return {
            stage_name: sum(values) / len(values)
            for stage_name, values in self.stage_latencies_ms.items()
            if values
        }

    def to_record(self) -> dict[str, object]:
        return {
            "frame_count": self.frame_count,
            "duration_s": self.duration_s,
            "fps": self.fps,
            "stage_mean_ms": self.stage_means_ms(),
        }


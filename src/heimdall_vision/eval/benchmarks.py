"""Primitive operation micro-benchmarks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np


@dataclass(slots=True)
class BenchmarkResult:
    name: str
    iterations: int
    total_s: float
    ops_per_s: float
    mean_ms: float
    metadata: dict[str, object]

    def to_record(self) -> dict[str, object]:
        return {
            "name": self.name,
            "iterations": self.iterations,
            "total_s": self.total_s,
            "ops_per_s": self.ops_per_s,
            "mean_ms": self.mean_ms,
            "metadata": self.metadata,
        }


def run_primitive_benchmarks(
    *,
    iterations: int,
    decode_target: str | int | None = None,
    width: int = 1280,
    height: int = 720,
) -> list[BenchmarkResult]:
    """Run small GB10 tripwire benchmarks for primitive OpenCV/NumPy paths."""

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 1] = 120
    mask = np.zeros((height, width), dtype=bool)
    mask[height // 4 : height // 2, width // 4 : width // 2] = True
    color = np.asarray((255, 80, 80), dtype=np.float32)
    alpha = np.float32(0.35)

    def mask_alpha_overlay() -> None:
        rendered = image.copy()
        pixels = rendered[mask].astype(np.float32)
        rendered[mask] = ((1.0 - alpha) * pixels + alpha * color).astype(np.uint8)

    def resize() -> None:
        cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_LINEAR)

    def cvt_color() -> None:
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = [
        _time_operation("mask_alpha_overlay", iterations, mask_alpha_overlay, {"width": width, "height": height}),
        _time_operation("resize", iterations, resize, {"width": width, "height": height}),
        _time_operation("cvtColor", iterations, cvt_color, {"width": width, "height": height}),
    ]
    results.append(_benchmark_decode(iterations=iterations, decode_target=decode_target, width=width, height=height))
    return results


def _time_operation(
    name: str,
    iterations: int,
    operation: Callable[[], None],
    metadata: dict[str, object],
) -> BenchmarkResult:
    started = perf_counter()
    for _ in range(iterations):
        operation()
    total_s = perf_counter() - started
    ops_per_s = iterations / total_s if total_s > 0 else 0.0
    return BenchmarkResult(
        name=name,
        iterations=iterations,
        total_s=total_s,
        ops_per_s=ops_per_s,
        mean_ms=(total_s / iterations) * 1000.0 if iterations > 0 else 0.0,
        metadata=metadata,
    )


def _benchmark_decode(
    *,
    iterations: int,
    decode_target: str | int | None,
    width: int,
    height: int,
) -> BenchmarkResult:
    if decode_target is not None:
        requested_source = str(decode_target)
        try:
            return _decode_capture(
                decode_target,
                iterations,
                {
                    "source": requested_source,
                    "requested_source": requested_source,
                    "fallback": False,
                },
            )
        except RuntimeError as exc:
            return _benchmark_synthetic_decode(
                iterations=iterations,
                width=width,
                height=height,
                requested_source=requested_source,
                fallback_reason=str(exc),
            )

    return _benchmark_synthetic_decode(
        iterations=iterations,
        width=width,
        height=height,
        requested_source=None,
        fallback_reason=None,
    )


def _benchmark_synthetic_decode(
    *,
    iterations: int,
    width: int,
    height: int,
    requested_source: str | None,
    fallback_reason: str | None,
) -> BenchmarkResult:
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "decode-smoke.mp4"
        video_writer_fourcc = getattr(cv2, "VideoWriter_fourcc")
        writer = cv2.VideoWriter(str(path), video_writer_fourcc(*"mp4v"), 30.0, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Could not create synthetic decode benchmark video")
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for index in range(iterations):
            frame[:, :, 0] = index % 255
            writer.write(frame)
        writer.release()
        metadata: dict[str, object] = {
            "source": "synthetic",
            "requested_source": requested_source,
            "fallback": requested_source is not None,
            "width": width,
            "height": height,
        }
        if fallback_reason is not None:
            metadata["fallback_reason"] = fallback_reason
        return _decode_capture(str(path), iterations, metadata)


def _decode_capture(target: str | int, iterations: int, metadata: dict[str, object]) -> BenchmarkResult:
    capture = cv2.VideoCapture(target)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open decode benchmark source: {target}")
    count = 0
    started = perf_counter()
    try:
        while count < iterations:
            ok, _frame = capture.read()
            if not ok:
                break
            count += 1
    finally:
        capture.release()
    if count == 0:
        raise RuntimeError(f"Decode benchmark source produced no frames: {target}")
    total_s = perf_counter() - started
    ops_per_s = count / total_s if total_s > 0 else 0.0
    return BenchmarkResult(
        name="decode_fps",
        iterations=count,
        total_s=total_s,
        ops_per_s=ops_per_s,
        mean_ms=(total_s / count) * 1000.0 if count > 0 else 0.0,
        metadata=metadata,
    )

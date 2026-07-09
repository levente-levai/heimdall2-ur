#!/usr/bin/env python3
"""Run aggregate-only Spike 2 Phase 1 evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from heimdall_vision.cli import _build_plate_reader, _build_vehicle_detector
from heimdall_vision.config import load_config
from heimdall_vision.eval import OcrBenchmarkResult, evaluate_spike2_phase1, load_dataset, write_spike2_phase1_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Spike 2 Phase 1 aggregate evaluation.")
    parser.add_argument("--config", "-c", type=Path, default=Path("config/gate-phase1.yaml"))
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if config.dataset is None:
        raise ValueError("Phase 1 evaluation requires a dataset config")
    dataset = load_dataset(config.dataset)
    detector = _build_vehicle_detector(config)
    primary_reader = _build_plate_reader(config)
    evaluation = evaluate_spike2_phase1(
        samples=dataset.load(),
        detector=detector,
        primary_reader=primary_reader,
        alternative_reader=None,
        dataset_kind=config.dataset.kind,
    )
    evaluation.alternative_ocr = _alternative_ocr_status()
    report_path = args.report or config.eval.report_path or Path("reports/spike-2-phase1-report.md")
    write_spike2_phase1_report(report_path, evaluation)
    print(f"report: {report_path}")
    print(f"samples: {evaluation.sample_count}")
    print(f"primary_ocr.status: {evaluation.primary_ocr.status}")
    print(f"detection_rate: {evaluation.detection_sanity.sample_detection_rate:.2%}")
    return 0


def _alternative_ocr_status() -> OcrBenchmarkResult:
    try:
        import paddleocr  # noqa: F401
    except Exception as exc:
        return OcrBenchmarkResult(status="unavailable", error=f"PaddleOCR unavailable: {type(exc).__name__}: {exc}")
    try:
        import paddle  # noqa: F401
    except Exception as exc:
        return OcrBenchmarkResult(
            status="unavailable",
            error=f"PaddleOCR installed, but PaddlePaddle runtime is unavailable: {type(exc).__name__}: {exc}",
        )
    return OcrBenchmarkResult(
        status="available_not_benchmarked",
        error="PaddleOCR runtime present; wrapper hook not implemented.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

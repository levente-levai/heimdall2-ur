"""Spike 2 Phase 1 aggregate evaluation helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from heimdall_vision.eval.datasets import DatasetSample
from heimdall_vision.eval.plate_text import PlateTextEvaluation, compare_plate_text
from heimdall_vision.models import ModelLoadError, PlateReader, VehicleDetector


@dataclass(slots=True)
class DetectionSanity:
    """Aggregate vehicle-detection sanity counts."""

    sample_count: int = 0
    samples_with_vehicle_detection: int = 0
    total_vehicle_detections: int = 0
    errors: int = 0

    @property
    def sample_detection_rate(self) -> float:
        return self.samples_with_vehicle_detection / self.sample_count if self.sample_count else 0.0

    def to_record(self) -> dict[str, int | float]:
        return {
            "sample_count": self.sample_count,
            "samples_with_vehicle_detection": self.samples_with_vehicle_detection,
            "total_vehicle_detections": self.total_vehicle_detections,
            "sample_detection_rate": self.sample_detection_rate,
            "errors": self.errors,
        }


@dataclass(slots=True)
class OcrBenchmarkResult:
    """Aggregate OCR benchmark result."""

    status: str
    metrics: PlateTextEvaluation = field(default_factory=PlateTextEvaluation)
    error: str | None = None

    def to_record(self) -> dict[str, object]:
        return {
            "status": self.status,
            "metrics": self.metrics.to_record(),
            "error": self.error,
        }


@dataclass(slots=True)
class Spike2Phase1Evaluation:
    """Aggregate-only Spike 2 Phase 1 evaluation result."""

    dataset_kind: str
    sample_count: int
    primary_ocr: OcrBenchmarkResult
    detection_sanity: DetectionSanity
    alternative_ocr: OcrBenchmarkResult | None = None
    notes: list[str] = field(default_factory=list)

    def to_record(self) -> dict[str, object]:
        return {
            "dataset_kind": self.dataset_kind,
            "sample_count": self.sample_count,
            "primary_ocr": self.primary_ocr.to_record(),
            "detection_sanity": self.detection_sanity.to_record(),
            "alternative_ocr": self.alternative_ocr.to_record() if self.alternative_ocr else None,
            "notes": self.notes,
        }


def evaluate_spike2_phase1(
    *,
    samples: list[DatasetSample],
    detector: VehicleDetector,
    primary_reader: PlateReader,
    alternative_reader: PlateReader | None = None,
    dataset_kind: str = "unidata",
) -> Spike2Phase1Evaluation:
    """Evaluate current Phase 1 data as aggregate metrics only."""

    detection_sanity = DetectionSanity(sample_count=len(samples))
    primary_ocr = _evaluate_ocr(
        samples=samples,
        reader=primary_reader,
        detector=detector,
        detection_sanity=detection_sanity,
    )
    alternative_ocr = None
    if alternative_reader is not None:
        alternative_ocr = _evaluate_ocr(samples=samples, reader=alternative_reader, detector=detector)
    else:
        alternative_ocr = OcrBenchmarkResult(status="not_configured")
    return Spike2Phase1Evaluation(
        dataset_kind=dataset_kind,
        sample_count=len(samples),
        primary_ocr=primary_ocr,
        detection_sanity=detection_sanity,
        alternative_ocr=alternative_ocr,
        notes=[
            "Unidata is a watermarked, string-level still-image seed set; metrics are a coverage sanity check.",
            "Size accuracy and live-FPS acceptance are deferred to Phase 2 calibrated gate footage.",
        ],
    )


def write_spike2_phase1_report(path: str | Path, evaluation: Spike2Phase1Evaluation) -> Path:
    """Write aggregate-only Markdown and JSON companion reports."""

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_spike2_phase1_markdown(evaluation), encoding="utf-8")
    report_path.with_suffix(".json").write_text(
        json.dumps(evaluation.to_record(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report_path


def render_spike2_phase1_markdown(evaluation: Spike2Phase1Evaluation) -> str:
    primary = evaluation.primary_ocr.metrics.to_record()
    alternative = evaluation.alternative_ocr.to_record() if evaluation.alternative_ocr else {"status": "not_configured"}
    lines = [
        "# Spike 2 Phase 1 Evaluation",
        "",
        "## Dataset",
        "",
        f"- Dataset: `{evaluation.dataset_kind}`",
        f"- Samples: `{evaluation.sample_count}`",
        "- Current data role: coverage sanity check, not final acceptance.",
        "",
        "## Primary OCR",
        "",
        f"- Status: `{evaluation.primary_ocr.status}`",
        _metrics_bullets(primary),
        "",
        "## Detection Sanity",
        "",
    ]
    detection = evaluation.detection_sanity.to_record()
    lines.extend(
        [
            "- Samples with vehicle detections: "
            f"`{detection['samples_with_vehicle_detection']}` / `{detection['sample_count']}`",
            f"- Total vehicle detections: `{detection['total_vehicle_detections']}`",
            f"- Detection rate: `{detection['sample_detection_rate']:.2%}`",
            f"- Errors: `{detection['errors']}`",
            "",
            "## Alternative OCR",
            "",
            f"- Status: `{alternative['status']}`",
        ]
    )
    alternative_metrics = alternative.get("metrics")
    if isinstance(alternative_metrics, dict):
        lines.append(_metrics_bullets(alternative_metrics))
    if alternative.get("error"):
        lines.append(f"- Error: `{alternative['error']}`")
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in evaluation.notes)
    lines.append("")
    return "\n".join(lines)


def _metrics_bullets(metrics: dict[str, Any]) -> str:
    overall = metrics["overall"]
    lines = [
        f"- Lax accuracy: `{overall['lax_accuracy']:.2%}` (`{overall['lax_matches']}` / `{overall['count']}`)",
        f"- Strict accuracy: `{overall['strict_accuracy']:.2%}` (`{overall['strict_matches']}` / `{overall['count']}`)",
        f"- Mean CER: `{overall['mean_cer']:.4f}`",
        "- Per-family:",
    ]
    for family, bucket in metrics["by_family"].items():
        lines.append(
            f"  - `{family}`: lax `{bucket['lax_accuracy']:.2%}`, "
            f"strict `{bucket['strict_accuracy']:.2%}`, CER `{bucket['mean_cer']:.4f}`, n=`{bucket['count']}`"
        )
    return "\n".join(lines)


def _evaluate_ocr(
    *,
    samples: list[DatasetSample],
    reader: PlateReader,
    detector: VehicleDetector,
    detection_sanity: DetectionSanity | None = None,
) -> OcrBenchmarkResult:
    metrics = PlateTextEvaluation()
    try:
        for sample in samples:
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                if detection_sanity is not None:
                    detection_sanity.errors += 1
                continue
            vehicles = detector.detect(image)
            if detection_sanity is not None:
                detection_sanity.total_vehicle_detections += len(vehicles)
                detection_sanity.samples_with_vehicle_detection += int(bool(vehicles))
            reads = reader.read(image, vehicles)
            predicted = max(reads, key=lambda read: read.confidence).text if reads else None
            if sample.plate_text:
                metrics.add(compare_plate_text(predicted, sample.plate_text))
    except ModelLoadError as exc:
        return OcrBenchmarkResult(status="unavailable", metrics=metrics, error=str(exc))
    except Exception as exc:  # pragma: no cover - defensive runtime reporting
        return OcrBenchmarkResult(status="error", metrics=metrics, error=f"{type(exc).__name__}: {exc}")
    return OcrBenchmarkResult(status="completed", metrics=metrics)

"""Evaluation, metrics, reports, and dataset adapters."""

from heimdall_vision.eval.benchmarks import BenchmarkResult, run_primitive_benchmarks
from heimdall_vision.eval.datasets import (
    DatasetAdapter,
    DatasetSample,
    RodoSolAlprDatasetAdapter,
    UFPRAlprDatasetAdapter,
    UnidataAlprDatasetAdapter,
    load_dataset,
)
from heimdall_vision.eval.metrics import RunMetrics
from heimdall_vision.eval.plate_text import (
    PlateTextComparison,
    PlateTextEvaluation,
    PlateTextMetricBucket,
    character_error_rate,
    classify_plate_family,
    compare_plate_text,
    evaluate_plate_text_pairs,
    lax_normalize_plate_text,
    strict_canonical_plate_text,
)
from heimdall_vision.eval.report import render_markdown_report, write_report
from heimdall_vision.eval.spike2_phase1 import (
    DetectionSanity,
    OcrBenchmarkResult,
    Spike2Phase1Evaluation,
    evaluate_spike2_phase1,
    render_spike2_phase1_markdown,
    write_spike2_phase1_report,
)

__all__ = [
    "BenchmarkResult",
    "DatasetAdapter",
    "DatasetSample",
    "DetectionSanity",
    "OcrBenchmarkResult",
    "PlateTextComparison",
    "PlateTextEvaluation",
    "PlateTextMetricBucket",
    "RodoSolAlprDatasetAdapter",
    "RunMetrics",
    "UFPRAlprDatasetAdapter",
    "UnidataAlprDatasetAdapter",
    "character_error_rate",
    "classify_plate_family",
    "compare_plate_text",
    "evaluate_plate_text_pairs",
    "evaluate_spike2_phase1",
    "lax_normalize_plate_text",
    "load_dataset",
    "render_markdown_report",
    "render_spike2_phase1_markdown",
    "run_primitive_benchmarks",
    "Spike2Phase1Evaluation",
    "strict_canonical_plate_text",
    "write_spike2_phase1_report",
    "write_report",
]

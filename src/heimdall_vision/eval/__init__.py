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

__all__ = [
    "BenchmarkResult",
    "DatasetAdapter",
    "DatasetSample",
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
    "lax_normalize_plate_text",
    "load_dataset",
    "render_markdown_report",
    "run_primitive_benchmarks",
    "strict_canonical_plate_text",
    "write_report",
]

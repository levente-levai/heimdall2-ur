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
from heimdall_vision.eval.report import render_markdown_report, write_report

__all__ = [
    "BenchmarkResult",
    "DatasetAdapter",
    "DatasetSample",
    "RodoSolAlprDatasetAdapter",
    "RunMetrics",
    "UFPRAlprDatasetAdapter",
    "UnidataAlprDatasetAdapter",
    "load_dataset",
    "render_markdown_report",
    "run_primitive_benchmarks",
    "write_report",
]

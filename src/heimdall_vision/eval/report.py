"""Run report writers."""

from __future__ import annotations

from html import escape
from pathlib import Path

from heimdall_vision.config import RunConfig
from heimdall_vision.eval.benchmarks import BenchmarkResult
from heimdall_vision.eval.metrics import RunMetrics


def write_report(
    *,
    path: str | Path,
    config: RunConfig,
    metrics: RunMetrics,
    benchmarks: list[BenchmarkResult] | None = None,
    notes: list[str] | None = None,
) -> Path:
    """Write Markdown report and a simple HTML companion."""

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown_report(config=config, metrics=metrics, benchmarks=benchmarks or [], notes=notes or [])
    report_path.write_text(markdown, encoding="utf-8")

    html_path = report_path.with_suffix(".html")
    html_path.write_text(_render_html(markdown), encoding="utf-8")
    return report_path


def render_markdown_report(
    *,
    config: RunConfig,
    metrics: RunMetrics,
    benchmarks: list[BenchmarkResult],
    notes: list[str],
) -> str:
    lines = [
        f"# {config.name} Report",
        "",
        "## Run",
        "",
        f"- Input: `{config.input.kind}` / `{config.input.location}`",
        f"- Device: `{config.device.type}`",
        f"- Frames processed: `{metrics.frame_count}`",
        f"- Duration: `{metrics.duration_s:.3f}s`",
        f"- FPS: `{metrics.fps:.2f}`",
        "",
        "## Stage Latency",
        "",
        "| Stage | Mean ms |",
        "|---|---:|",
    ]
    stage_means = metrics.stage_means_ms()
    if stage_means:
        for stage_name, mean_ms in stage_means.items():
            lines.append(f"| `{stage_name}` | {mean_ms:.3f} |")
    else:
        lines.append("| _none_ | 0.000 |")

    lines.extend(
        [
            "",
            "## Primitive Benchmarks",
            "",
            "| Operation | Iterations | Ops/s | Mean ms | Notes |",
            "|---|---:|---:|---:|---|",
        ]
    )
    if benchmarks:
        for benchmark in benchmarks:
            metadata = ", ".join(f"{key}={value}" for key, value in benchmark.metadata.items())
            lines.append(
                f"| `{benchmark.name}` | {benchmark.iterations} | {benchmark.ops_per_s:.2f} | "
                f"{benchmark.mean_ms:.3f} | {metadata} |"
            )
    else:
        lines.append("| _not run_ | 0 | 0.00 | 0.000 | disabled |")

    lines.extend(["", "## Notes", ""])
    if notes:
        for note in notes:
            lines.append(f"- {note}")
    else:
        lines.append("- No additional notes.")
    lines.append("")
    return "\n".join(lines)


def _render_html(markdown: str) -> str:
    return "\n".join(
        [
            "<!doctype html>",
            "<html lang=\"en\">",
            "<head><meta charset=\"utf-8\"><title>Heimdall Vision Report</title></head>",
            "<body>",
            "<pre>",
            escape(markdown),
            "</pre>",
            "</body>",
            "</html>",
        ]
    )

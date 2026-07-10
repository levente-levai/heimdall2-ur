"""Run the Spike 3 controlled mock-scene acceptance flow."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from heimdall_vision.world.mock_scene import render_mock_scene_report, run_mock_scene_acceptance


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Spike 3 world-model mock-scene acceptance.")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/spike-3-world-model-report.md"),
        help="Markdown report path to write.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with TemporaryDirectory(prefix="heimdall-spike3-lut-") as work_dir:
        result = run_mock_scene_acceptance(work_dir)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(render_mock_scene_report(result), encoding="utf-8")
    print(f"wrote report: {args.report_path}")
    print(f"max_reprojection_error_px: {result.max_reprojection_error_px:.8f}")
    print(f"max_roundtrip_error_m: {result.max_roundtrip_error_m:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

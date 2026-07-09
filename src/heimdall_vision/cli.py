"""Command line entrypoint for the foundation harness."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from heimdall_vision.config import RunConfig, build_media_source, load_config
from heimdall_vision.output import OutputManager
from heimdall_vision.pipeline import FrameContext, PassThroughStage, Pipeline


@dataclass(slots=True)
class RunSummary:
    """Small CLI summary before the richer eval harness is attached."""

    run_name: str
    input_kind: str
    device: str
    frames_processed: int = 0
    stage_latencies_ms: dict[str, list[float]] = field(default_factory=dict)

    def record(self, context: FrameContext) -> None:
        self.frames_processed += 1
        for stage_name, latency_ms in context.stage_latencies_ms.items():
            self.stage_latencies_ms.setdefault(stage_name, []).append(latency_ms)

    def stage_means_ms(self) -> dict[str, float]:
        return {
            stage_name: sum(values) / len(values)
            for stage_name, values in self.stage_latencies_ms.items()
            if values
        }


def run_pass_through(config: RunConfig) -> RunSummary:
    """Run the configured source through the validation pipeline."""

    source = build_media_source(config.input)
    pipeline = Pipeline(stages=[PassThroughStage()])
    summary = RunSummary(
        run_name=config.name,
        input_kind=config.input.kind,
        device=config.device.type,
    )

    with OutputManager(
        jsonl_path=config.output.jsonl_path,
        annotated_dir=config.output.annotated_dir,
        video_path=config.output.video_path,
        display=config.output.display,
    ) as outputs:
        for frame in source:
            context = pipeline.run_frame(FrameContext(frame=frame))
            outputs.write(context)
            summary.record(context)

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Heimdall vision foundation harness.")
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        required=True,
        help="Path to a YAML run configuration.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    summary = run_pass_through(config)

    print(f"run: {summary.run_name}")
    print(f"input: {summary.input_kind}")
    print(f"device: {summary.device}")
    print(f"frames_processed: {summary.frames_processed}")
    for stage_name, mean_ms in summary.stage_means_ms().items():
        print(f"stage_mean_ms.{stage_name}: {mean_ms:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

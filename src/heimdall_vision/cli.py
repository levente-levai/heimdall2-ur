"""Command line entrypoint for the foundation harness."""

from __future__ import annotations

import argparse
from pathlib import Path

from heimdall_vision.config import RunConfig, build_media_source, load_config
from heimdall_vision.eval import RunMetrics, load_dataset, run_primitive_benchmarks, write_report
from heimdall_vision.gate import (
    GateAccessPolicy,
    GateAccessStage,
    GateEventAggregator,
    GateSizeEstimator,
    GateSizeStage,
    NoOpPlateReader,
    NoOpVehicleDetector,
    PlateReaderStage,
    VehicleDetectionStage,
)
from heimdall_vision.models import FakePlateReader, FakeVehicleDetector, FastAlprPlateReader, UltralyticsVehicleDetector
from heimdall_vision.output import OutputManager
from heimdall_vision.pipeline import FrameContext, PassThroughStage, Pipeline, Stage
from heimdall_vision.world import WorldModel, WorldProjectionStage


def run_pass_through(config: RunConfig) -> RunMetrics:
    """Run the configured source through the validation pipeline."""

    source = build_media_source(config.input)
    pipeline = build_pipeline(config)
    metrics = RunMetrics()

    metrics.start()
    with OutputManager(
        jsonl_path=config.output.jsonl_path,
        gate_events_jsonl_path=config.output.gate_events_jsonl_path,
        annotated_dir=config.output.annotated_dir,
        video_path=config.output.video_path,
        display=config.output.display,
        overwrite=config.output.overwrite,
    ) as outputs:
        for frame in source:
            context = pipeline.run_frame(FrameContext(frame=frame))
            outputs.write(context)
            metrics.record(context)
        for context in pipeline.finalize():
            outputs.write(context)
            if not context.metadata.get("events_only"):
                metrics.record(context)
    metrics.finish()

    return metrics


def build_pipeline(config: RunConfig) -> Pipeline:
    """Build the configured pipeline."""

    if config.pipeline == "gate":
        return build_gate_pipeline(config)
    stages: list[Stage] = [PassThroughStage()]
    world_stage = _build_world_projection_stage(config)
    if world_stage is not None:
        stages.append(world_stage)
    return Pipeline(stages=stages)


def build_gate_pipeline(config: RunConfig) -> Pipeline:
    """Build the Spike 2 gate pipeline."""

    gate = config.gate
    vehicle_detector = _build_vehicle_detector(config)
    plate_reader = _build_plate_reader(config)
    size_estimator = GateSizeEstimator(calibration=gate.calibration, buckets=gate.size_buckets)
    stages: list[Stage] = [VehicleDetectionStage(vehicle_detector)]
    world_stage = _build_world_projection_stage(config)
    if world_stage is not None:
        stages.append(world_stage)
    stages.extend(
        [
            GateSizeStage(size_estimator),
            PlateReaderStage(plate_reader),
            GateEventAggregator(
                iou_threshold=gate.aggregation.iou_threshold,
                max_missing_frames=gate.aggregation.max_missing_frames,
                min_event_frames=gate.aggregation.min_event_frames,
            ),
            GateAccessStage(policy=GateAccessPolicy(gate.access), privacy=gate.privacy),
        ]
    )
    return Pipeline(stages=stages)


def _build_world_projection_stage(config: RunConfig) -> WorldProjectionStage | None:
    if config.world.site_config_path is None:
        return None
    return WorldProjectionStage(
        WorldModel.load(config.world.site_config_path),
        source_to_camera=config.world.source_to_camera,
    )


def _build_vehicle_detector(config: RunConfig):
    model_config = config.gate.vehicle_model
    device = model_config.device or config.device.type
    if model_config.provider == "fake":
        return FakeVehicleDetector(confidence=model_config.confidence_threshold)
    if model_config.provider == "none":
        return NoOpVehicleDetector()
    if model_config.provider == "ultralytics":
        return UltralyticsVehicleDetector(
            model_path=model_config.model_path or "yolo11n.pt",
            confidence_threshold=model_config.confidence_threshold,
            device=device,
        )
    raise ValueError(f"Unsupported vehicle model provider: {model_config.provider}")


def _build_plate_reader(config: RunConfig):
    model_config = config.gate.plate_model
    device = model_config.device or config.device.type
    if model_config.provider == "fake":
        return FakePlateReader(
            text=str(model_config.options.get("plate_text", "ABC-123")),
            confidence=model_config.confidence_threshold,
        )
    if model_config.provider == "none":
        return NoOpPlateReader()
    if model_config.provider == "fastalpr":
        return FastAlprPlateReader(
            confidence_threshold=model_config.confidence_threshold,
            device=device,
            options=model_config.options,
        )
    raise ValueError(f"Unsupported plate model provider: {model_config.provider}")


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


def _decode_target_from_config(config: RunConfig) -> str | int | None:
    if config.input.kind == "usb":
        return int(config.input.location)
    if config.input.kind in {"video", "rtsp"}:
        return str(config.input.location)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    metrics = run_pass_through(config)

    benchmarks = []
    if config.eval.primitive_benchmark:
        benchmarks = run_primitive_benchmarks(
            iterations=config.eval.benchmark_frames,
            decode_target=_decode_target_from_config(config),
        )

    if config.eval.enabled:
        report_path = config.eval.report_path or Path("reports") / f"{config.name}.md"
        notes = [
            "Pass-through foundation run; no ML feature logic is expected in Spike 1.",
            "OpenCV is used for IO and primitive overlay only; ML GPU compute remains reserved for later runtimes.",
        ]
        if config.dataset is not None:
            dataset_summary = load_dataset(config.dataset).summary()
            notes.append(
                "Dataset "
                f"{config.dataset.kind} loaded {dataset_summary['sample_count']} samples "
                f"from {dataset_summary['root']}."
            )
        write_report(
            path=report_path,
            config=config,
            metrics=metrics,
            benchmarks=benchmarks,
            notes=notes,
        )

    print(f"run: {config.name}")
    print(f"input: {config.input.kind}")
    print(f"device: {config.device.type}")
    print(f"frames_processed: {metrics.frame_count}")
    print(f"fps: {metrics.fps:.2f}")
    for stage_name, mean_ms in metrics.stage_means_ms().items():
        print(f"stage_mean_ms.{stage_name}: {mean_ms:.3f}")
    for benchmark in benchmarks:
        print(f"benchmark.{benchmark.name}.ops_per_s: {benchmark.ops_per_s:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

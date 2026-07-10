"""Validated run configuration loaded once at process startup."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from heimdall_vision.io import MediaSource, create_media_source


class DeviceConfig(BaseModel):
    """Runtime device choice for later ML stages."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["cpu", "cuda", "auto"] = "cpu"


class InputConfig(BaseModel):
    """Media input settings."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["image", "image_dir", "video", "usb", "rtsp"]
    location: str | int
    source_id: str | None = None
    max_frames: int | None = Field(default=None, gt=0)
    directory_fps: float = Field(default=1.0, gt=0)
    reconnect_attempts: int = Field(default=3, ge=0)
    reconnect_delay_s: float = Field(default=1.0, ge=0)


class OutputConfig(BaseModel):
    """Configured runtime outputs."""

    model_config = ConfigDict(extra="forbid")

    jsonl_path: Path | None = None
    gate_events_jsonl_path: Path | None = None
    annotated_dir: Path | None = None
    video_path: Path | None = None
    display: bool = False
    overwrite: bool = True


class EvalConfig(BaseModel):
    """Evaluation and reporting settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    report_path: Path | None = None
    primitive_benchmark: bool = False
    benchmark_frames: int = Field(default=30, gt=0)


class DatasetConfig(BaseModel):
    """Benchmark dataset adapter settings."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ufpr", "rodosol", "unidata"]
    root: Path
    split: str | None = None


class GateModelConfig(BaseModel):
    """Lazy-loaded model settings for the gate pipeline."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["fake", "ultralytics", "fastalpr", "none"] = "fake"
    model_path: Path | None = None
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    device: Literal["cpu", "cuda", "auto"] | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class GateSizeBucketConfig(BaseModel):
    """Vehicle size bucket in approximate metres."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["small", "mid", "large"]
    min_length_m: float = Field(default=0.0, ge=0.0)
    max_length_m: float | None = Field(default=None, gt=0.0)
    min_width_m: float = Field(default=0.0, ge=0.0)
    max_width_m: float | None = Field(default=None, gt=0.0)


class GateCalibrationConfig(BaseModel):
    """Fixed gate calibration for Spike 2 size estimation."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["pixel_scale", "homography"] = "pixel_scale"
    pixel_width_m: float | None = Field(default=None, gt=0.0)
    pixel_height_m: float | None = Field(default=None, gt=0.0)
    image_to_ground_homography: list[list[float]] | None = None
    reference_note: str | None = None

    @field_validator("image_to_ground_homography")
    @classmethod
    def homography_is_3x3(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        if len(value) != 3 or any(len(row) != 3 for row in value):
            raise ValueError("image_to_ground_homography must be a 3x3 matrix")
        return value


class GateAccessConfig(BaseModel):
    """Access rule-stub settings."""

    model_config = ConfigDict(extra="forbid")

    allowlist: list[str] = Field(default_factory=list)
    denylist: list[str] = Field(default_factory=list)
    default_decision: Literal["allow", "deny", "review"] = "review"
    identity_hook_enabled: bool = False


class PrivacyConfig(BaseModel):
    """At-rest privacy controls for plate-bearing artifacts."""

    model_config = ConfigDict(extra="forbid")

    hash_plates_at_rest: bool = True
    hash_salt_env: str = "HEIMDALL_PLATE_HASH_SALT"
    redact_plate_text: bool = True
    redacted_placeholder: str = "<plate:redacted>"


class GateAggregationConfig(BaseModel):
    """Gate-event aggregation thresholds."""

    model_config = ConfigDict(extra="forbid")

    iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    max_missing_frames: int = Field(default=3, ge=0)
    min_event_frames: int = Field(default=1, gt=0)


class WorldRunConfig(BaseModel):
    """Optional runtime site-config reference for world projection stages."""

    model_config = ConfigDict(extra="forbid")

    site_config_path: Path | None = None
    source_to_camera: dict[str, str] = Field(default_factory=dict)


class GateConfig(BaseModel):
    """Spike 2 gate pipeline settings."""

    model_config = ConfigDict(extra="forbid")

    vehicle_model: GateModelConfig = Field(default_factory=GateModelConfig)
    plate_model: GateModelConfig = Field(default_factory=GateModelConfig)
    alternative_ocr_model: GateModelConfig | None = None
    calibration: GateCalibrationConfig = Field(default_factory=GateCalibrationConfig)
    size_buckets: list[GateSizeBucketConfig] = Field(
        default_factory=lambda: [
            GateSizeBucketConfig(name="small", min_length_m=0.0, max_length_m=4.2),
            GateSizeBucketConfig(name="mid", min_length_m=4.2, max_length_m=5.0),
            GateSizeBucketConfig(name="large", min_length_m=5.0),
        ]
    )
    access: GateAccessConfig = Field(default_factory=GateAccessConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    aggregation: GateAggregationConfig = Field(default_factory=GateAggregationConfig)


class RunConfig(BaseModel):
    """Top-level run configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = "heimdall-vision-run"
    pipeline: Literal["pass_through", "gate"] = "pass_through"
    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    dataset: DatasetConfig | None = None
    gate: GateConfig = Field(default_factory=GateConfig)
    world: WorldRunConfig = Field(default_factory=WorldRunConfig)
    model_paths: dict[str, Path] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)

    @field_validator("thresholds")
    @classmethod
    def thresholds_are_normalized(cls, value: dict[str, float]) -> dict[str, float]:
        for name, threshold in value.items():
            if threshold < 0 or threshold > 1:
                raise ValueError(f"threshold {name!r} must be between 0 and 1")
        return value


def load_config(path: str | Path) -> RunConfig:
    """Load and validate a YAML run config."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return RunConfig.model_validate(raw)


def build_media_source(config: InputConfig) -> MediaSource:
    """Create a media source from validated input settings."""

    return create_media_source(
        kind=config.kind,
        location=config.location,
        source_id=config.source_id,
        max_frames=config.max_frames,
        directory_fps=config.directory_fps,
        reconnect_attempts=config.reconnect_attempts,
        reconnect_delay_s=config.reconnect_delay_s,
    )

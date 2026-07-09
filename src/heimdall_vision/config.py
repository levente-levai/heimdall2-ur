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


class RunConfig(BaseModel):
    """Top-level run configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = "heimdall-vision-run"
    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    dataset: DatasetConfig | None = None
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

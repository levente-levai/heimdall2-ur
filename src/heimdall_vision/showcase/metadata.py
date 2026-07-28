"""Experiment metadata persistence for showcase capture sessions."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from heimdall_vision.showcase.recording import (
    CaptureRecord,
    format_pair_id,
    format_utc_timestamp,
    slugify_experiment_name,
)

SCHEMA = "heimdall.showcase.experiment/v1"
CAMERA_IDS = ("camera-1", "camera-2")


class ExperimentDetails(BaseModel):
    """Common experiment fields from the UI."""

    model_config = ConfigDict(extra="forbid")

    name: str = "experiment"
    datetime: str = ""
    description: str = ""


class DirectionDeg(BaseModel):
    """Camera direction in degrees."""

    model_config = ConfigDict(extra="forbid")

    alpha: float = 0.0
    beta: float = 0.0


class CameraMetadata(BaseModel):
    """Per-camera metadata fields from the UI."""

    model_config = ConfigDict(extra="forbid")

    source_host: str | None = None
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction_deg: DirectionDeg = Field(default_factory=DirectionDeg)
    remark: str = ""


class ExperimentMetadataRequest(BaseModel):
    """Request body for saving an experiment metadata file."""

    model_config = ConfigDict(extra="forbid")

    experiment_dir: str | None = None
    experiment: ExperimentDetails = Field(default_factory=ExperimentDetails)
    cameras: dict[str, CameraMetadata] = Field(default_factory=dict)


def write_experiment_metadata(
    request: ExperimentMetadataRequest,
    *,
    default_dir: Path,
    camera_hosts: Mapping[str, str],
    recording_history: Mapping[str, Iterable[CaptureRecord]],
    saved_at: datetime | None = None,
) -> Path:
    """Validate and write one append-only experiment metadata file."""

    experiment_dir = Path(request.experiment_dir) if request.experiment_dir else default_dir
    experiment_dir.mkdir(parents=True, exist_ok=True)
    saved_at_value = saved_at or datetime.now(UTC)
    name_slug = slugify_experiment_name(request.experiment.name)
    path = experiment_dir / f"{name_slug}__experiment__{format_pair_id(saved_at_value)}.json"
    document = build_experiment_document(
        request,
        camera_hosts=camera_hosts,
        recording_history=recording_history,
        saved_at=saved_at_value,
    )
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def build_experiment_document(
    request: ExperimentMetadataRequest,
    *,
    camera_hosts: Mapping[str, str],
    recording_history: Mapping[str, Iterable[CaptureRecord]],
    saved_at: datetime | None = None,
) -> dict[str, object]:
    """Build the schema-v1 JSON-compatible metadata document."""

    saved_at_utc = saved_at or datetime.now(UTC)
    name_slug = slugify_experiment_name(request.experiment.name)
    return {
        "schema": SCHEMA,
        "saved_at": format_utc_timestamp(saved_at_utc),
        "experiment": {
            "name": request.experiment.name,
            "name_slug": name_slug,
            "datetime": request.experiment.datetime,
            "description": request.experiment.description,
        },
        "cameras": {
            camera_id: _camera_document(
                camera_id,
                request.cameras.get(camera_id, CameraMetadata()),
                source_host=camera_hosts.get(camera_id, ""),
                recordings=recording_history.get(camera_id, []),
            )
            for camera_id in CAMERA_IDS
        },
    }


def _camera_document(
    camera_id: str,
    metadata: CameraMetadata,
    *,
    source_host: str,
    recordings: Iterable[CaptureRecord],
) -> dict[str, object]:
    del camera_id
    return {
        "source_host": metadata.source_host or source_host,
        "position_m": list(metadata.position_m),
        "direction_deg": metadata.direction_deg.model_dump(),
        "remark": metadata.remark,
        "recordings": [record.to_metadata_record() for record in recordings],
    }

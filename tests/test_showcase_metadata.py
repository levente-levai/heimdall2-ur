import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from heimdall_vision.showcase.cameras import ShowcaseConfig
from heimdall_vision.showcase.metadata import ExperimentMetadataRequest, write_experiment_metadata
from heimdall_vision.showcase.recording import CaptureRecord
from heimdall_vision.showcase.server import create_app


def test_write_experiment_metadata_includes_recording_history_and_unicode_slug(tmp_path: Path) -> None:
    request = ExperimentMetadataRequest(
        experiment_dir=str(tmp_path),
        experiment={
            "name": "Kávézó - kapu próba",
            "datetime": "2026-07-11T09:00",
            "description": "elso sor\nmasodik sor",
        },
        cameras={
            "camera-1": {
                "position_m": [1.0, 2.0, 2.7],
                "direction_deg": {"alpha": 90, "beta": -20},
                "remark": "kapu\nbal oldal",
            },
            "camera-2": {
                "source_host": "192.168.50.99",
                "position_m": [4.0, 2.0, 2.7],
                "direction_deg": {"alpha": 91, "beta": -18},
            },
        },
    )
    first_pair_id = "2026-07-11T090012482Z"
    history = {
        "camera-1": [
            _capture("camera-1", first_pair_id, "camera-1.mp4"),
            _capture("camera-1", "2026-07-11T090212001Z", "camera-1-solo.mp4", status="failed"),
        ],
        "camera-2": [_capture("camera-2", first_pair_id, "camera-2.mp4")],
    }

    path = write_experiment_metadata(
        request,
        default_dir=tmp_path / "unused",
        camera_hosts={"camera-1": "192.168.50.41", "camera-2": "192.168.50.42"},
        recording_history=history,
        saved_at=datetime(2026, 7, 11, 7, 32, 10, 123000, tzinfo=UTC),
    )
    document = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "kavezo_kapu_proba__experiment__2026-07-11T073210123Z.json"
    assert document["schema"] == "heimdall.showcase.experiment/v1"
    assert document["saved_at"] == "2026-07-11T07:32:10.123Z"
    assert document["experiment"]["name_slug"] == "kavezo_kapu_proba"
    assert document["experiment"]["description"] == "elso sor\nmasodik sor"
    assert document["cameras"]["camera-1"]["source_host"] == "192.168.50.41"
    assert document["cameras"]["camera-1"]["position_m"] == [1.0, 2.0, 2.7]
    assert document["cameras"]["camera-1"]["remark"] == "kapu\nbal oldal"
    assert document["cameras"]["camera-1"]["recordings"][0]["pair_id"] == first_pair_id
    assert document["cameras"]["camera-2"]["recordings"][0]["pair_id"] == first_pair_id
    assert document["cameras"]["camera-1"]["recordings"][1]["pair_id"] != first_pair_id
    assert document["cameras"]["camera-1"]["recordings"][1]["status"] == "failed"
    assert "secret" not in path.read_text(encoding="utf-8")


def test_write_experiment_metadata_is_append_only_for_repeated_saves(tmp_path: Path) -> None:
    request = ExperimentMetadataRequest(
        experiment_dir=str(tmp_path),
        experiment={"name": "Office Lot", "datetime": "2026-07-11T09:00", "description": ""},
    )
    first_saved_at = datetime(2026, 7, 28, 19, 50, 48, 661000, tzinfo=UTC)
    second_saved_at = first_saved_at + timedelta(milliseconds=1)

    first_path = write_experiment_metadata(
        request,
        default_dir=tmp_path / "unused",
        camera_hosts={},
        recording_history={},
        saved_at=first_saved_at,
    )
    second_path = write_experiment_metadata(
        request,
        default_dir=tmp_path / "unused",
        camera_hosts={},
        recording_history={},
        saved_at=second_saved_at,
    )

    assert first_path.name == "office_lot__experiment__2026-07-28T195048661Z.json"
    assert second_path.name == "office_lot__experiment__2026-07-28T195048662Z.json"
    assert first_path.exists()
    assert second_path.exists()
    assert first_path != second_path
    assert json.loads(first_path.read_text(encoding="utf-8"))["saved_at"] == "2026-07-28T19:50:48.661Z"
    assert json.loads(second_path.read_text(encoding="utf-8"))["saved_at"] == "2026-07-28T19:50:48.662Z"


def test_experiment_endpoint_writes_metadata_with_empty_recordings(tmp_path: Path) -> None:
    app = create_app(config=ShowcaseConfig(data_dir=tmp_path, cam1_host="192.168.50.41"))
    client = TestClient(app)

    response = client.post(
        "/api/experiment",
        json={
            "experiment": {"name": "Desk trial", "datetime": "2026-07-11T09:00", "description": "dry run"},
            "cameras": {"camera-1": {"position_m": [0, 0, 2.7], "direction_deg": {"alpha": 90, "beta": -20}}},
        },
    )

    assert response.status_code == 200
    path = Path(response.json()["path"])
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["cameras"]["camera-1"]["source_host"] == "192.168.50.41"
    assert document["cameras"]["camera-1"]["recordings"] == []
    assert document["cameras"]["camera-2"]["recordings"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"unexpected": True},
        {"experiment": {"name": "Desk trial", "operator": "Ada"}},
        {"cameras": {"camera-1": {"position_m": [0, 0, 2.7], "unknown": "field"}}},
        {"cameras": {"camera-1": {"direction_deg": {"alpha": 90, "beta": -20, "gamma": 0}}}},
    ],
)
def test_experiment_metadata_request_rejects_extra_fields(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ExperimentMetadataRequest.model_validate(payload)


def test_experiment_endpoint_rejects_malformed_metadata_without_writing(tmp_path: Path) -> None:
    app = create_app(config=ShowcaseConfig(data_dir=tmp_path))
    client = TestClient(app)

    response = client.post(
        "/api/experiment",
        json={"metadata": {"experiment": {"name": "Desk trial", "description": "wrong envelope"}}},
    )

    assert response.status_code == 422
    assert list(tmp_path.glob("*.json")) == []


def _capture(
    camera_id: str,
    pair_id: str,
    file_name: str,
    *,
    status: str = "stopped",
) -> CaptureRecord:
    return CaptureRecord(
        camera_id=camera_id,
        file=file_name,
        path=Path("/data/experiments") / file_name,
        pair_id=pair_id,
        started_at=datetime(2026, 7, 11, 9, 0, 12, 482000, tzinfo=UTC),
        stopped_at=datetime(2026, 7, 11, 9, 7, 41, 203000, tzinfo=UTC),
        status=status,  # type: ignore[arg-type]
    )

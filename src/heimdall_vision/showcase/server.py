"""FastAPI app for the Heimdall showcase server."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from heimdall_vision.showcase.cameras import (
    CAMERA_IDS,
    CameraRegistry,
    HikvisionCameraClient,
    ShowcaseConfig,
    placeholder_jpeg,
)
from heimdall_vision.showcase.inference import CameraInferenceService, InferenceOptions
from heimdall_vision.showcase.metadata import ExperimentMetadataRequest, write_experiment_metadata
from heimdall_vision.showcase.recording import RecordingManager, RecordingStart


class CameraSelectionRequest(BaseModel):
    """Request body for selecting hosts into the two camera slots."""

    camera_1_host: str = ""
    camera_2_host: str = ""


class RecordingRequest(BaseModel):
    """Request body for starting/stopping recordings."""

    enabled: bool
    experiment_dir: str | None = None
    experiment_name: str | None = None


def create_app(
    *,
    config: ShowcaseConfig | None = None,
    registry: CameraRegistry | None = None,
    camera_client: HikvisionCameraClient | None = None,
    inference_service: CameraInferenceService | None = None,
    recording_manager: RecordingManager | None = None,
) -> FastAPI:
    """Create the showcase FastAPI application."""

    resolved_config = config or ShowcaseConfig.from_env()
    app = FastAPI(title="Heimdall Showcase", version="0.1.0")
    app.state.config = resolved_config
    app.state.registry = registry or CameraRegistry(resolved_config)
    app.state.camera_client = camera_client or HikvisionCameraClient(
        user=resolved_config.camera_user,
        password=resolved_config.camera_password,
    )
    app.state.inference_service = inference_service or CameraInferenceService(
        options=InferenceOptions(
            yolo_model=resolved_config.yolo_model,
            device="cpu",
            fastalpr_options=resolved_config.fastalpr_options,
        )
    )
    app.state.recording_manager = recording_manager or RecordingManager()

    @app.get("/", response_class=HTMLResponse)
    def root() -> str:
        return _read_ui_html()

    @app.get("/api/config")
    def api_config() -> dict[str, object]:
        return {
            "data_dir": str(resolved_config.data_dir),
            "poll_ms": resolved_config.poll_ms,
            "infer_stream": resolved_config.infer_stream,
            "models_dir": str(resolved_config.models_dir),
        }

    @app.get("/api/cameras")
    def cameras() -> list[dict[str, object]]:
        return app.state.registry.records()

    @app.get("/api/discover")
    def discover() -> list[dict[str, object]]:
        return app.state.registry.discover()

    @app.post("/api/cameras/select")
    def select_cameras(request: CameraSelectionRequest) -> list[dict[str, object]]:
        return app.state.registry.select(
            camera_1_host=request.camera_1_host,
            camera_2_host=request.camera_2_host,
        )

    @app.get("/api/recording")
    def recording_status() -> dict[str, dict[str, object]]:
        return app.state.recording_manager.status()

    @app.post("/api/cameras/{camera_id}/recording")
    def set_camera_recording(camera_id: str, request: RecordingRequest) -> dict[str, dict[str, object]]:
        if camera_id not in CAMERA_IDS:
            raise HTTPException(status_code=404, detail=f"unknown camera id: {camera_id}")
        if not request.enabled:
            app.state.recording_manager.stop(camera_id)
            return app.state.recording_manager.status()
        app.state.recording_manager.start(_recording_start(app, camera_id, request))
        return app.state.recording_manager.status()

    @app.post("/api/recording")
    def set_all_recording(request: RecordingRequest) -> dict[str, dict[str, object]]:
        if not request.enabled:
            return app.state.recording_manager.stop_many(CAMERA_IDS)
        starts = [_recording_start(app, camera_id, request) for camera_id in CAMERA_IDS]
        return app.state.recording_manager.start_many(starts)

    @app.post("/api/experiment")
    def save_experiment(request: ExperimentMetadataRequest) -> dict[str, str]:
        path = write_experiment_metadata(
            request,
            default_dir=app.state.config.data_dir,
            camera_hosts=_camera_hosts(app),
            recording_history=app.state.recording_manager.all_history(),
        )
        return {"path": str(path)}

    @app.get("/api/cameras/{camera_id}/frame")
    def camera_frame(
        camera_id: str,
        annotate: Annotated[int, Query(ge=0, le=1)] = 0,
        stream: str = "sub",
    ) -> Response:
        try:
            host = app.state.registry.host_for(camera_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown camera id: {camera_id}") from exc
        try:
            content = app.state.camera_client.fetch_snapshot(host, stream)
        except Exception as exc:
            content = placeholder_jpeg(f"{camera_id}: {exc}")
        if annotate:
            try:
                content = app.state.inference_service.annotate_jpeg(camera_id, content).jpeg
            except Exception as exc:
                content = placeholder_jpeg(f"{camera_id}: inference failed: {exc}")
        return _jpeg_response(content)

    return app


app = create_app()


def main() -> None:
    """Run the showcase server under uvicorn."""

    import uvicorn

    config = ShowcaseConfig.from_env()
    uvicorn.run("heimdall_vision.showcase.server:app", host="0.0.0.0", port=config.port)


def _jpeg_response(content: bytes) -> Response:
    return Response(
        content=content,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


def _read_ui_html() -> str:
    return resources.files("heimdall_vision.showcase").joinpath("ui.html").read_text(encoding="utf-8")


def _camera_hosts(app: FastAPI) -> dict[str, str]:
    return {str(record["id"]): str(record.get("host") or "") for record in app.state.registry.records()}


def _recording_start(app: FastAPI, camera_id: str, request: RecordingRequest) -> RecordingStart:
    try:
        host = app.state.registry.host_for(camera_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown camera id: {camera_id}") from exc
    if not host:
        raise HTTPException(status_code=400, detail=f"{camera_id} has no selected host")
    experiment_dir = request.experiment_dir or str(app.state.config.data_dir)
    experiment_name = request.experiment_name or "experiment"
    return RecordingStart(
        camera_id=camera_id,
        rtsp_url=app.state.camera_client.rtsp_url(host, "main"),
        experiment_dir=Path(experiment_dir),
        experiment_name=experiment_name,
    )

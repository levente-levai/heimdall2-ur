# Heimdall Vision Package

Foundation harness for the camera-vision spikes. Spike 1 intentionally contains no
detector, OCR, tracker, homography, or occupancy logic; later spikes add those as
pipeline stages.

## Run The Pass-Through Harness

Install locally:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Run with one of the sample configs:

```bash
.venv/bin/heimdall-vision --config config/image.yaml
```

Run the focused checks:

```bash
.venv/bin/pytest
.venv/bin/ruff check
.venv/bin/mypy src
```

Each run can emit:

- JSONL records: one serialized `FrameContext` per frame.
- Annotated images or video.
- A Markdown report plus an HTML companion.
- Optional primitive benchmarks for vectorized mask overlay, `resize`, `cvtColor`,
  and decode fps.

Real media and datasets live under `data/`, which is git-ignored.

## Add A Stage

Create a class that implements `Stage.process(context)`.

```python
from heimdall_vision.pipeline import FrameContext, Stage


class ExampleStage(Stage):
    name = "example"

    def process(self, context: FrameContext) -> FrameContext:
        context.add_event("example_event", {"frame_id": context.frame.frame_id})
        return context
```

Then build a pipeline with the new stage:

```python
from heimdall_vision.pipeline import PassThroughStage, Pipeline

pipeline = Pipeline(stages=[PassThroughStage(), ExampleStage()])
```

Guidelines:

- Enrich the existing `FrameContext`; do not replace it with a new object unless a
  stage has a strong reason.
- Keep per-frame data as plain `slots` dataclasses. Pydantic is only for startup
  config validation.
- Put model SDK calls behind thin wrappers in `models/` in later spikes.
- Put world-frame geometry in `world/`; stages should exchange world coordinates
  through `FrameContext.world`.
- Keep thresholds, model paths, and device choices in YAML config.

## Media Source Boundary

All frame decode enters through `MediaSource`. Current implementations use OpenCV:

- `ImageSource`
- `ImageDirectorySource`
- `VideoFileSource`
- `USBCameraSource`
- `RTSPSource`

This is the only boundary a future hardware decoder should replace. If CPU ffmpeg
decode becomes the multi-stream bottleneck, add a PyNvVideoCodec or DALI-backed
source that yields the same `Frame` objects. Do not thread decoder-specific APIs
through feature stages.

## Overlay Performance Rule

Primitive OpenCV drawing is acceptable for rectangles, lines, and text. Mask/alpha
compositing must stay vectorized NumPy or move to torch/GPU in later spikes. Do not
write Python per-pixel loops in the renderer.

## Local RTSP Loopback Smoke

CI mocks `cv2.VideoCapture` for RTSP, but Spike 1 acceptance requires a real stream.
One simple local loopback uses `mediamtx` plus `ffmpeg`.

Start `mediamtx` in one terminal:

```bash
mediamtx
```

Publish a local test stream from a video file in another terminal:

```bash
ffmpeg -re -stream_loop -1 -i data/samples/clip.mp4 \
  -c copy -f rtsp rtsp://127.0.0.1:8554/heimdall-smoke
```

Run the harness:

```bash
.venv/bin/heimdall-vision --config config/rtsp.yaml
```

If `mediamtx` is unavailable but GStreamer is installed, publish a test source with
your site's preferred RTSP test pipeline and keep `config/rtsp.yaml` pointed at
`rtsp://127.0.0.1:8554/heimdall-smoke`.

## Dataset Adapter Fixtures

UFPR-ALPR is access-gated, so tests use synthetic sidecar/JSON fixtures. RodoSol-ALPR
is the lower-friction fallback. Both adapters emit `DatasetSample` objects with image
path, plate text, plate bbox, vehicle bbox, optional plate corners, and metadata.

# Spike 1 — Foundation & Evaluation Harness

**Status:** Not started · **Difficulty:** Low (enabling) · **Depends on:** none
**Requirement mapping:** substrate for all camera features.

> Read the [epic overview](README.md) first. This spike builds the skeleton every later
> spike plugs into. It contains **no ML feature logic** — that is intentional.

## Objective

Establish the common Python substrate: a unified media-input abstraction, a
frame-processing pipeline of pluggable stages, an annotated-output renderer, structured
result logging, and a lightweight evaluation/reporting harness — all runnable on the GB10
via a documented CLI.

## Scope

**In scope**
- **Media input** behind one interface (`MediaSource`): single image, image directory,
  video file, USB webcam index, RTSP URL. Yields frames with monotonic frame id +
  timestamp.
- **Pipeline**: a `Stage` interface (consumes/enriches one `FrameContext`) and a
  `Pipeline` runner that chains stages; a no-op pass-through stage for validation.
- **`FrameContext`** model carrying the frame, detections, tracks, world-frame data,
  and events (fields extended by later spikes).
- **Overlay renderer**: draw boxes, masks, labels, tracks; write to on-screen window,
  output video, and/or annotated image files.
- **Output sink**: JSONL, one record per frame/event.
- **Config**: YAML loader for run config (input, device, model paths, thresholds).
- **Eval harness**: accumulate metrics (fps, per-stage latency; hooks for accuracy
  metrics later) and write a Markdown/HTML report to `reports/`.
- **Dataset adapter** for at least one benchmark (UFPR-ALPR *or* RodoSol-ALPR): load
  images + ground-truth annotations into a common structure for later accuracy eval.
- **CLI** entrypoint(s) under `scripts/`.

**Out of scope:** any detector / OCR / tracker / homography logic (later spikes).

## Recommended approach

Python 3.12 (the GB10's version; 3.11+ floor). OpenCV for IO and overlay. Wrap
Ultralytics' source handling if convenient but keep it behind your own `MediaSource`
interface. Use a plain `slots` dataclass for `FrameContext` (per-frame hot path) and
pydantic for config (validated once). `typer` or `argparse` for the CLI. Package name
`heimdall_vision`; adopt the layout in the epic overview §9.

## Performance & dependency notes

OpenCV can silently hit pathological slow paths — treat performance as a day-one concern,
not a later optimisation. Decisions that shape this spike:

- **Pin OpenCV to `opencv-python-headless >=4.9,<5`.** The 4.x line is the mature,
  best-supported one; v3 is EOL and v5 (2025) is too new to baseline. Headless avoids GUI
  deps on the server. **Do not build the OpenCV CUDA modules** — on this box (`sm_121`
  Blackwell + CUDA 13) that path is bleeding-edge, and `cv2.cuda` is a backwater regardless;
  GPU compute belongs to the ML runtime (PyTorch / TensorRT / ONNX Runtime) in later spikes.
- **Keep `cv2` off the pixel hot path.** Primitive draws (rects, lines, `putText`) are fine.
  **Mask / alpha compositing must be vectorized NumPy or done on the GPU (torch) — never a
  Python per-pixel loop.** (Later, masks arrive already on the GPU from the segmenter, so
  composite there and pull only the finished frame to CPU.)
- **`FrameContext` is a plain `slots` dataclass, not pydantic** — it is constructed every
  frame. Validate the run config once with pydantic; never validate per frame.
- **The eval harness includes a primitive-op micro-benchmark** — mask/alpha overlay,
  `resize`, `cvtColor`, and **decode fps** — measured on the GB10. This is the tripwire that
  catches a silently-slow `cv2` path before it becomes load-bearing.
- **Decode is the real multi-stream cliff, not overlays.** OpenCV's CPU ffmpeg decode
  bottlenecks first. Keep `MediaSource` the single swap seam so a hardware-decode backend
  (**PyNvVideoCodec** / DALI — no NVIDIA GStreamer plugins are installed here) can slot in
  later without touching feature code. Include decode fps in the benchmark above.
- **RTSP acceptance needs a real stream.** Mocked `cv2.VideoCapture` covers CI, but
  "runs on all five inputs" is only satisfied live — stand up a local RTSP loopback
  (mediamtx, or an `ffmpeg` / GStreamer test source) as the documented manual smoke.
- **Dataset access:** UFPR-ALPR is free but access-gated (request required); RodoSol-ALPR is
  the lower-friction fallback the spec allows. Ship small synthetic fixtures so tests never
  depend on the real download.

## Deliverables

- `heimdall_vision` package skeleton (layout per epic §9).
- `MediaSource` interface + 5 implementations (image, dir, video, usb, rtsp).
- `FrameContext`, `Stage`, `Pipeline`.
- Overlay renderer + JSONL sink.
- YAML config loader.
- Eval harness (metrics accumulation + report writer) and ≥1 dataset adapter.
- `scripts/run.py` CLI and a package README documenting **how to add a stage**.
- Smoke tests.

## Acceptance criteria

- Runs end-to-end on **all five** input types with the pass-through stage, producing an
  annotated output and a JSONL log.
- Processes the sample dataset and emits an fps / per-stage-latency report in `reports/`.
- Adding a new stage is documented and demonstrated by the pass-through stage.
- Device (GPU/CPU) selectable via config.

## Data

A few sample images, one short video clip, and one benchmark dataset (UFPR-ALPR or
RodoSol-ALPR) under `data/` (git-ignored).

## Risks & notes

- RTSP can be flaky — isolate it behind the interface with reconnect handling.
- Keep the `FrameContext` schema forward-compatible; later spikes add fields.

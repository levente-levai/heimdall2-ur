# Spike 1 Acceptance Report

Date: 2026-07-09

Issue: <https://github.com/levente-levai/heimdahl2/issues/1>

## Implementation Commits

1. `2207274 chore: scaffold heimdall vision package`
2. `d779b65 feat(pipeline): add slots frame context and stage runner`
3. `879d43f feat(io): implement media source abstractions`
4. `6c66d5f feat(config): load validated YAML run configuration`
5. `3417e64 feat(cli): wire pass-through pipeline entrypoint`
6. `d8a825d feat(output): add JSONL sink and vectorized overlay renderer`
7. `70ba31b feat(eval): collect metrics and primitive benchmarks`
8. `fb92fd2 feat(eval): add ALPR dataset adapter with fallback`
9. `d7eaf01 test: add foundation smoke coverage`
10. `b87812a docs: document stage extension workflow`
11. This report commit.

## Commands Run

```bash
.venv/bin/pytest
.venv/bin/heimdall-vision --config config/image.yaml
.venv/bin/heimdall-vision --config config/image-dir.yaml
.venv/bin/heimdall-vision --config config/video.yaml
.venv/bin/heimdall-vision --config config/dataset-rodosol.yaml
```

Sample media was generated locally under gitignored `data/`:

- `data/samples/image.jpg`
- `data/samples/images/*.jpg`
- `data/samples/clip.mp4`
- `data/rodosol/images/*.jpg` plus sidecar annotations

## Test Result

`12 passed in 0.16s`

## Run Evidence

| Run | Frames | FPS | Report |
|---|---:|---:|---|
| Image | 1 | 1373.06 | `reports/spike-1-image-report.md` |
| Image directory | 4 | 1802.10 | `reports/spike-1-image-dir-report.md` |
| Video | 12 | 1131.53 | `reports/spike-1-video-report.md` |
| RodoSol fixture dataset | 3 | 2281.48 | `reports/spike-1-dataset-rodosol-report.md` |

Video primitive benchmark highlights from `reports/spike-1-video-report.md`:

| Operation | Ops/s | Mean ms |
|---|---:|---:|
| `mask_alpha_overlay` | 225.14 | 4.442 |
| `resize` | 4857.62 | 0.206 |
| `cvtColor` | 11022.09 | 0.091 |
| `decode_fps` | 1663.13 | 0.601 |

Dataset benchmark highlights from `reports/spike-1-dataset-rodosol-report.md`:

| Operation | Ops/s | Mean ms |
|---|---:|---:|
| `mask_alpha_overlay` | 224.01 | 4.464 |
| `resize` | 4564.18 | 0.219 |
| `cvtColor` | 8635.51 | 0.116 |
| `decode_fps` | 605.63 | 1.651 |

## Acceptance Checklist

- Media input abstraction exists for image, image directory, video file, USB webcam,
  and RTSP.
- File-backed image, image directory, and video sources ran end-to-end with
  pass-through stage, annotated output, JSONL, and report output.
- USB and RTSP source classes are implemented and covered by mocked `cv2.VideoCapture`
  tests.
- Live USB validation could not be run in this environment because no `/dev/video*`
  device is present.
- Live RTSP validation could not be run in this environment because `mediamtx`,
  `ffmpeg`, and GStreamer RTSP server helpers are not installed. `rtspsrc` is present
  only as a client plugin.
- A real RTSP loopback workflow is documented in `src/heimdall_vision/README.md` and
  should be run on a machine with `mediamtx` or an equivalent RTSP server helper.
- `FrameContext`, `Stage`, `Pipeline`, and `PassThroughStage` are implemented with
  `slots` dataclasses on the per-frame hot path.
- JSONL sink and overlay renderer are implemented.
- Mask/alpha overlay uses vectorized NumPy compositing, not Python per-pixel loops.
- YAML config is validated once at startup with pydantic.
- Device selection is config-driven.
- Metrics include FPS and per-stage latency.
- Primitive benchmarks include mask/alpha overlay, `resize`, `cvtColor`, and decode fps.
- RodoSol/UFPR-capable dataset adapter is implemented; RodoSol synthetic fixture run
  loaded 3 annotated samples.
- Package README documents adding a stage and the live RTSP smoke workflow.

## Known Limitations

- Spike 1 intentionally contains no detector, OCR, tracker, homography, or occupancy
  feature logic.
- OpenCV decode is CPU-backed today. `MediaSource` is the planned swap point for a
  future PyNvVideoCodec or DALI hardware decoder.
- Display output is optional and requires a GUI-capable OpenCV build; the project is
  pinned to `opencv-python-headless` for the GB10/server environment.


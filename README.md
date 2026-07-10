# Heimdall

A camera-driven **parking lot management system**: it watches a site's gates and
interior, recognises vehicles, allocates parking places according to per-site rules,
and guides drivers to their spot through a companion app — then back to their car on
return.

Current work is a **research spike on the camera / video subsystem**. Spikes 1–3
(foundation harness, gate ANPR pipeline, world model & calibration) are **implemented**;
occupancy, bad-parking and cross-camera re-identification are next. BLE indoor
positioning is a deliberate second stage — designed around, not yet built.

Jump to [Getting started](#getting-started) or [Try it by hand](#try-it-by-hand).

---

## Core use case

Assuming the driver has the app running:

1. A vehicle arrives at the gate.
2. The system **reads the licence plate** and estimates the vehicle's **size class**
   (small / mid / large).
3. It **checks access** for that vehicle and/or the app-identified driver.
4. If access is denied, the gate screen (and/or app) **signals refusal**.
5. If eligible, the system **selects a parking place** from the applicable rules and
   the app **shows the route** to it.
6. The app **navigates** the driver to the place, like an ordinary nav app.
7. The system **verifies** the vehicle parked in the correct spot, and in an
   acceptable manner (without making adjacent spots hard to use).
8. On return, the app shows the driver **where the car was left**.

> **PoC scope.** Steps 5–6 are the *product* vision. The system being built delivers
> **real-time world-frame position data**; route computation is an app concern and is
> out of scope for the proof of concept.

---

## System overview

Heimdall has three parts:

- **Backend + sensor subsystem** — ingests camera streams, runs the vision pipeline
  (detection, plate recognition, tracking, re-identification, occupancy), maintains a
  live world model of the site, and hosts the access-control and allocation logic.
  (BLE positioning is added here in a later stage.)
- **Driver app** — Android first; iOS possibly later. Handles account/identity,
  in-door navigation to the allocated place, entry-denied signalling, and
  "find my car" on return.
- **Per-site configuration (`site-config`)** — the single schema tying pixels to the
  real world: one 3D metric world frame, per-level ground surfaces (plus tilted-plane
  ramps), parking bays, lanes, fully calibrated cameras, and reserved slots for BLE
  beacons. Shared by the calibration tool, the runtime, and the data-collection tool.

```
 Cameras ──▶ Vision pipeline ──▶ World model ──▶ Allocation & ──▶ Driver app
 (RTSP/USB/  (detect, LPR,       (shared 3D      access rules     (navigation,
  file/dir)   track, ReID,        world frame)    (personal /      confirmation,
              occupancy)                           shared / size)   find-my-car)
                    ▲
     site-config (world frame, levels+ramps, bays, camera calibration, rules)
```

**The world model is not a homography.** A single 3×3 image↔ground homography assumes a
planar floor, a distortion-free lens and one level — all three break here (dome fisheye
distortion, a curved multi-level ramp, real 3D camera poses). So each camera carries
**full intrinsics + distortion** (pinhole/rational; fisheye for domes) and a **3D pose**,
the floor is modelled as **piecewise surfaces** (per-level planes + tilted-plane ramps),
and image↔ground mapping is done **exactly** by ray/surface intersection. A dense sampled
ground↔image **LUT** is kept as a fast cache for bulk/overlay work only. A planar
homography is merely the degenerate low-distortion case.

---

## Features

### Vision & sensing

| Feature | Status | Notes |
|---|---|---|
| **Licence plate recognition (ANPR/LPR)** | ✅ Implemented (Spike 2) | EU / **Hungarian** priority. Scored with **lax accuracy + CER**, per plate family. Numbers so far are a coverage sanity check on a 10-image seed set; the post-2022 `AA XX-NNN` format needs OCR fine-tuning. |
| **Vehicle detection & size class** | ✅ Implemented (Spike 2) | Detection + gate-calibrated size estimator (small/mid/large). **Size *accuracy* is unvalidated** — needs calibrated gate footage. |
| **Gate events, access & plate privacy** | ✅ Implemented (Spike 2) | One consolidated, de-duplicated gate event per vehicle; allow/deny rule stub; persisted events carry a salted **plate hash + redacted text**, never raw plates. |
| **Camera → world calibration** | ✅ Implemented (Spike 3) | Full camera model + 3D pose + dense ground↔image LUT; `WorldModel` runtime API and `heimdall-calibrate` tooling. Validated on a no-hardware mock scene. |
| **Spot occupancy detection** | ⏳ Spike 4 | Geometric: project vehicle footprints onto configured bay polygons. |
| **Bad-parking detection** | ⏳ Spike 5 | Straddling / encroachment from instance-segmentation footprints vs. bay geometry. |
| **Multi-camera tracking & cross-camera re-ID** | ⏳ Spike 6 | Identity by **fusion** — appearance embeddings + plate reads + world-frame spatial-temporal gating. Not embeddings alone. |

### Access & allocation

- **Gate access control** — decide entry from the plate and/or app-identified driver.
- **Rule-based spot allocation** — personal/rented places, and shared pools (e.g. a
  company renting *N* places for its employees).
- **Size-aware allocation** — route larger vehicles to more accessible places.

### Driver app (Android first, iOS later)

Account/identity, in-door navigation to the allocated place, entry-denied signalling,
parking confirmation, and "find my car" on return. Routing lives here, not in the
backend (see PoC scope above).

### Indoor positioning — BLE (designed around, not implemented)

Planned second stage: **10 BLE beacons with 3-axis geomagnetic sensors** placed at bay
centres. They give three *independent* signals for locating a vehicle — **camera**,
**BLE RSSI ranging**, and **geomagnetic perturbation** — plus a beacon-reported
**occupied/unoccupied** flag. Nothing is built yet, but the world model is designed so
they slot in without rework: one shared 3D fusion frame, reserved `beacons[]` and
per-beacon calibration slots, multi-source occupancy per bay, and a sensor-agnostic
fused-position type.

---

## Getting started

### Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'          # core + pytest / ruff / mypy
.venv/bin/pip install -e '.[dev,ml]'       # + Ultralytics, FastALPR, onnxruntime (real models)
```

Optional extras: `ml` (real detection + plate OCR), `ocr-alt` (PaddleOCR, alternative-OCR
benchmark). Re-run `pip install -e` after pulling — it also installs the console scripts.

Two entry points:

| Command | Purpose |
|---|---|
| `heimdall-vision --config <yaml>` | Run a pipeline (`pass_through` or `gate`) over any input |
| `heimdall-calibrate <subcommand>` | `intrinsics` · `pick-correspondences` · `solve-extrinsics` · `build-lut` · `validate` |

### Run the foundation harness (no ML deps)

Any input — single image, image directory, video file, USB camera, RTSP stream:

```bash
.venv/bin/heimdall-vision --config config/image.yaml       # also: image-dir, video, usb, rtsp
```

Emits a JSONL record per frame, annotated output, and a Markdown/HTML report under
`reports/`. Enable `eval.primitive_benchmark` in the config for the mask-overlay /
resize / cvtColor / decode-fps micro-benchmark.

### Run the gate pipeline (Spike 2)

Persisted gate events hash plates at rest, so a **secret salt is required and fail-closed**:

```bash
export HEIMDALL_PLATE_HASH_SALT='choose-a-secret'

# fake models — no ML deps, good for a dry run
.venv/bin/heimdall-vision --config config/gate-phase1.yaml

# real models on the GB10 (needs the `ml` extra), over the Hungarian seed set
.venv/bin/heimdall-vision --config config/gate-phase1-gb10.yaml
```

Without the salt you get a clear `RuntimeError` rather than silently-unhashed plates.
Outputs: annotated frames, per-frame JSONL, a **gate-events JSONL** (redacted), and a
report. Related helpers:

```bash
.venv/bin/python scripts/spike2_model_smoke.py     # verify Ultralytics + FastALPR load & infer
.venv/bin/python scripts/spike2_phase1_eval.py     # lax accuracy + CER, per plate family
```

### Run the world model (Spike 3)

No hardware needed — a synthetic scene solves extrinsics, builds LUTs, and round-trips
held-out points through `image_to_ground` / `world_to_image`:

```bash
.venv/bin/python scripts/spike3_world_model_eval.py --report-path reports/spike-3-world-model-report.md
```

Calibrating a **real** camera against a `site-config`
(see [`tests/fixtures/world/site-config.yaml`](tests/fixtures/world/site-config.yaml)
for a worked example):

```bash
.venv/bin/heimdall-calibrate intrinsics           --help   # checkerboard → fx, fy, cx, cy, distortion
.venv/bin/heimdall-calibrate pick-correspondences --help   # click image points ↔ surveyed world points
.venv/bin/heimdall-calibrate solve-extrinsics     --help   # solvePnP → 3D pose
.venv/bin/heimdall-calibrate build-lut  --site-config <yaml> --camera-id <id> --output <lut.npz>
.venv/bin/heimdall-calibrate validate             --help   # reprojection + world round-trip error
```

At runtime, `WorldModel.image_to_ground(...)` returns exact parametric ground points, and
`WorldProjectionStage` enriches `FrameContext.world` from detections (bbox bottom-centre /
mask base). Point `RunConfig.world.site_config_path` at your site-config.

### Checks

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests
.venv/bin/python -m mypy src
```

---

## Try it by hand

Things worth doing right now, none of which need the Hikvision cameras (#7):

1. **Rehearse the calibration protocol.** Print a checkerboard, put a USB webcam or your
   phone on a tripod over a *measured* patch of floor, and drive
   `heimdall-calibrate` end to end: `intrinsics` → `pick-correspondences` →
   `solve-extrinsics` → `build-lut` → `validate`. This is the highest-value manual task —
   it exercises the real workflow and will surface protocol gaps *before* the site cameras
   arrive.
2. **Look at where the plate OCR actually fails.** Run the gate pipeline over
   `data/unidata/` and inspect the annotated frames. The two post-2022 plates
   (`AA CT-910`, `AA AV-786`) currently score 0% — worth seeing whether FastALPR drops the
   two-letter county prefix.
3. **Stand up CVAT on the GB10** and pre-label those 10 images with the existing pipeline,
   then hand-correct. That proves the annotation loop before real footage exists.
4. **Exercise the live path** with a local RTSP loopback (`mediamtx` + `ffmpeg`), as
   documented in [`src/heimdall_vision/README.md`](src/heimdall_vision/README.md).

---

## Technology direction

- **Path A — modular Python / ONNX (in use).** Ultralytics YOLO for vehicle detection,
  FastALPR (EU-capable OCR) for plates, OpenCV for calibration and geometry. Optimised for
  fast iteration and swapping models.
- **Path B — NVIDIA DeepStream / TAO cascade (later, for live throughput).** Deferred: it
  is config-heavy, its stock plate models are US/China-only, and Blackwell support needs
  verifying.

Models stay exportable to **ONNX/TensorRT** so the pipeline framework can change without
retraining. **Licensing:** Ultralytics is **AGPL-3.0**, accepted for this pre-commercial
PoC; swapping to a permissively-licensed detector (or buying the enterprise licence) is a
tracked productization follow-up.

### Hardware

- **Primary platform (development and production):** an ASUS GB10 (Grace-Blackwell,
  DGX-Spark class, 128 GB unified memory, ARM64 + CUDA). Torch runs on CUDA here; FastALPR
  currently falls back to the ONNX Runtime **CPU** provider, which is the throughput
  bottleneck to solve for live multi-stream.
- **Site cameras:** Hikvision — 2 fixed + 1 dome, pending bring-up (#7). The **dome is for
  tracking/coverage only, never LPR**.
- **Opportunistic spare:** a Jetson Xavier NX. Not a deployment target.

### Data & compliance

- **Hungarian seed set:** `data/unidata/` (git-ignored) — 10 annotated images covering all
  three plate families. A smoke/seed set, not a statistical sample.
- **Benchmarks:** UFPR-ALPR / RodoSol-ALPR (detection robustness), VeRi-776 (vehicle re-ID).
- **Annotation:** CVAT self-hosted on the GB10 + local model-assisted pre-labelling. Real
  plate images never leave the box; cloud/VLM labelling is reserved for synthetic data.
- **GDPR:** plates and vehicle tracks are personal data. Raw media stays git-ignored; stored
  gate events carry a **salted hash + redacted text**. The salt comes from
  `HEIMDALL_PLATE_HASH_SALT` and hashing **fails closed** if unset. For the PoC limited
  non-compliance is accepted, but nothing is built that could not be made lawful.

---

## Roadmap

Camera subsystem, delivered as difficulty-ordered spikes — see the
[epic spec](documentation/current/technical/epics/camera-vision-spikes/):

| # | Spike | Status |
|---|---|---|
| 1 | Foundation — media ingestion & evaluation harness | ✅ done |
| 2 | Gate — plate + vehicle + size + access | ✅ Phase 1 done; Phase 2 data-gated |
| 3 | World model — floor plan & camera calibration | ✅ done (mock scene) |
| 4 | Spot occupancy | ⏳ next |
| 5 | Bad-parking detection | ⏳ |
| 6 | Multi-camera tracking & re-identification | ⏳ hardest |

Running alongside: [data collection & annotation](documentation/current/technical/epics/camera-vision-spikes/data-collection-and-annotation.md).
**BLE indoor positioning** follows as a separate second stage.

**Blocked on real data** (owner-tracked debts): **#7** Hikvision hardware bring-up, **#8**
site selection & legal basis. Spike-2 Phase 2 (size accuracy, live FPS, robust HU OCR) and
real-site calibration wait on these.

---

## Status

Spikes 1–3 implemented and reviewed; Spike 4 (occupancy) is next. Specs live in
[documentation/current/technical/epics/camera-vision-spikes/](documentation/current/technical/epics/camera-vision-spikes/),
built on the component/landscape research in
[documentation/current/technical/vision/lpr_vehicle_tracking_and_reid.md](documentation/current/technical/vision/lpr_vehicle_tracking_and_reid.md).

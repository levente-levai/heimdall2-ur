# Epic: Camera Vision Spikes

**Status:** Not started · **Owner:** TBD · **Target platform:** ASUS GB10 (see below)

Formal specification for the camera / video-processing research spike of **Heimdall**,
a camera-driven parking-lot management system. This document is the **shared context**
for every spike below; each spike file is self-contained but assumes the reader has
read this page first.

> **For agents:** you likely do **not** have the conversation history behind this spec.
> Everything you need is in this file plus your assigned `spike-N-*.md`. Do not invent
> requirements beyond them; if something is genuinely undecided, it is marked *(open)*.

---

## 1. Purpose

Deliver a **proof of concept** that demonstrates "here is what we can do with cameras"
convincingly enough to get the wider project funded. This is an embryonic phase: the
priority is a **working, demoable** pipeline over production hardening. Correctness and
a compelling demo beat scalability and polish.

The system's product vision, use case, and feature list live in the repository root
[`README.md`](../../../../../README.md). The component/landscape research this direction
is based on is
[`../../vision/lpr_vehicle_tracking_and_reid.md`](../../vision/lpr_vehicle_tracking_and_reid.md).

## 2. Scope of this epic

**In scope:** the camera/video perception subsystem only — vehicle detection, licence
plate recognition, size estimation, camera→floor-plan mapping, spot occupancy,
bad-parking detection, and multi-camera tracking / re-identification. All work is
offline-video-and-image first, moving to live single-stream on the GB10.

**Out of scope (this epic):**
- The driver app (navigation, UI) and the backend services around it.
- The full parking-allocation engine (only a **rule stub** is needed at the gate).
- **BLE** indoor positioning — deliberately deferred to a later stage; it will *refine*
  positioning and identity once the camera work is mature. Do not build it here.
- Production concerns: HA, multi-site scaling, auth, DeepStream migration.

## 3. Hardware

- **Primary platform (dev and plausible production):** ASUS GB10 — Grace-Blackwell,
  DGX-Spark class, **128 GB unified memory**, ARM64 + CUDA (Blackwell GPU). Target this
  directly. There is ample memory for heavy models (SAM 2, TransReID, multiple streams);
  **do not prematurely optimise for smaller devices.**
- **Opportunistic spare:** a Jetson Xavier NX left over from an old project — free and
  immediately available for experiments, **not a deployment target**. Only consider it
  for edge-downscaling tests *after* the system is near-feature-complete on the GB10.

## 4. Technology direction & constraints

- **Path A — modular Python / ONNX (use this now).** Ultralytics YOLO (detection +
  instance segmentation), FastALPR (EU-capable plate OCR), a re-ID-capable tracker
  (BoT-SORT). Chosen for fast iteration and model swapping while comparing approaches.
- **Path B — NVIDIA DeepStream/TAO (later, not now).** Live multi-stream optimisation
  target only. Its stock plate models are US/China-only and Blackwell support must be
  verified before adoption.
- **Portability rule:** keep all models exportable to **ONNX / TensorRT** so the
  pipeline framework can change without retraining. Wrap every model behind a thin
  interface (established in Spike 1) — never call a vendor SDK directly from feature code.
- **Language/stack:** Python 3.11+, OpenCV, PyTorch/Ultralytics, ONNX Runtime. Device
  (GPU/CPU) must be configurable.

## 5. Key techniques ("the tricks")

These two simplifications are load-bearing across the epic:

1. **Camera → floor-plan homography.** Each camera view is projected onto a shared
   top-down site frame (metres). This turns perception of 3-D objects into a **2-D map**
   problem and is what makes occupancy, bad-parking, and cross-camera hand-off tractable.
   Use the vehicle's **ground-contact point** (bottom-centre of bbox, or the base of the
   instance-mask footprint) when projecting, to respect the planar-ground assumption.
2. **Known-distance size calibration at the gate.** At the gate the camera-to-vehicle
   distance is essentially fixed, so a one-time calibration maps pixel size → real size
   class reliably. The same size→pixel relationship later supports **distance
   estimation** elsewhere.

## 6. Identity model — fusion, not embeddings alone

A vehicle's global identity across the site is resolved by **fusing** multiple signals,
never appearance embeddings alone:

- **Plate reads** (strong, when visible),
- **Appearance re-ID embeddings** (for when the plate is not visible),
- **World-frame spatial-temporal constraints** — camera-adjacency topology + travel-time
  gating from the homography model (a car can only reappear where geometry and time allow).

BLE will later add a further independent signal; design the fusion so an extra signal
can be added without rework.

## 7. Data & datasets

- **Benchmarking:** UFPR-ALPR, RodoSol-ALPR (detection/OCR robustness), CCPD (detector
  stress test — not for EU OCR), VeRi-776 (vehicle re-ID).
- **Hungarian/EU plates:** public EU plate data is thin. A **self-collected Hungarian
  set** (gate clips from real cameras) is required for meaningful OCR validation and is
  the single most valuable dataset to build — start collecting during Spike 2.
- **Multi-camera / occupancy:** ideally real garage footage. If unavailable, validate on
  a **constructed/controlled scene** (marked floor, staged vehicles) and clearly caveat.
- Datasets and captured clips live under `data/` and are **git-ignored**.

## 8. Compliance (PoC stance)

Plates, vehicle tracking, and app identity are personal data under GDPR. For the PoC,
**limited non-compliance is acceptable** — but do **not** build anything that could never
be made lawful. Concretely: keep at-rest anonymisation (e.g. hashed plates), retention
limits, and purpose limitation *achievable by design* (switchable), even if not fully
enforced during the spike.

## 9. Repository layout & conventions

Established by Spike 1; later spikes conform to it. Proposed layout:

```
src/heimdall_vision/
  io/         # MediaSource: image / dir / video / usb / rtsp
  pipeline/   # Frame, FrameContext, Stage, Pipeline runner
  models/     # thin wrappers: detector, plate, seg, reid  (ONNX/TensorRT-friendly)
  world/      # homography, WorldModel, geometry, spot polygons
  eval/       # metrics, report writers
config/       # run configs + per-site configs (YAML)
data/         # datasets & captured clips  (git-ignored)
reports/      # per-spike result reports + demo artifacts
scripts/      # CLI entrypoints
tests/
```

**Conventions**
- Each stage consumes and enriches a single per-frame `FrameContext`.
- Per-run structured output is **JSONL** (one record per frame/event); demos also emit
  annotated video/images.
- All thresholds, model paths, and device settings come from **config**, never hard-coded.
- Every spike ships a short **results report** in `reports/` (metrics + example media +
  known limitations), reproducible on the GB10.

## 10. Definition of Done (applies to every spike)

A spike is done when: (a) its deliverables run end-to-end on the GB10 via a documented
CLI; (b) its acceptance criteria are met and evidenced in a `reports/` report; (c) new
models sit behind the model-wrapper interface and are ONNX-exportable; (d) config-driven,
no hard-coded paths/thresholds; (e) smoke tests pass. Acceptance thresholds below are
**initial PoC targets** — validate and adjust against real data, and record the actuals.

## 11. Glossary

- **ANPR / LPR** — automatic number-plate / licence-plate recognition (detect + OCR).
- **ReID** — re-identification: matching the same vehicle across frames/cameras by
  appearance embedding.
- **Homography** — 3×3 projective transform mapping image plane ↔ floor-plan plane.
- **World frame** — shared top-down site coordinate system (metres on the floor plan).
- **Footprint** — a vehicle's ground contact area, projected into the world frame.
- **Spot polygon** — a parking place's boundary, defined in world coordinates in site config.
- **Size class** — small / mid / large vehicle bucket.
- **Track** — a vehicle's identity through time within one camera; a **global identity**
  spans cameras.
- **Gate event** — one consolidated read (plate + size + decision) for a vehicle
  presenting at a gate, de-duplicated across frames.

## 12. Spikes (ordered by difficulty / dependency)

| # | Spike | Difficulty | Depends on |
|---|---|---|---|
| 1 | [Foundation & evaluation harness](spike-1-foundation-eval-harness.md) | Low (enabling) | — |
| 2 | [Gate: plate, vehicle, size & access](spike-2-gate-plate-vehicle-size.md) | Low–Moderate | 1 |
| 3 | [World model: homography & floor-plan projection](spike-3-homography-world-model.md) | Moderate | 1 |
| 4 | [Spot occupancy](spike-4-spot-occupancy.md) | Moderate | 2, 3 |
| 5 | [Bad-parking detection](spike-5-bad-parking.md) | Moderate | 4 |
| 6 | [Multi-camera tracking & re-identification](spike-6-multicamera-tracking-reid.md) | Hard | 2, 3 |

```
        1 Foundation
         /          \
   2 Gate          3 World model
     |            /      |
     |         4 Occupancy
     |            |
     |         5 Bad-parking
      \          /
    6 Multi-camera tracking & ReID   (fusion; also uses plate from 2, topology from 3)
```

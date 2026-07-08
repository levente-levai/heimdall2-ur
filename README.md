# Heimdall

A camera-driven **parking lot management system**: it watches a site's gates and
interior, recognises vehicles, allocates parking places according to per-site rules,
and guides drivers to their spot through a companion app — then back to their car on
return.

The current work is a **research spike focused on the camera / video-processing
subsystem**. Indoor positioning via BLE sensors is planned as a later stage and is
intentionally left loosely specified for now (see [Roadmap](#roadmap)).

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

---

## System overview

Heimdall has three parts:

- **Backend + sensor subsystem** — ingests camera streams, runs the vision pipeline
  (detection, plate recognition, tracking, re-identification, occupancy), maintains a
  live map of the site, and hosts the access-control and allocation logic. (BLE
  positioning is added here in a later stage.)
- **Driver app** — Android first; iOS possibly later. Handles account/identity,
  in-door navigation to the allocated place, entry-denied signalling, and
  "find my car" on return.
- **Per-site configuration** — a floor plan plus everything needed to tie pixels to
  the real world: camera positions and viewing directions, per-camera
  view → floor-plan projections (homographies), parking-spot geometry, and the
  access/allocation rules for that site.

```
 Cameras ──▶ Vision pipeline ──▶ World model ──▶ Allocation & ──▶ Driver app
 (RTSP/USB/  (detect, LPR,       (top-down       access rules     (navigation,
  file/dir)   track, ReID,        map of the      (personal /      confirmation,
              occupancy)          whole site)      shared / size)   find-my-car)
                    ▲
          Per-site config (floor plan, camera calibration, spot polygons, rules)
```

A key design choice: each camera view is projected onto a **shared top-down world
frame** via a per-site homography. This makes vehicle size estimation, spot
occupancy, cross-camera hand-off, and navigation all operate in one common
coordinate system rather than in disconnected image planes.

---

## Features

### Vision & sensing — Phase 1 (current focus)

| Feature | Status | Notes |
|---|---|---|
| **Licence plate recognition (ANPR/LPR)** | Mandatory | EU / **Hungarian** plates are a priority; needs a locally collected validation set and likely OCR fine-tuning. |
| **Vehicle detection & size class** | Mandatory | Small / mid / large. At the gate the camera-to-vehicle distance is essentially fixed, so a simple calibration gives good size estimates; size then feeds later distance estimation. |
| **Multi-camera vehicle tracking** | Mandatory | Within-camera tracking with re-ID features; hand-off between cameras via the world frame. |
| **Cross-camera re-identification** | Nice-to-have | Appearance embeddings for matching **when the plate is not visible**, fused with plate reads and spatial-temporal constraints — not embeddings alone. |
| **Camera → floor-plan projection** | Foundational | Per-camera homography to a shared top-down frame; underpins size, occupancy, and tracking. |
| **Spot occupancy detection** | Mandatory | Geometric: project vehicle footprints onto configured spot polygons. |
| **Bad-parking detection** | Nice-to-have | Straddling / encroachment flagged from instance-segmentation footprints vs. spot geometry. |

### Access & allocation

- **Gate access control** — decide entry from the plate and/or app-identified driver.
- **Rule-based spot allocation** — personal/rented places, and shared pools (e.g. a
  company renting *N* places for its employees).
- **Size-aware allocation** — route larger vehicles to more accessible places (bonus
  "intelligent" behaviour).

### Driver app (Android first, iOS later)

- Account / identity and access status.
- Turn-by-turn indoor navigation to the allocated place.
- Entry-denied signalling.
- Parking confirmation (right spot, acceptable manner).
- "Find my car" on return.

### Indoor positioning — Phase 2 (planned, fluid)

BLE-beacon-based indoor positioning is intended as a second stage to strengthen the
in-door navigation and car-location features. The exact approach (RSSI→position
calibration, more advanced distance ranging, optional geomagnetic refinement) is
still open and will be specified when this stage begins.

---

## Technology direction

Two paths were evaluated for the vision pipeline:

- **Path A — modular Python / ONNX (chosen to start).** Ultralytics YOLO for vehicle
  detection / instance segmentation, FastALPR (EU-capable OCR) for plates, and a
  re-ID-capable tracker (e.g. BoT-SORT). Optimised for fast iteration and swapping
  models while comparing approaches on offline video and images.
- **Path B — NVIDIA DeepStream / TAO cascade (later, for live throughput).** A native
  GStreamer pipeline for multi-stream live performance. Deferred because it is
  config-heavy, its stock plate models are US/China-only (EU retraining required),
  and Blackwell/DGX-Spark platform support should be verified before committing.

Models are kept exportable to **ONNX/TensorRT** so the pipeline framework can change
without re-training, and so the same models can move between the development box and
an eventual edge device.

### Hardware

- **Primary platform (development and production):** an ASUS GB10 (Grace-Blackwell,
  DGX-Spark class, 128 GB unified memory, ARM64 + CUDA). A device of this class is
  realistic even for a mature deployment, so the spike targets it directly — no
  premature edge optimisation.
- **Opportunistic spare:** a Jetson Xavier NX from an earlier project — free and
  on-hand, useful only for later edge-downscaling experiments once the system is
  near-feature-complete on the GB10. It is **not** a deployment target.

### Data & compliance notes

- **Datasets:** UFPR-ALPR, RodoSol-ALPR and CCPD for detector/robustness benchmarking;
  VeRi-776 for vehicle re-ID. A **self-collected Hungarian/EU plate set** is required
  for meaningful OCR validation.
- **GDPR:** plates, vehicle tracking, and app identity are personal data. For the PoC,
  limited non-compliance is acceptable, but nothing is built that could not be made
  lawful later — retention limits, purpose limitation, and at-rest anonymisation
  (e.g. hashed plates) stay achievable by design.

---

## Roadmap

The camera subsystem is delivered as phased spikes, ordered by difficulty — see the
[epic spec](documentation/current/technical/epics/camera-vision-spikes/):

1. **Foundation** — media ingestion & evaluation harness.
2. **Gate** — plate + vehicle + size class + access decision (flagship demo).
3. **World model** — camera → floor-plan homography.
4. **Spot occupancy** — footprints vs. spot geometry.
5. **Bad-parking** — straddling / encroachment.
6. **Multi-camera tracking & re-identification** — identity fusion (hardest).

**BLE indoor positioning** follows as a separate second stage (scope TBD).

---

## Status

Early research spike. The camera / video subsystem is specified as a phased set of
spikes in
[documentation/current/technical/epics/camera-vision-spikes/](documentation/current/technical/epics/camera-vision-spikes/),
built on the component/landscape research in
[documentation/current/technical/vision/lpr_vehicle_tracking_and_reid.md](documentation/current/technical/vision/lpr_vehicle_tracking_and_reid.md).

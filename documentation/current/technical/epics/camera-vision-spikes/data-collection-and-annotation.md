# Data Collection & Annotation

**Status:** Agreed. Annotation pipeline **decided: CVAT self-hosted on the GB10** + local
model-assisted pre-labeling. Open **hardware/site debts are tracked in #7 / #8** and are
**non-blocking** for this spec.
**Role:** data-infrastructure enabler for Spike-2 **Phase 2** and Spikes **3 / 4 / 6**.
**Depends on:** Spike 3 (world model — camera→floor-plan calibration) for real calibrated
collection; the site-config schema is **shared** with Spike 3 (single schema). The Spike-3
software path now exists for controlled/mock scenes; real fieldwork still waits on #7/#8.

> How Heimdall collects real Hungarian gate/parking data with the metadata and calibration
> the vision spikes need, and how that data gets annotated. Real **fieldwork** is gated on
> hardware/site debts plus applying the Spike-3 calibration software to the actual cameras (§11);
> the **essence** of this spec
> — how to collect and annotate, with what equipment and where — is settled.

---

## 1. Purpose & scope

Spike-2 Phase-1 is built and merged, but its Phase-2 acceptance (size accuracy, live FPS,
robust HU OCR, real multi-frame gate events) is **data-gated**. The current `data/unidata/`
seed is watermarked, string-level, single-frame stills — enough to build against, not to
validate. This spec defines the machinery to (a) **capture** real, calibrated, metadata-rich
footage and (b) **annotate** it into the repo's `annotations.json` format.

**In scope:** capture protocol, collection software + capture manifest, GDPR footing, camera
placement, the annotation pipeline, and the export → `annotations.json` bridge.

**Out of scope:** the calibration *method* itself (Spike 3), model training, the app/backend.

---

## 2. Two data tiers

| Tier | Source | Purpose | Status |
|---|---|---|---|
| **Throwaway validation** | phone shots/clip in a local lot | smoke the annotation pipeline; sanity-check OCR on real HU plates | optional, immediate |
| **Real calibrated collection** | fixed production-like cameras + calibration + metadata | the data that actually unblocks Phase 2 | the goal; software path ready; gated on #7/#8 + real calibration |

The phone tier is **not** a corpus — it de-risks the pipeline and answers "does OCR read real
HU plates at all," nothing more.

---

## 3. Legal / GDPR footing

Plates are personal data (GDPR). For the throwaway tier: **own vehicle first**, avoid
faces/people, shoot at quiet times, keep raw media **gitignored/local**, hash plates in any
derived artifact, delete on request. It is throwaway internal validation, **not** a lawful
basis for a product dataset.

Real collection needs a proper footing: a site with a **lawful basis** (legitimate interest /
controller agreement), signage/notice, retention limits, access control. Nail this **before** a
fixed camera records continuously. (Tracked in #8.)

---

## 4. Hardware

- **On hand:** Hikvision — believed **2 identical fixed cameras + 1 dome**; all likely stream
  over **RTSP/TCP (ONVIF)**. Exact models, URLs, resolution, codec, power/PoE, and dome
  fixed-vs-PTZ are being confirmed in **#7**.
- **Target:** cameras roughly matching a real deployment, so captured data is representative
  (not phone-optics data we later re-collect).
- **Dome:** tracking/coverage only — **not LPR** (per the Spike-3 design).

---

## 5. Camera placement & setup

### Gate camera
Mounted ~**2.5–3 m**, facing approaching vehicles with a slight downward tilt (~15–25°), so
plates pass through a **near-fixed read zone** at a roughly constant distance — the
"known-distance" trick that makes size + OCR tractable. Place a **calibration reference** in the
ground plane (measured marks / known object) at capture time.

### Interior cameras
The two identical fixed cameras cover the area with **overlapping fields of view** at hand-off
boundaries (needed for cross-camera tracking, Spike 6). Mount high, angled down; record
**position + viewing direction**.

### Dome camera
Wide-area coverage. If PTZ, **lock to a fixed preset** during collection (a moving camera breaks
a static calibration). Tracking only.

### Mounting & calibration reference (all cameras)
Every session records, per camera: mount position on the floor plan, viewing direction, and an
in-scene calibration reference (marks at known ground distances). This is what Spike-3
**calibrates** into the ground↔image map.

### Diagrams (illustrative)

Gate lane — top-down:
```
                 entry direction  →→→
   ┌───────────────────────────────────────────┐
   │  approach zone                             │
   │                                            │
   │      ═════════ stop line ═════════         │  ← calibration marks on ground
   │            ▲                               │
   │            │  near-fixed plate read zone   │
   └────────────┼───────────────────────────────┘
                │
            ┌───┴────┐
            │ GATE   │   ~2.5–3 m high, tilt ~15–25°,
            │ CAMERA │   facing oncoming vehicles
            └────────┘
```

Gate camera — side view:
```
   cam ◣  ~2.5–3 m
        \   tilt ~15–25°
         \
          \________  ← plate read zone (≈ constant distance → calibratable)
   ▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔ ground   [known ground marks for calibration]
```

Interior coverage — top-down (floor plan):
```
  ┌──────────────── parking level ────────────────┐
  │ C1◣·······                      ·······◢C2     │
  │     \  overlap  /                              │
  │      \_________/        (◉ dome D1: wide area) │
  │       bay bay bay      ·····  ·····  ·····      │
  │       bay bay bay       spots                  │
  └────────────────────────────────────────────────┘
  C1,C2 identical fixed cams (overlap → hand-off); D1 dome fixed-preset
```

---

## 6. Collection software (to build)

A small capture tool ("hack up something", but structured) that records **media + metadata**:

- **Multi-camera RTSP capture** — connect to N streams, record synchronized clips and/or
  periodic stills with wall-clock + per-frame timestamps. Reuse the Spike-1 `MediaSource` RTSP
  path.
- **Per-camera metadata + calibration** — this is **exactly the Spike-3 site-config** (cameras
  with 3D pose, intrinsics/distortion, ground↔image LUT, coverage). **Do not define a second
  schema** — the collection tool *produces/consumes* the Spike-3 site-config
  (`spike-3-world-model.md` §3–4).
- **Capture index** — the only capture-specific addition on top of the site-config: a
  `captures[]` media index.

```yaml
# The manifest IS the Spike-3 site-config (site, world_frame, levels, parking_bays,
# lanes, cameras[with calibration], beacons[reserved]) PLUS:
captures:
  - camera_id: gate-1
    media: raw/gate-1/2026-..._clip01.mp4     # raw media under gitignored data/
    started_at: 2026-..T..:..:..Z
    calibration_ref: "ground marks at 1/2/3 m; A4 sheet at stop line"
```

Storage: raw media under gitignored `data/`; the site-config + capture index is the tracked,
plate-free, processable descriptor.

---

## 7. Camera → floor-plan calibration (Spike 3 dependency)

Real collection must be **calibrated** to be useful (size, occupancy, tracking all need world
coordinates). Spike 3 now provides the software path: full camera model
(intrinsics/distortion + 3D extrinsics) → dense ground↔image `.npz` LUT, correspondence tooling,
`heimdall-calibrate`, and runtime `WorldModel` / `WorldProjectionStage`.

Real fieldwork now waits on #7 hardware characterization, #8 site/legal readiness, and applying
the Spike-3 calibration workflow to the actual installed cameras. Each real session should
produce calibrated data instead of un-calibratable footage we would re-shoot.

---

## 8. Annotation pipeline — DECIDED

**CVAT, self-hosted on the GB10, + local model-assisted pre-labeling (our YOLO + FastALPR) +
human cross-check.** Rationale: self-hosted keeps plate PII on-prem; co-locating CVAT with the
pre-label models and the data (both on the GB10) avoids shuffling data between machines; CVAT is
strong for video box-tracking, attributes (plate text, size-class), and polygons.

**Hosting.** Stand up a **fresh CVAT on the GB10** (Docker compose). If anything on the old
`vfipok-dev7` install is worth keeping, migrate via CVAT's **project backup → import** (not raw
docker volumes); otherwise start clean.

**Pre-labeling.** Run our own YOLO + FastALPR over captures to draft boxes + plate text, import
into CVAT, **human cross-check** (genuinely verify — watch anchoring bias). Turns annotation into
verification and reuses our stack.

**Not for real plates: cloud / Codex-VLM labeling** — sending real plate images to a cloud model
is PII egress (GDPR) and VLM box precision is weak. Reserve it for **synthetic / non-PII** data
(e.g. bootstrapping synthetic OCR fine-tuning). *(Label Studio remains a lighter fallback if CVAT
setup proves painful.)*

**Bridge + guidelines.**
- **Export → `annotations.json` converter** — sibling of the unidata CSV→JSON converter; add
  Phase-2 fields (`size_class`, per-frame vehicle boxes, calibration ref).
- **Annotation guidelines** — plate text **verbatim** (real separators; normalize only at
  scoring), size-class tied to the gate config length buckets, box conventions, and rules for
  occluded / night / ambiguous plates. Consistency > volume for a validation set.

---

## 9. Sequencing & dependencies

1. **Now (parallel, no blockers):** stand up **CVAT on the GB10** + local pre-label + converter +
   guidelines; smoke on `data/unidata/` (and optionally one throwaway phone clip).
2. **Spike 3 — implementation review** (#6, brought forward): calibration tool + `WorldModel`
   have landed for a controlled/mock scene while the hardware/site debts are collected.
3. **Collection software** against the Spike-3 site-config (overlaps Spike 3).
4. **Real fieldwork** — once collection tooling + #7 (hardware) + #8 (site) are ready and the
   Spike-3 workflow has calibrated the installed cameras: one session yields calibrated,
   metadata-rich, size-labelable, multi-frame data.
5. **OCR volume / post-2022:** synthetic HU plate generation for fine-tuning; real data for
   validation only.

---

## 10. Deliverables & acceptance

- **CVAT-on-GB10** setup (compose) + **annotation guidelines** + **export→`annotations.json`
  converter**.
- Collection tool producing the **Spike-3 site-config + capture index**.
- Capture-protocol doc (phone + fixed-camera).
- *Acceptance:* a captured session round-trips end to end — media + site-config → CVAT annotation
  → `annotations.json` → loads via the dataset adapter → runs through the gate pipeline eval.

---

## 11. Debts & open dependencies (non-blocking)

These gate **real fieldwork**, but **not** this spec's essence, the annotation pipeline, or
Spike-3 design/mock implementation. Owner-tracked:

- **#7 — Hikvision hardware bring-up** (sub-issue of #6): models, RTSP/ONVIF URLs, power/PoE,
  dome fixed-vs-PTZ + lens characterisation.
- **#8 — Site selection & legal basis** (sub-issue of #5): candidate sites (limited trial → real
  spot), lawful basis, signage, mounting/permission, per-site floor plans.

Decided (no longer open): **annotation tool** (CVAT on the GB10) and **Spike 3 brought forward**
as the next implementation.

# Spike 2 — Gate: Plate, Vehicle, Size & Access

**Status:** Not started · **Difficulty:** Low–Moderate · **Depends on:** Spike 1
**Requirement mapping:** LPR (mandatory), vehicle detection + size class (mandatory),
gate access decision. **This is the flagship PoC demo.**

> Read the [epic overview](README.md) first (esp. §5 known-distance size trick, §6
> identity, §7 Hungarian data, §8 compliance).

## Objective

On a single **gate** camera, for each arriving vehicle: detect the vehicle, read its
licence plate (EU / **Hungarian** priority), estimate a **size class** (small / mid /
large) using the near-fixed gate geometry, and emit an **access decision** against a
simple rule stub — consolidated into one **gate event** per vehicle, with a compelling
annotated demo.

## Scope

**In scope**
- Vehicle detection (car / truck / bus / motorcycle).
- Plate detection + OCR tuned for EU/HU plates.
- **Gate-event aggregation**: track the vehicle across the few gate frames, de-duplicate,
  and select the best plate read (highest-confidence + sharpest crop; majority-vote
  characters across frames).
- **Size class** via gate calibration: a per-gate config for the ground-plane scale /
  small lane homography at the stop line → convert footprint to approximate length/width
  → bucket to small/mid/large.
- **Access decision**: rule stub returning allow/deny from a plate allow/deny list, with
  a placeholder hook for app-supplied driver identity.
- Demo overlay + JSONL gate-event log.

**Out of scope:** interior tracking, full-site homography (only local gate calibration),
the real allocation engine, the app.

## Recommended approach

- **Vehicle detection:** Ultralytics YOLO (YOLO11 for stable, or YOLO26) on COCO classes.
- **Plate:** FastALPR (YOLOv9 plate detector + global OCR) — chosen for **EU-capable OCR**.
  Compare against an alternative (e.g. PaddleOCR-based) on the HU set. If accuracy is
  short, fine-tune `fast-plate-ocr` on collected HU data (note as fallback).
- **Best-read selection:** use a lightweight tracker (from Spike 1 substrate + a simple
  IoU tracker, or Ultralytics tracking) to associate frames of one vehicle; pick the
  best plate crop; majority-vote characters.
- **Size:** at the gate the distance is essentially fixed — calibrate once (a reference
  object or a gate-lane homography) so pixel dimensions map to real dimensions; bucket.
  Persist the size→pixel relation for later distance estimation (epic §5).

## Deliverables

- `VehicleDetector` and `PlateReader` model wrappers (behind the model interface).
- Gate-event aggregator (dedup + best-read).
- Size estimator + **gate-calibration config schema** (example included).
- Access rule stub + config (allow/deny list, identity hook).
- Demo script + annotated video, and a JSONL gate-event log.
- Results report — **Phase 1 provisional** (unidata OCR: lax accuracy + CER per family,
  detection sanity, GB10 model-load smoke) plus a **Phase 2 final** report (size-class
  confusion matrix, live FPS, robust HU accuracy) produced once the missing data lands.

## Acceptance criteria

Delivered in **two parts**. The current data (`data/unidata/`) is watermarked full-scene
**stills** with plate text only — enough to build and exercise the whole pipeline, but not
to validate size or live throughput. **Build everything now**; gate the data-dependent
checks behind Phase 2.

### Phase 1 — initial implementation (validate with current data)
- Full gate pipeline implemented end to end (detection → plate read → size estimate →
  access decision → consolidated gate event), all logic **unit-tested with fake model
  wrappers** (no GPU needed in CI).
- **Plate OCR read accuracy on `data/unidata/`**, reported as **lax accuracy / CER, overall
  and per plate family** (see Plate-text scoring). Report as-is; this is a **coverage sanity
  check, not a pass/fail bar** — 10 watermarked stills are not a statistical sample, and the
  watermark is a non-representative confound.
- Vehicle detection produces sensible `Detection` records on the unidata full-scene images.
- Alternative OCR benchmarked against FastALPR on the unidata set, results recorded.
- **Model-stack smoke on the GB10**: Ultralytics + FastALPR load and run one inference (GPU
  if available, else a documented CPU fallback).
- Size estimator + gate-calibration schema implemented and **unit-tested on
  synthetic/deterministic inputs** (the math is correct), even though real size *accuracy* is
  Phase 2.

### Phase 2 — final acceptance (data-gated; run when the missing data lands)
- **Lax full-plate accuracy ≥ 90%** on clear frontal HU plates, on a larger real HU set.
- **Size class correct ≥ 85%** with a confusion matrix, on calibrated gate footage with size
  labels.
- Runs **live at ≥ real-time on one stream** on the GB10 (gate video).
- One consolidated gate event per vehicle across **real multi-frame** gate footage.

## Plate-text scoring

Report two metrics, broken down **per plate family** (legacy `LLL-NNN` / post-2022
`AA XX-NNN` / special) as well as overall:

- **Lax accuracy** *(the operational bar)* — match after uppercasing and stripping all
  non-alphanumerics (`AA CT-910` → `AACT910`). Ignores spacing / hyphen / case. This is what
  access control actually needs, since the allow-list match runs on this canonical form.
- **CER** — character error rate, `Levenshtein(pred, gt) / len(gt)` on the lax-normalized
  strings; a continuous companion, far more informative than binary accuracy on a ~10-image
  set (where each image is worth 10 percentage points).

The ≥ 90% acceptance target is measured on **lax**; CER is reported alongside. Strict
separator-sensitive scoring is intentionally omitted because OCR engines generally emit bare
alphanumerics, and special plate formats cannot be reconstructed generally without baking
test-set answers into the metric. Ground truth stays **verbatim** in `annotations.json` —
normalize only at scoring time.

## Data

**HU seed set is in place:** `data/unidata/` (gitignored) — 10 images (1440×940 PNG) +
`annotations.json` (adapter-native record list) + a corrected `Hungary.csv`; covers all
three plate families. **String-level only** (plate text, no bounding boxes), so it scores
end-to-end OCR reads, not detection boxes. It is a smoke/seed set, not a statistical sample.
Add UFPR-ALPR / RodoSol-ALPR for detection robustness, and more HU clips (varied
lighting / angle / night) before the ≥ 90% number is meaningful.

## Missing data for final acceptance

Phase 2 is blocked on data not yet in the repo (**coming soon**). Needed:

1. **Calibrated gate footage** — a fixed gate camera with a known calibration reference
   (camera-to-stop-line geometry or a reference object in frame) so the size estimator can
   be applied.
2. **Size-class labels** (small / mid / large) for the vehicles in that footage.
3. **A gate video clip** (not stills) for live-FPS and multi-frame gate-event aggregation.
4. **A larger, non-watermarked HU plate set** — ideally real gate captures, varied
   lighting / angle / night — for a statistically meaningful OCR number.
5. *(Optional)* **plate bounding boxes**, if we later want to score plate localization
   (`data/unidata/` is string-level only).

Until these land, ship Phase 1 and record the provisional unidata numbers; the Phase 2
final acceptance report is produced in a follow-up run once the data arrives.

## Risks & notes

- HU plate OCR may need fine-tuning (both legacy `LLL-NNN` and post-2022 formats).
- Night / motion blur / oblique angle degrade OCR — capture varied conditions.
- Compliance: hash plates at rest in stored artifacts (epic §8) with a secret salt supplied
  via `HEIMDALL_PLATE_HASH_SALT`; do not commit a salt value. This is only
  pseudonymization-lite for the PoC because licence plates are low-entropy identifiers.

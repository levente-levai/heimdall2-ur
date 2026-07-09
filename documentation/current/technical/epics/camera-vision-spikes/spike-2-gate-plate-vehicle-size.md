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
- Results report: plate accuracy on the HU/EU sample set, size-class confusion matrix,
  end-to-end latency.

## Acceptance criteria

- On a gate test set (self-collected HU clips + public samples): **full-plate read
  accuracy ≥ 90%** on clear frontal HU plates *(initial target — validate)*; **size class
  correct ≥ 85%**.
- One consolidated gate event per vehicle (detect → read → size → decision), de-duplicated
  across frames.
- Runs **live at ≥ real-time on one stream** on the GB10.
- Alternative OCR benchmarked against FastALPR on the HU set, with results recorded.

## Data

Self-collected **Hungarian gate clips** (begin collecting here — the highest-value
dataset), plus UFPR-ALPR / RodoSol-ALPR for detection robustness.

## Risks & notes

- HU plate OCR may need fine-tuning (both legacy `LLL-NNN` and post-2022 formats).
- Night / motion blur / oblique angle degrade OCR — capture varied conditions.
- Compliance: hash plates at rest in stored artifacts (epic §8).

# Spike 4 — Spot Occupancy

**Status:** Not started · **Difficulty:** Moderate · **Depends on:** Spikes 2, 3
**Requirement mapping:** spot occupancy detection (mandatory).

> Read the [epic overview](README.md) first. Occupancy is computed as **geometry** in the
> world frame, not learned classification.

## Objective

Determine, per parking spot, whether it is **free or occupied**, by projecting detected
vehicle footprints into the world frame (Spike 3) and testing them against configured
**spot polygons**.

## Scope

**In scope**
- **Spot geometry** in site config: one polygon per spot in world/floor-plan coords, with
  id and attributes (size capacity, accessibility flag, group/pool id).
- **Footprint projection**: vehicle bbox ground point or instance-mask footprint → world.
- **Occupancy logic**: assign a vehicle to a spot by containment/overlap; per-spot state
  ∈ {free, occupied, uncertain}.
- **Temporal smoothing**: debounce transitions over N frames to avoid flicker.
- Occupancy-state output (JSONL) + floor-plan overlay (free/occupied map).

**Out of scope:** bad-parking judgment (Spike 5); cross-camera identity (Spike 6) —
occupancy here is identity-agnostic, aggregated per frame.

## Recommended approach

- Use **instance segmentation** (YOLO-seg) for a footprint polygon (falls back to bbox
  ground point where masks are unavailable).
- Project footprint → world; compute overlap / IoU with each spot polygon; assign to the
  max-overlap spot above a configurable threshold.
- For spots visible from **multiple cameras**, take the max-confidence observation
  (mitigates single-camera occlusion).
- Debounce over N frames before committing a state change.

## Deliverables

- **Spot-polygon config schema** + example.
- `OccupancyEngine` stage and a footprint projector.
- Floor-plan overlay (free/occupied) + JSONL state log.
- Report: occupancy accuracy vs. ground truth on a test clip.

## Acceptance criteria

- On a test scene with known occupancy, **per-spot steady-state correctness ≥ 95%**
  *(initial target — validate)*.
- Vehicle entering/leaving a spot produces correctly **debounced** transitions.
- Config schema documented with the example.

## Data

A scene (real or controlled) with marked spots and staged vehicles, with ground-truth
occupancy labels.

## Risks & notes

- Perspective occlusion: a near vehicle can hide a far spot — note multi-camera
  observation as the mitigation.
- Accuracy inherits from Spike 3 homography quality.
- Spike 1 benchmark found vectorized mask/alpha overlay is the slowest primitive
  (~4.4 ms at 1280×720 on the GB10 sample run). When real instance masks arrive here,
  replace the foundation renderer's full-frame boolean gather/scatter with an
  ROI-bounded blend (for example `cv2.addWeighted`) or an in-place blend, and keep the
  primitive benchmark as the regression target.

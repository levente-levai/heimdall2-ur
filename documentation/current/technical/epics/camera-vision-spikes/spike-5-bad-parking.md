# Spike 5 — Bad-parking Detection

**Status:** Not started · **Difficulty:** Moderate · **Depends on:** Spike 4
**Requirement mapping:** bad-parking detection (nice-to-have).

> Read the [epic overview](README.md) first. Reuses the footprint-vs-spot geometry from
> Spike 4 — no new model needed beyond the segmentation already in place.

## Objective

Flag vehicles parked **unacceptably** — straddling two spots, or encroaching on a
neighbour so adjacent spots become hard to use — from the world-frame footprint vs.
spot-polygon geometry.

## Scope

**In scope**
- Bad-parking rules over footprint vs. spot polygons:
  - **Straddle** — footprint overlaps ≥2 spot polygons beyond a threshold.
  - **Encroachment** — footprint intrudes into a neighbour spot's usable area beyond a
    margin.
  - **Out-of-bounds** — footprint substantially outside its assigned spot / over lane
    markings.
- **Severity score** (e.g. fraction of a neighbour's usable width consumed).
- Overlay highlighting the offending vehicle + affected neighbour(s); event output.

**Out of scope:** enforcement / driver notification (a system concern); identity
(may consume it if available, but not required).

## Recommended approach

Reuse instance-mask footprints + spot polygons from Spike 4. Compute per-spot coverage
fractions for each vehicle footprint; classify into {ok, straddle, encroach,
out-of-bounds} using **configurable thresholds**; attach a severity metric. Tune
thresholds on labelled examples; keep them in config.

## Deliverables

- `BadParkingEvaluator` stage.
- Rule / threshold config.
- Overlay highlighting offenders and affected neighbours; JSONL event log.
- Report: precision/recall on a labelled set of good vs. bad examples.

## Acceptance criteria

- On a labelled set (good / straddle / encroach / out-of-bounds), **correct classification
  ≥ 85%** *(initial target — validate)* with a **low false-positive rate** on well-parked
  vehicles.
- Thresholds documented and configurable.

## Data

Staged examples of straddling / encroaching / out-of-bounds vehicles (can be constructed),
with labels.

## Risks & notes

- Threshold tuning is the main effort; footprint accuracy for angled/large vehicles limits
  precision — inherits from Spikes 3–4.

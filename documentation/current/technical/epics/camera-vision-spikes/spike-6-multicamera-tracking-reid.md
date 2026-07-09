# Spike 6 — Multi-camera Tracking & Re-identification

**Status:** Not started · **Difficulty:** Hard (the ambitious one) · **Depends on:** Spikes 2, 3
**Requirement mapping:** multi-camera tracking (mandatory), cross-camera re-identification
(nice-to-have).

> Read the [epic overview](README.md) first — **especially §6: identity is resolved by
> FUSION, never appearance embeddings alone.**

## Objective

Maintain a single **persistent global identity** for each vehicle across the whole site —
within a camera (tracking) and across non-overlapping cameras with occlusions
(re-identification) — by fusing appearance embeddings, plate reads, and world-frame
spatial-temporal constraints. Demonstrates "track a car even when the plate isn't visible."

## Scope

**In scope**
- **Within-camera** multi-object tracking with re-ID features.
- **Cross-camera hand-off** using, in combination:
  1. world-frame position + **camera-adjacency topology** + travel-time gating (from Spike 3),
  2. **appearance re-ID embeddings** (vehicle-ReID model),
  3. **plate reads** when available (from Spike 2).
- A **fusion / association scorer** combining the above into a global identity.
- Global identity store + floor-plan visualization of one ID moving across cameras.
- **Ablation**: fusion vs. appearance-only vs. plate-only.

**Out of scope:** BLE refinement (future stage — design the fusion so an extra signal
slots in later); production-grade accuracy (this is a research-grade PoC).

## Recommended approach

- **Within-camera:** BoT-SORT (or ByteTrack + ReID); Ultralytics native `with_reid: True`
  is the cheap starting point (near-zero extra latency).
- **Cross-camera embeddings:** a dedicated vehicle-ReID model — **fast-reid** or
  **TransReID** — benchmarked on **VeRi-776**, computed on best crops.
- **Gating:** derive a camera-adjacency graph from Spike 3 coverage polygons; a candidate
  match must be geometrically + temporally plausible before appearance/plate scoring.
- Emphasise **fusion**: plate match confirms/boosts; embedding handles plate-not-visible;
  topology prunes impossible matches.

## Deliverables

- Within-camera tracker stage; ReID embedder wrapper (behind model interface).
- Camera-adjacency / topology config (derived from Spike 3 coverage polygons).
- Cross-camera association / fusion module + global identity store.
- Floor-plan visualization of persistent global IDs.
- Report: ID-consistency metrics (e.g. IDF1 / cross-camera match precision) on a
  multi-camera clip, **plus the fusion-vs-baselines ablation**.

## Acceptance criteria

- On a multi-camera test sequence, a vehicle retains **one global ID across ≥2
  non-overlapping cameras in ≥ 80% of transitions** *(initial target — validate)*.
- **Fusion outperforms the appearance-only baseline** (shown in the ablation).
- Plate-visible transitions are near-perfect.

## Data

Multi-camera garage clips (ideal). If unavailable, validate the ReID model on **VeRi-776**
and the hand-off logic on a **constructed 2-camera scene**, and clearly caveat the gap.

## Risks & notes

- Hardest spike; strongly dependent on real multi-camera footage — flag early if missing.
- Cross-camera ReID in a garage (similar cars, occlusion, poor light) is genuinely hard;
  the topology + plate gating is what makes it viable. **BLE will later add a strong
  independent signal** — keep the fusion extensible.

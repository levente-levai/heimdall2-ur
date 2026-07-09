# Spike 3 — World Model: Homography & Floor-plan Projection

**Status:** Not started · **Difficulty:** Moderate · **Depends on:** Spike 1
**Requirement mapping:** camera → floor-plan projection (foundational). Enables Spikes 4–6.

> Read the [epic overview](README.md) first (esp. §5 the homography trick).

## Objective

Build the calibration and projection layer that maps each interior camera's image to a
shared **top-down site coordinate frame** (metres on the floor plan). This is the
enabling "trick" that turns interior perception into a 2-D map problem.

## Scope

**In scope**
- **Per-camera homography** estimation from ≥4 image↔floor-plan point correspondences,
  with tooling to establish them.
- A **`WorldModel`** that projects image points/footprints → world coordinates (and back),
  per camera, across multiple cameras and multiple floors.
- **Site config schema** for cameras: id, floor, position, viewing direction, homography
  (3×3), and coverage polygon (world coords).
- **Floor-plan overlay**: render detections from ≥2 cameras onto the top-down plan.
- Reprojection-error sanity checks at known points.

**Out of scope:** full 3-D reconstruction; auto-calibration (manual point-picking is fine
for the PoC); the detectors (consume Spike 2's detector output).

## Recommended approach

- OpenCV `findHomography` / `getPerspectiveTransform`.
- Project the vehicle's **ground-contact point** (bottom-centre of bbox, or base of the
  instance-mask footprint) — best planar accuracy; state the planar-ground assumption and
  its error for tall vehicles as a known limitation.
- A small interactive/CLI tool to pick correspondences from a reference frame + a
  floor-plan image; store the resulting 3×3 in the site config.
- Camera **coverage polygons** in world coords — reused by Spike 6 to derive adjacency.

## Deliverables

- `WorldModel` (project/unproject per camera) in `world/`.
- **Site-config schema** + one worked example site.
- Correspondence-picking tool.
- Floor-plan overlay renderer.
- Validation report: reprojection error at check points.

## Acceptance criteria

- On a test site (real floor plan + camera frames, or a controlled scene), **reprojection
  error at check points ≤ 0.5 m** *(initial target — validate)*.
- Detections from **≥2 cameras** render at correct floor-plan positions in the overlay.
- Site-config schema documented with the example.

## Data

A floor-plan image + camera reference frames. If no real multi-camera garage is available
yet, use a **controlled scene** (marked/measured floor, known points) to validate, and
caveat accordingly.

## Risks & notes

- Without real garage geometry, validation is limited — use a mock/controlled scene and
  document the gap.
- Planar-ground assumption breaks for tall vehicles; mitigate via the ground-contact point.

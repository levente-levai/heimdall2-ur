# Spike 3 — World Model: Floor Plan & Camera Calibration

**Status:** Not started · **Phase:** design-first (implementation follows design sign-off)
**Difficulty:** Moderate · **Depends on:** Spike 1
**Feeds:** Spike-2 Phase 2 (calibrated gate footage), Spikes 4/6, the app (navigation), and
the data-collection tool (issue #5 — **shared** site-config schema).

> Spike 3 is the **world model**: the metric site model + camera→floor-plan calibration that
> converts image pixels into floor-plan coordinates, producing **real-time world-frame
> position data**. It is the substrate every interior feature (occupancy, tracking) and every
> future sensor (BLE) resolves into. The first deliverable is the **agreed data model +
> calibration protocol + tool design**; implementation comes after sign-off.

---

## 1. Why a single homography is not enough

A 3×3 image↔ground homography assumes a **planar** floor, a **distortion-free** lens, and a
**single level**. All three break here:

- **Lens distortion** — normal cameras need radial/tangential or the **rational** model
  (`k1..k6`, a fractional-polynomial mapping); the **dome** is fisheye/omnidirectional and
  strongly non-linear.
- **Multi-level, non-planar** — a curved **ramp** connects floors; the ground is not one plane.
- **3D reasoning** — we want real **3D camera positions and viewing directions**.

**Decision.** Model each camera with **full intrinsics (incl. distortion / fisheye) + 3D
extrinsics**, model the floor as **piecewise surfaces** (per-level planes + tilted ramp planes),
and expose the runtime mapping as a **dense sampled ground↔image lookup (LUT)** that absorbs
residual non-linearity. A plain homography is only the planar/low-distortion special case.

---

## 2. Coordinate frames  *(decision: one 3D world frame + per-level surfaces)*

- **Site world frame** — one right-handed metric frame (metres), fixed origin/axes, **Z up**.
  Everything lives here: camera poses (3D), beacons (3D), floor surfaces, vehicle positions.
- **Level surfaces** — each level has a ground surface: a horizontal plane at some Z, plus
  **ramps as tilted planes** bridging levels. A floor-plan (x, y) maps to a world (X, Y, Z)
  through its level/surface.
- **Floor plan (2D) vs world (3D)** — the floor plan is the top-down drawing; the world model is
  3D. An explicit georeference (floor-plan pixel → world XY per level, via surveyed control
  points) ties them together.

---

## 3. Floor-plan / site data model

A lightweight **semantic + metric** map. Geometry is **stored as sampled polylines/points**;
arcs/splines are allowed only as *input convenience* and are sampled to polylines on entry.

```yaml
site: <name>
world_frame: { units: m, origin_note: "SW corner of level 0", z_up: true }
control_points:                       # surveyed known points → georeference + calibration
  - { id: cp1, world_xyz: [0,0,0], floorplan_px: [x,y], level: 0 }
levels:
  - id: 0
    surface: { type: plane, z: 0.0 }
    floor_plan: { image: floorplans/<site>-L0.png, scale_m_per_px: <s> }
  - id: -1
    surface: { type: plane, z: -3.0 }
    floor_plan: { image: floorplans/<site>-L-1.png, scale_m_per_px: <s> }
ramps:
  - id: ramp-0-to-1
    connects: [0, -1]
    surface: { type: tilted_plane, normal: [..], point: [..] }   # tilted plane (mesh = future)
    centerline_polyline: [ [x,y,z], ... ]                        # sampled (arc input allowed)
parking_bays:
  - id: L0-A07
    level: 0
    obb: { center: [x,y], size: [w,l], yaw_deg: <a> }            # oriented box (polygon = future)
    attrs: { size_capacity: mid, accessible: false, group: "acme-pool" }
    occupancy_sources: [camera]        # camera now; beacon later (see §8)
lanes:
  - id: lane-L0-main
    level: 0
    polyline: [ [x,y], ... ]           # sampled; arcs allowed as input, stored as polyline
    direction: one_way|two_way
    width_m: <w>
cameras: [ ... ]        # see §4
beacons: [ ... ]        # BLE — reserved, see §8
```

**Decisions baked in:** bays are **oriented boxes** (polygons deferred); geometry stored as
**polylines** (arc/spline input sampled on entry); ramps are **tilted planes**;
`occupancy_sources` is multi-source from day one (BLE-ready).

**Navigation is out of PoC scope.** Lanes/ramps are captured as **geometry** (physical layout,
needed by the world model and future routing), but route computation is an **app** feature —
the system delivers **position data**, not routes. Routes, if any, are stored per lot/entrance
(optionally per vehicle size) later.

**Future note — floor-plan authoring.** Entering/editing the floor plan will eventually want a
dedicated tool, likely a **simple 3D design UI** (place bays/lanes/cameras, set control points).
Not an immediate need, but the calibration tool's correspondence-picker (§6) is the natural seed
for it — design both with that convergence in mind.

---

## 4. Camera → world calibration data model

```yaml
- id: gate-1
  role: gate|interior|dome
  image_size: [1920, 1080]
  model_type: pinhole|rational|fisheye|omnidir      # dome → fisheye/omnidir (model TBD, see below)
  intrinsics: { fx: .., fy: .., cx: .., cy: .. }
  distortion: [ ... ]                               # model-specific (k1..k6 / fisheye k1..k4 / omnidir)
  extrinsics:
    rotation_quat: [w, x, y, z]                     # (or rodrigues)
    translation_m: [X, Y, Z]                        # 3D position
  view_direction_world: [dx, dy, dz]                # derived from rotation, stored for convenience
  applicable_surfaces: [level:0, ramp:ramp-0-to-1]  # which ground surface(s) this cam maps onto
  ground_map:                                       # dense LUT — "floor grid projected to the image"
    grid_spacing_m: 0.5                             # DEFAULT — configurable, tune experimentally
    interp: bilinear
    forward: <world_xy → image_uv samples>          # overlay/rendering
    inverse: <image_uv → world_xy samples>          # perception (detection pixel → floor point)
    storage: <site>/lut/gate-1.npz                  # npz sidecar
  coverage_polygon_m: [ [..], .. ]
  calibration: { date: .., method: checkerboard+pnp, reprojection_error_m: .., board: {...} }
```

**Notes.**
- `ground_map` is the "floor grid projected back to the image every ~0.5 m." Spacing is
  **configurable** (0.5 m is a starting default to tune); interpolation **bilinear**; stored as
  **npz** sidecars. It is *derived from* the parametric model but is the runtime representation
  because it is robust to any non-linearity and fast (`cv2.remap`-style). Store **both
  directions**; perception needs the **inverse** (pixel → floor).
- **image→world is only defined on a known surface** (ray ∩ ground). For off-ground points
  (vehicle roof) use the **ground-contact point** (bbox bottom-centre / mask base), per Spikes 4/6.
- **Dome cameras: tracking/coverage only — not LPR.** They exist in lots (and we have one), but
  plate reading is not a dome target; the gate/LPR path uses normal cameras. The dome lens model
  (fisheye vs omnidir) is decided once we characterise the actual lens.

---

## 5. Calibration protocol

1. **Intrinsics (desk/controlled).** Checkerboard, many poses → `cv2.calibrateCamera`
   (pinhole/rational) or `cv2.fisheye.calibrate` / `cv2.omnidir` (dome). One per lens/zoom.
2. **Extrinsics (in situ).** Checkerboard/markers at **surveyed floor points** (known world XYZ)
   → `cv2.solvePnP` → 3D pose. Or a large board laid flat at a known pose.
3. **Control-point survey.** Measure a few ground points in the world frame → georeference the
   floor plan + provide validation points.
4. **Ground-grid LUT build.** Sample the floor grid (configurable spacing) over each applicable
   surface; `projectPoints` (with distortion) → **forward** LUT; `undistortPoints` → ray → ∩
   surface → **inverse** LUT. Validate reprojection error at held-out control points.
5. **Dome/fisheye.** Fisheye/omnidir model; the LUT is essential (strongly non-linear); sector
   the coverage if a single fit is poor.
6. **Ramp.** Model as a **tilted plane** (from surveyed points); sample the grid onto it.
7. **Re-calibration triggers.** Camera moved/bumped, zoom changed, reprojection drift.

---

## 6. Calibration program (design)

An OpenCV-based Python tool, on the Spike-1 substrate:

- **Intrinsics** — board detection + `calibrateCamera` / `fisheye` / `omnidir`.
- **Extrinsics** — `solvePnP` + an **interactive correspondence picker** (image point ↔ known
  world/floor-plan point). *(Seed of the future floor-plan authoring UI, §3.)*
- **LUT generator + validator** — build forward/inverse maps; overlay reprojected grid + error
  heatmap at control points.
- **Writer** — emit into the **site-config** (the single schema, §8).
- **Runtime `WorldModel` API** (design here) — `image_to_ground(cam, uv) → world_xy`,
  `world_to_image(cam, xy) → uv`, surface selection, multi-camera fusion into the shared frame.

---

## 7. Runtime world model (design)

`WorldModel` loads a site-config and, per camera, does pixel→ground and ground→image (LUT-first,
parametric fallback) and fuses cameras into the shared world frame. Its **output is real-time (or
near-real-time) world-frame position data** for detected vehicles — the common substrate all
consumers (occupancy, tracking, and later BLE) read from. Navigation/routing is **not** part of it.

---

## 8. Designing around BLE (future — not implemented in Spike 3)

Context: **10 BLE beacons with 3-axis geomag sensors** at **bay centres**, giving three
independent vehicle signals — **camera**, **BLE RSSI ranging**, **geomag perturbation** — plus a
beacon **occupied/unoccupied** flag. Not built now, but the world model must not preclude them.

**Extension points baked in now:**
- **World frame is the fusion substrate** — camera, RSSI, geomag all resolve to the same 3D
  metric coordinates (why §2 mandates one 3D frame).
- **Beacons are anchors** — reserve `beacons[]`: `{ id, world_xyz, type: geomag, ... }`, known 3D
  positions, filled on arrival.
- **Per-beacon calibration slots** — reserve `beacon_calibration` (RSSI→distance map, geomag
  baseline), mirroring how cameras carry `ground_map`.
- **Occupancy is multi-source** (§3 `occupancy_sources`) — beacon occupancy *adds a source* to a
  bay; camera occupancy (Spike 4) and beacon occupancy reconcile, not collide.
- **Position/identity are fused estimates** in the world frame (foreshadows Spike-6) — a
  sensor-agnostic position type so RSSI/geomag contribute later.

**Explicit:** BLE is **out of scope** for Spike-3 implementation; **in scope** for the data-model
design (the schema reserves the slots so no rework is needed).

---

## 9. Scope split

- **Design phase (now):** §§2–8 agreed as the data model + protocol + tool design + BLE extension
  points. **Deliverable: this spec, signed off.** *(Done — decisions in §10.)*
- **Implementation phase (after sign-off):** the calibration program + `WorldModel` + validation,
  first on a **controlled/mock scene** (a measured floor + checkerboard) if no site is ready,
  producing a first calibrated site-config. Converges with the data-collection tool (issue #5).

---

## 10. Resolved design decisions

1. **World frame:** one 3D world frame + per-level surfaces. ✅
2. **Curves:** stored as **sampled polylines**; arc/spline input allowed but sampled on entry. A
   floor-plan **authoring UI** (simple 3D) is a noted future need, seeded by the correspondence picker.
3. **Bays:** **oriented boxes**; polygons deferred to a possible future.
4. **LUT:** grid spacing **configurable** (0.5 m default, to be tuned experimentally); **bilinear**;
   **npz** sidecar storage.
5. **Dome:** **tracking/coverage only, not LPR**; lens model (fisheye vs omnidir) decided once the
   actual lens is characterised. (We may not strictly need dome, but have one and they're common.)
6. **Ramp surface:** **tilted plane** for the PoC; meshes are a production-future.
7. **Navigation/routing:** **out of PoC scope** — the system delivers **position data**; routing is
   an app feature. Lanes/ramps are still captured as geometry.
8. **Single schema:** the calibration tool collects the site-config that **all** other systems
   depend on — one site schema, shared with the data-collection tool (issue #5) and Spikes 4/6.

**Deferred / experimental:** LUT spacing (tune), dome lens model (pending hardware), floor-plan
authoring UI, polygon bays, ramp mesh, navigation/routing (app).

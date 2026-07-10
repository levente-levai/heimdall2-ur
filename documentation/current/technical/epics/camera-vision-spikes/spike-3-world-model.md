# Spike 3 — World Model: Floor Plan & Camera Calibration

**Status:** Implemented for controlled/mock scene · **Phase:** implementation review
**Difficulty:** Moderate · **Depends on:** Spike 1
**Feeds:** Spike-2 Phase 2 (calibrated gate footage), Spikes 4/6, the app (navigation), and
the data-collection tool (issue #5 — **shared** site-config schema).

> Spike 3 is the **world model**: the metric site model + camera→floor-plan calibration that
> converts image pixels into floor-plan coordinates, producing **real-time world-frame
> position data**. It is the substrate every interior feature (occupancy, tracking) and every
> future sensor (BLE) resolves into. The design is signed off and the first implementation
> now exists: typed site-config, calibration helpers/CLI, dense `.npz` LUTs, runtime
> `WorldModel`, pipeline projection stage, and a no-hardware mock-scene acceptance report.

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
    footprint_polygon: [ [x,y], ... ]                            # XY area where this ramp applies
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
    inverse_spacing_px: 8.0                         # pixel sampling for inverse LUT cache
    interp: bilinear
    forward: <world_xy → image_uv samples>          # overlay/rendering
    inverse: <image_uv → world_xy samples>          # perception (detection pixel → floor point)
    storage: <site>/lut/gate-1.npz                  # npz sidecar
  coverage_polygon_m: [ [..], .. ]
  calibration: { date: .., method: checkerboard+pnp, reprojection_error_m: .., board: {...} }
```

**Notes.**
- `ground_map` is the "floor grid projected back to the image every ~0.5 m." Spacing is
  **configurable** (0.5 m is a starting default to tune); inverse image sampling has its own
  `inverse_spacing_px`; interpolation **bilinear**; stored as **npz** sidecars. It is *derived
  from* the parametric model and kept as a fast dense cache for overlays/bulk operations. Store
  **both directions**: forward samples world XY → image UV, while the inverse cache samples
  image UV → ground for dense consumers.
- **image→world is only defined on a known surface** (ray ∩ ground). For off-ground points
  (vehicle roof) use the **ground-contact point** (bbox bottom-centre / mask base), per Spikes 4/6.
- **Dome cameras: tracking/coverage only — not LPR.** They exist in lots (and we have one), but
  plate reading is not a dome target; the gate/LPR path uses normal cameras. The dome lens model
  (fisheye vs omnidir) is decided once we characterise the actual lens.
- **Implementation convention.** `rotation_rodrigues` / `rotation_quat` are world→camera
  rotations. `translation_m` is the camera centre in world metres (the OpenCV `tvec` is derived
  internally as `-R @ camera_position_world`). This keeps the site-config human-readable while
  preserving exact OpenCV projection/PnP semantics.

---

## 5. Calibration protocol

1. **Intrinsics (desk/controlled).** Checkerboard, many poses → `cv2.calibrateCamera`
   (pinhole/rational) or `cv2.fisheye.calibrate` / `cv2.omnidir` (dome). One per lens/zoom.
2. **Extrinsics (in situ).** Checkerboard/markers at **surveyed floor points** (known world XYZ)
   → `cv2.solvePnP` → 3D pose. Or a large board laid flat at a known pose.
3. **Control-point survey.** Measure a few ground points in the world frame → georeference the
   floor plan + provide validation points.
4. **Ground-grid LUT build.** Sample the floor grid (configurable spacing) over each applicable
   surface; `projectPoints` (with distortion) → **forward** LUT. The inverse LUT samples image
   pixels at `inverse_spacing_px` and uses the same surface resolver as `WorldModel`: ramp
   footprints win first, otherwise the applicable level plane is used. Validate reprojection and
   LUT interpolation error at held-out control points.
5. **Dome/fisheye.** Fisheye/omnidir model; the LUT is essential (strongly non-linear); sector
   the coverage if a single fit is poor.
6. **Ramp.** Model as a **tilted plane** (from surveyed points); sample the grid onto it.
7. **Re-calibration triggers.** Camera moved/bumped, zoom changed, reprojection drift.

---

## 6. Calibration program

An OpenCV-based Python tool now ships as `heimdall-calibrate`:

- `intrinsics` — calibrates pinhole/rational/fisheye intrinsics from checkerboard point arrays.
- `solve-extrinsics` — solves `solvePnP` from image↔world correspondences and reports
  reprojection error.
- `build-lut` — writes the dense `.npz` ground-map sidecar for a site-config camera.
- `validate` — reports reprojection and world→image→world round-trip error.
- `pick-correspondences` — OpenCV-assisted manual image-point picker that writes a
  correspondence template. This is deliberately small, but it is the seed for future floor-plan
  authoring.

Example no-hardware flow:

```bash
heimdall-calibrate solve-extrinsics \
  --correspondences data/local/site/correspondences.yaml \
  --intrinsics-yaml data/local/site/intrinsics.yaml \
  --output data/local/site/extrinsics.yaml

heimdall-calibrate build-lut \
  --site-config config/sites/<site>.yaml \
  --camera-id gate-1 \
  --output data/local/site/lut/gate-1.npz

heimdall-calibrate validate \
  --site-config config/sites/<site>.yaml \
  --camera-id gate-1 \
  --correspondences data/local/site/heldout-correspondences.yaml
```

---

## 7. Runtime world model

`WorldModel` loads a site-config and, per camera, does pixel→ground and ground→image in the
shared world frame. Its **output is real-time (or near-real-time) world-frame position data** for
detected vehicles — the common substrate all consumers (occupancy, tracking, and later BLE) read
from. Navigation/routing is **not** part of it.

Implemented API surface:

- `WorldModel.load(site_config_path)` — load the shared site-config and any relative `.npz`
  LUT sidecars.
- `image_to_ground(camera_id, uv, surface_hint=None)` — returns a `GroundProjection`
  (`world_xyz`, `world_xy`, `surface_id`, `method`). Point queries use the exact parametric
  ray/surface intersection and report `method="parametric"`; the inverse LUT remains a dense
  interpolated cache for bulk consumers and direct `GroundLUT` use.
- `world_to_image(camera_id, xy, surface_hint=None)` — returns image UV for overlays and
  validation. XY inputs use the forward LUT fast path when present, then fall back to exact
  projection after resolving the applicable surface.
- `world_point_to_image(camera_id, world_xyz)` — projects an explicit 3D world point directly
  through the camera model. This bypasses LUTs and surface resolution, so it is the correct API
  when the caller already knows Z.
- `project_detection_ground_point(camera_id, bbox_xyxy)` — uses bbox bottom-centre as the
  ground-contact point for Spike 4/6 consumers.
- `WorldProjectionStage` — optional pipeline stage enabled from run config by reference:

```yaml
world:
  site_config_path: config/sites/<site>.yaml
  source_to_camera:
    rtsp-gate-1: gate-1
```

The run config references a site-config path and source→camera mapping only; it does **not**
embed the site schema.

**Surface selection.** `surface_hint` pins a camera ray or XY point to one applicable surface.
Without a hint, `WorldModel` intersects all surfaces applicable to the camera and uses the shared
`SurfaceResolver`: an XY inside a ramp `footprint_polygon` resolves to that ramp; otherwise a
single applicable level plane resolves to the level. Multiple applicable level planes require an
explicit 3D point (`world_point_to_image`) or a hint, and a ramp-only camera returns `None` for XY
outside the ramp footprint. This handles cameras spanning a flat level and ramp without
numerically inverting the forward LUT.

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

- **Design phase:** §§2–8 agreed as the data model + protocol + tool design + BLE extension
  points. **Deliverable: this spec, signed off.** *(Done — decisions in §10.)*
- **Implementation phase:** calibration program + `WorldModel` + validation on a
  **controlled/mock scene**. *(Done for no-hardware mock acceptance; real site calibration waits
  on #7 hardware characterization and #8 site/legal readiness.)*

Implemented files:

- `src/heimdall_vision/world/site_config.py` — shared site-config schema.
- `src/heimdall_vision/world/geometry.py` — OBBs, polylines, planes, tilted planes, ray
  intersections.
- `src/heimdall_vision/world/surface_resolution.py` — shared XY surface resolver used by runtime
  projection and LUT generation.
- `src/heimdall_vision/world/camera.py` — pinhole/rational/fisheye projection and image rays;
  `omnidir` is explicitly deferred because it needs OpenCV contrib.
- `src/heimdall_vision/world/calibration.py` — intrinsics calibration, correspondence YAML,
  PnP extrinsics, reprojection validation.
- `src/heimdall_vision/world/lut.py` — forward LUT and parametric inverse-LUT cache, stored as
  `.npz`.
- `src/heimdall_vision/world/model.py` and `src/heimdall_vision/world/stages.py` — runtime
  `WorldModel` and pipeline stage.
- `src/heimdall_vision/calibration_cli.py` — `heimdall-calibrate`.
- `scripts/spike3_world_model_eval.py` and
  `reports/spike-3-world-model-report.md` — no-hardware acceptance.

Mock acceptance metrics:

| Camera | Model | Noise sigma px | Max reproj px | Max parametric world m | Max LUT interp m |
|---|---:|---:|---:|---:|---:|
| mock-pinhole | pinhole | 0.00 | 0.00000000 | 0.00000000 | 0.00054110 |
| mock-fisheye | fisheye | 0.00 | 0.00000000 | 0.00000000 | 0.00051072 |
| mock-pinhole | pinhole | 0.30 | 0.50659943 | 0.00705032 | 0.00055826 |
| mock-fisheye | fisheye | 0.30 | 0.54438507 | 0.01264410 | 0.00055635 |

These are intentionally tighter than the real-site target (~0.3 m). The mock scene now covers a
level plus tilted ramp, noiseless self-consistency, and a noisy correspondence variant. It
validates the review steer: exact point queries are parametric, while inverse LUTs are
interpolated caches with their own bounded error.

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

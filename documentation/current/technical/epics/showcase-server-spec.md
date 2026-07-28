# Showcase / Field-Test Server — Formal Spec

**Status:** Ready for implementation. **Implementer:** Codex (self-contained — do not assume
context beyond this document and the cited files).
**Deliverable:** a small standalone **live-demo + data-capture server** for camera field tests,
plus its build/launch tooling. Dockerised, single service, **no authentication** (lab equipment).

---

## 0. Context (read first — no prior knowledge assumed)

**Heimdall** is a camera-based parking-lot system (vehicle detection, licence-plate recognition,
world-model calibration). This spec is **not** part of the reviewed vision pipeline — it is a
throwaway-grade **showcase** tool: point it at two live IP cameras, see detections + plate reads
overlaid, and record the streams while noting where the cameras were placed. It exists to get
**real data and a live demo** with hardware we now have on hand.

**Hardware (confirmed, on the LAN):**
- 2× **Hikvision DS-2CD2T66G2-2I** bullet cameras — 6 MP, 4 mm lens, activated. Assume identical.
- A Cisco CBS350-8FP PoE switch; a Wi-Fi AP acting as **DHCP server** on a **dedicated network**.
  Camera IPs are DHCP and **not known in advance** → the server must auto-detect them.
- The host is an **ARM64 (aarch64)** machine ("the GB10") with Docker 29 + Compose v5 and ffmpeg 6.1.

**Each Hikvision camera exposes** (HTTP **digest** auth, user `admin` + a password we set):
- **ISAPI JPEG snapshot:** `GET http://<host>/ISAPI/Streaming/channels/<ch>/picture` — `<ch>` =
  `101` (main, 6 MP) or `102` (sub, low-res). Returns one JPEG. **Used for preview + inference.**
- **RTSP:** `rtsp://<user>:<pass>@<host>:554/Streaming/Channels/<ch>` (`101` main / `102` sub).
  **Used for recording only.**

**Reusable code already in this repo** (signatures verified against the tree — reuse, don't rewrite):
- `from heimdall_vision.models import UltralyticsVehicleDetector, FastAlprPlateReader, VehicleDetectionResult, PlateRead`
  - `UltralyticsVehicleDetector(model_path=..., confidence_threshold=..., device=...).detect(image: np.ndarray) -> list[VehicleDetectionResult]`
  - `FastAlprPlateReader(confidence_threshold=..., device=..., options=...).read(image: np.ndarray, vehicles: Sequence[VehicleDetectionResult] = ()) -> list[PlateRead]`
- `from heimdall_vision.output.overlay import OverlayRenderer` — `render(context: FrameContext) -> np.ndarray`.
  Build a `FrameContext` from `heimdall_vision.pipeline` (`Frame`, `FrameContext`, `Detection`) and let it draw.
- `from heimdall_vision.gate.access import hash_plate_text` — `hash_plate_text(text, *, salt) -> str` for any **saved** plate text.
- `scripts/discover_cameras.py` — LAN camera discovery; importable functions `arp_table()`, `onvif_discover()`,
  `sadp_listen(seconds)` (Hikvision SADP; an **active** probe finds cameras even on a different subnet).
  Refactor the reusable parts into `heimdall_vision.showcase.discovery` (keep the CLI working).

**Performance reality:** FastALPR runs on **CPU** (~0.8–1 fps for a full frame with a few vehicles);
YOLO can use GPU natively but the container is **CPU-only** (see §11). So the demo is **"grab a frame,
annotate, show it"** on a poll — not real-time video. Design around that; do not attempt live video inference.

---

## 1. Requirements

**MUST**
- M1. **Two camera panels** in one HTML page, each auto-refreshing its image.
- M2. **Overlay on/off** per camera — off = raw snapshot, on = vehicle boxes + plate reads.
- M3. **Record on/off** per camera — writes that camera's RTSP stream to a file; independent of preview.
  A **"record both / stop both"** button starts/stops **both** cameras at once. **Maximising stream
  synchronisation is a primary objective** — the two captures must start as simultaneously as possible and
  the real per-camera start times are recorded to millisecond precision (§4.1).
  **Save** writes the resulting filenames into `experiment.json`, so paired files are known **explicitly**.
- M4. **Experiment metadata** editable in the UI, written to JSON on **Save** (schema §7): experiment
  **name**, per-camera `position (x,y,z in metres)` + `direction (alpha,beta in degrees)` + `remark`, common `datetime`
  (+ a **"now"** button) and `description`. `description` and each `remark` are **multiline**. The
  **Save** button sits **beside the global metadata at the top** (not at the bottom).
- M5. **Experiment directory** chosen in the UI; the metadata file and (if enabled) recordings land there.
- M6. **Camera autodetect** — the server finds the cameras on the LAN (reusing the discovery code); the
  UI picks which detected camera is Camera 1 / Camera 2. `showcase.env` may pin hosts as an override.
- M7. **Human name → filename slug** (§7.1): the experiment name is normalised and used to name recordings.
- M8. **UI in Hungarian** — all labels and user-facing strings are Hungarian (JSON keys and the API stay
  English). The height field is labelled **"Magasság (z)"**; the underlying data key is still `z`.

**NICE (only if MUST is solid and the camera API makes it trivial)**
- N3. Resolution/stream selector — main (101) vs sub (102) per camera.
- N4. A faster MJPEG preview (vs snapshot poll) for aiming.

**NON-GOALS:** calibration/world coordinates, occupancy, the CVAT/annotation pipeline, multi-user,
persistence beyond metadata+recordings, ≥3 cameras, and **any authentication/authorization whatsoever**
(§14). This is lab equipment; **do not overengineer it.**

---

## 2. Architecture

```
 Browser (one HTML page served by the server)
   │  HTTP (one origin — no CORS)
   ▼
 heimdall-showcase  (FastAPI + uvicorn, single service, single container)
   ├─ GET /                       → the single-page UI (served by FastAPI)
   ├─ preview/inference           → HTTP GET camera ISAPI JPEG (digest) → [optional] YOLO+FastALPR → overlay → JPEG
   ├─ recording                   → ffmpeg -rtsp_transport tcp -i <rtsp> -c copy   (subprocess per camera)
   ├─ autodetect                  → reuse discovery (SADP/ONVIF/ARP)
   └─ metadata                    → write experiment.json to <experiment-dir>
```

Decisions: **preview + inference use the ISAPI JPEG snapshot** (no RTSP decode → robust on a field
laptop); **recording uses RTSP `-c copy`** (no re-encode, full quality, low CPU); the **single HTML file
is served by FastAPI at `/`** (one origin, no CORS); **inference is on demand** (only when a panel's
overlay is on and it polls) on a **downscaled** frame.

---

## 3. HTTP API

| Method | Path | Behaviour |
|---|---|---|
| GET | `/` | the single-page UI (§8) |
| GET | `/api/cameras` | `[{id, host, connected, stream}]` for the two configured/selected cameras |
| GET | `/api/discover` | run discovery, return `[{host, mac, model, activated}]` candidates |
| POST | `/api/cameras/select` | `{camera_1_host, camera_2_host}` — assign detected hosts to slots |
| GET | `/api/cameras/{id}/frame?annotate=0\|1&stream=sub\|main` | JPEG: fetch ISAPI snapshot; if `annotate=1`, run YOLO+FastALPR and overlay. **The poll endpoint.** |
| GET | `/api/recording` | `{camera-1:{recording,file}, camera-2:{...}}` |
| POST | `/api/cameras/{id}/recording` | `{enabled: bool}` → start/stop ffmpeg for that camera |
| POST | `/api/experiment` | body = metadata (§7) → validate, write `<dir>/experiment.json`, return `{path}` |

`/frame?annotate=1`: ISAPI JPEG → `cv2.imdecode` → downscale (long side ≤ ~1280) → `UltralyticsVehicleDetector.detect`
→ `FastAlprPlateReader.read` → build `FrameContext` with `Detection`s → `OverlayRenderer.render` → `cv2.imencode` JPEG.
Plate text may appear in the **on-screen** overlay (ephemeral); it is **never burned into recordings** and
never written to disk un-hashed (recordings are raw RTSP; overlays are display-only).

---

## 4. Recording

- One `ffmpeg` subprocess per recording camera:
  `ffmpeg -rtsp_transport tcp -i <rtsp-main> -c copy -f mp4 -movflags +frag_keyframe+empty_moov <path>`.
  Start = spawn; stop = `SIGINT` (clean finalise), then reap.
- **Crash-safe output is mandatory — do not use `+faststart`.** `+faststart` writes the `moov` atom only
  at the end, so any abrupt death (container stop, crash, power loss) leaves an **unplayable file and the
  entire recording is lost**. Measured on a SIGKILL 15 s into a realtime 720p capture: `+faststart` →
  2.36 MB on disk, **unreadable**; `+frag_keyframe+empty_moov` → recovered; `.mkv` → recovered. Field
  footage is unrepeatable, so use the fragmented form (or matroska).
- Output path: `<experiment-dir>/<name_slug>__<camera-id>__<start-ts>.mp4`, where `<start-ts>` is UTC
  ISO-8601 with `:` and `.` removed, **including milliseconds**:
  `strftime('%Y-%m-%dT%H%M%S') + f'{ms:03d}' + 'Z'` → e.g. `2026-07-11T090012482Z`. Milliseconds also
  keep a rapid stop/restart within the same second from colliding.

### 4.1 Stream synchronisation — a primary objective

The two recordings must line up as closely as possible so the footage is usable for cross-camera work.
Three separate mechanisms, in order of importance:

1. **Start both captures as simultaneously as possible.** `POST /api/recording` (record-both) must
   **spawn both ffmpeg processes concurrently** — e.g. start both threads/subprocesses and only then
   wait — never open one RTSP session, wait for it, then open the second. Sequential start is the single
   largest avoidable offset.
2. **Record the *actual* per-camera start time to millisecond precision** (§5). A record-both start
   assigns one shared **`pair_id`** (used in both filenames), but each camera additionally stores its
   **own measured `started_at`**. This is deliberate: a single nominal timestamp on both files would
   *hide* the residual offset — storing the real per-camera times means the true delta is **known and
   correctable in post**. Never fabricate identical `started_at` values.
3. **Keep the camera clocks NTP-synced** (both cameras to the same source). With synced clocks, the RTSP
   RTCP sender reports carry usable wall-clock references, which is what makes genuine frame-accurate
   alignment possible later. Worth setting once in the camera web UI.

- **Explicit pairing does not rely on the timestamp.** Which files belong together is recorded
  **explicitly** in `experiment.json` (§5) — the shared `pair_id` plus each camera's `recordings[]`
  entry. The filename timestamp is a convenience for sorting/grouping on disk, not the source of truth.
- **Create the experiment directory (`mkdir -p`) at recording START**, not only at Save — recording begins
  long before Save is clicked, and a missing directory means ffmpeg cannot open its output and the capture
  silently never happens. Note the compose volume will otherwise have Docker auto-create a **root-owned**
  host directory, which can then block writes from the container user; create it in the build/launch
  script with sane ownership.
- **Recording state must reflect actual process liveness, not "we spawned it."** `GET /api/recording`
  must `proc.poll()` each subprocess. If one exited **without** a stop request (camera lost PoE/Wi-Fi,
  RTSP timeout, network blip), mark that capture **`failed`** — a state visibly distinct from `stopped` —
  stamp the real `stopped_at`, and keep the entry in the capture log. Otherwise the UI keeps showing a red
  ● FELVÉTEL while nothing is being written, and the loss is discovered only after the session, when it is
  unrecoverable.
- Recording is **independent** of preview/inference (different stream, no decode). Track state per camera; reflect it in `/api/recording` and the UI (red indicator, plus a distinct **failed** indicator).

---

## 5. Experiment metadata JSON

Written to `<experiment-dir>/experiment.json` on **Save**. Human-entered ballpark figures.

```json
{
  "schema": "heimdall.showcase.experiment/v1",
  "saved_at": "2026-07-11T08:32:10+02:00",
  "experiment": {
    "name": "Office Lot — Gate Camera Trial",
    "name_slug": "office_lot_gate_camera_trial",
    "datetime": "2026-07-11T09:00:00+02:00",
    "description": "office lot, gate camera at entrance, sunny"
  },
  "cameras": {
    "camera-1": {
      "source_host": "192.168.50.41",
      "position_m":    [0.0, 0.0, 2.7],
      "direction_deg": { "alpha": 90, "beta": -20 },
      "remark": "gate cam, facing the ramp entrance",
      "recordings": [
        {
          "file": "office_lot_gate_camera_trial__camera-1__2026-07-11T090012482Z.mp4",
          "pair_id": "2026-07-11T090012482Z",
          "started_at": "2026-07-11T09:00:12.482Z",
          "stopped_at": "2026-07-11T09:07:41.203Z"
        }
      ]
    },
    "camera-2": { "...": "same shape; same pair_id, its own measured started_at" }
  }
}
```

- `position_m = [x, y, z]` — x,y on the floor, z = mount height, all in **metres** (ballpark). The UI
  shows the unit **`m`** after each field.
- `direction_deg` — in **degrees** (user-facing and stored). `alpha` = azimuth in the x,y plane,
  `[0, 360)`. `beta` = elevation from horizontal, `[-90, 90]`, **negative = tilted down**. The UI shows
  **`°`** after each field.
- **No credentials in the file** (`source_host` only).
- **`recordings[]` is how paired files are identified — this is the whole point.** The server tracks every
  capture made during the session; **Save writes the actual filenames into the metadata**, so which two
  files belong together is recorded *explicitly* rather than inferred from filenames. Entries sharing a
  **`pair_id`** were started by one record-both action. A list (not a single field) because a session
  routinely contains several start/stop cycles. A `pair_id` that appears for only one camera means a
  deliberate solo capture, not a missing twin. Omit/leave empty if that camera never recorded.
- `started_at` / `stopped_at` are the **measured** UTC times for that camera, **millisecond precision**.
  Both cameras of a pair share `pair_id` but keep their **own** `started_at` — the residual offset is
  data we want, not something to paper over (§4.1).
- `description` and each camera `remark` are **multiline** free text (JSON strings may contain `\n`).
- *(Future: `(position, alpha, beta)` ≈ Spike-3 camera extrinsics; a converter is out of scope here.)*

### 5.1 Name → slug

Unicode NFKD de-accent (`Kávézó → kavezo`), lowercase, non-alphanumerics → `_`, collapse repeated `_`,
strip leading/trailing `_`. Empty → `experiment`.

---

## 6. Single-page UI — mockup

Vanilla JS, no framework, no build step. One self-contained `ui.html` served at `/`. Each panel
`setInterval`-polls `/api/cameras/{id}/frame?annotate=<toggle>`; toggles POST recording; Save gathers the
form → POST `/api/experiment`. **A clean, modern, restrained look — do not over-design.**

**All UI labels/strings are Hungarian (M8).** Save sits **at the top**, beside the global metadata;
the global `description` is a **larger** multiline textarea and each camera `remark` is multiline too; a
**"record both / stop both"** button toggles both cameras' recording; the height field reads
**"Magasság (z)"** (data key `z`). Positions are in **metres** and angles in **degrees**, with the unit
(`m` / `°`) shown **after** each field. The page uses the **full available width** (no fixed max-width).

**Wireframe** (Hungarian labels; the openable reference is the mockup file below)
```
┌──────────────── Heimdall — Terepi bemutató ──────────────────  [ Mentés ] ─┐
│ Név [ Office Lot — Gate Trial ]    Célkönyvtár [ /data/experiments/... ]    │
│ Időpont [ 2026-07-11T09:00 ] (Most)    Leírás [ ..... többsoros ..... ]     │
│                                       [ Mindkét kamera felvétele ]          │
├──────────────── 1. kamera ─────────────────┬────────── 2. kamera ──────────┤
│ Kamera címe [192.168.50.41 ▾] (Keresés)    │ Kamera címe [192.168.50.42 ▾] │
│ ┌────────── élőkép (auto-frissül) ───────┐ │ ┌────────── élőkép ─────────┐ │
│ └────────────────────────────────────────┘ │ └───────────────────────────┘ │
│ [x] Jelölések  [ ] ● FELVÉTEL  Felbontás(al│fő) │ [ ] Jelölések [x] FELVÉTEL │
│ x[0.0]m y[0.0]m  Magasság(z)[2.7]m   Irány α[90]°  Dőlés β[-20]°            │
│ Megjegyzés [ ..... többsoros ..... ]        │ Megjegyzés [ ............. ]  │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Reference HTML mockup:** [`showcase-ui-mockup.html`](showcase-ui-mockup.html), beside this spec —
open it in a browser to see the intended two-camera layout. **The element ids/classes in that file
are the contract**; the shipped page is `src/heimdall_vision/showcase/ui.html` (§9), with the JS wired
per §3 (poll `/api/cameras/{id}/frame`, toggle recording, POST `/api/experiment`). The mockup is
layout-only (both panels spelled out, placeholder previews, the `now` button stubbed).

---

## 7. Configuration — `showcase.env`

A file `showcase.env` at the **project root** (git-ignored; contains the camera password). A committed
`showcase.env.example` documents it. All server config comes from these env vars:

```bash
# showcase.env  (copy from showcase.env.example; DO NOT COMMIT)
HEIMDALL_SHOWCASE_DATA_DIR=/data/experiments        # default experiment root (UI pre-fills)
HEIMDALL_SHOWCASE_CAMERA_USER=admin                 # same user for both cameras
HEIMDALL_SHOWCASE_CAMERA_PASSWORD=change-me         # same password for both cameras
HEIMDALL_SHOWCASE_CAM1_HOST=                        # optional: pin, else autodetect
HEIMDALL_SHOWCASE_CAM2_HOST=
HEIMDALL_SHOWCASE_PORT=8000                          # host-accessible port; the server binds 0.0.0.0:PORT
HEIMDALL_SHOWCASE_INFER_STREAM=sub                  # sub|main for the annotate path
HEIMDALL_SHOWCASE_POLL_MS=1500                       # UI frame poll interval
HEIMDALL_SHOWCASE_YOLO_MODEL=yolo11n.pt
HEIMDALL_PLATE_HASH_SALT=change-me                   # reused; for any saved plate text
```

Single shared camera password by design (both cameras identical).

---

## 8. Tooling — build & launch (MUST)

Two scripts at the **project root**, both `set -euo pipefail`, both with `--help` (usage + examples +
**sequencing**). A throwaway **`.deployment/`** directory (git-ignored) holds the ready-to-run bundle,
**recreated on every build**.

### `build-showcase.sh`
1. `--help`: usage, examples, and "run this **before** `launch-showcase.sh`".
2. Preconditions: `docker` present; **`showcase.env` exists** (else fail with: "copy `showcase.env.example`
   → `showcase.env` and fill in the camera password").
3. **Recreate `.deployment/` from scratch** (`rm -rf .deployment && mkdir .deployment`).
4. Build the Docker image **from scratch by default**: `docker build --pull --no-cache -t heimdall-showcase:local .`.
   The image bakes in `src/` (`COPY src ./src` + `pip install .`), so a reused layer can ship stale code to
   the field while the build log reassuringly prints `CACHED`. The rebuild costs minutes (arm64
   torch/ultralytics) and buys certainty that the launched image matches the working tree. A `--cached`
   flag opts into layer reuse for local iteration only, and warns that it must not be used for a field build.
   Record `build_mode` and the resulting `image_id` in `build-info.txt` so a bundle is auditable after the fact.
5. Emit into `.deployment/`: a rendered `docker-compose.yml` (§11), a copy of `showcase.env`, and a
   `build-info.txt` (UTC time, `git rev-parse --short HEAD`, image tag).
6. Print the next step: "now run `./launch-showcase.sh`".

### `launch-showcase.sh`
1. `--help`: usage, examples, sequencing.
2. **If `.deployment/` is missing → fail explicitly**, e.g.:
   `ERROR: .deployment/ not found — run ./build-showcase.sh first (it builds the image and stages the
   launch bundle).` Exit non-zero.
3. `docker compose -f .deployment/docker-compose.yml up` (add a `--detach`/`-d` option), then print
   `UI: http://<host>:${HEIMDALL_SHOWCASE_PORT}/`. The port comes from `showcase.env` — never hard-coded.

Both scripts must show worked examples in `--help`, e.g.:
```
  ./build-showcase.sh              # build image + stage .deployment/
  ./launch-showcase.sh             # run it (foreground)
  ./launch-showcase.sh --detach    # run detached
```

`.gitignore` additions (in this spec's commit): `.deployment/`, `showcase.env`.

---

## 9. Repo layout

```
src/heimdall_vision/showcase/
  __init__.py
  server.py         # FastAPI app `app` + `main()`; serves ui.html and the API
  cameras.py        # ISAPI snapshot (digest), RTSP URLs, autodetect (reuse discovery)
  inference.py      # reuse UltralyticsVehicleDetector + FastAlprPlateReader + OverlayRenderer
  recording.py      # ffmpeg subprocess lifecycle
  discovery.py      # reusable parts factored out of scripts/discover_cameras.py
  ui.html           # the single page
Dockerfile
build-showcase.sh  launch-showcase.sh  showcase.env.example   # project root
.deployment/       # git-ignored, throwaway (created by build-showcase.sh)
```

New optional dependency extra `showcase = ["fastapi", "uvicorn[standard]", "requests"]`; inference uses
the existing `ml` extra (Ultralytics + FastALPR). Console entry: `heimdall-showcase = "heimdall_vision.showcase.server:main"`.

---

## 10. Docker (single container)

- **One image, one service.** FastAPI/uvicorn serves UI **and** API. No nginx, no CORS.
- **`network_mode: host` — required.** Autodetect uses L2 broadcast (ARP/ONVIF/SADP); a bridged/NAT
  container sees nothing. Host networking also makes camera ISAPI/RTSP directly reachable.
- **Port:** the server binds `0.0.0.0:${HEIMDALL_SHOWCASE_PORT}` (uvicorn `--port`) — **never a
  hard-coded port**. With host networking that bind port is the host-accessible port directly.
- **Volume:** `${HEIMDALL_SHOWCASE_DATA_DIR}:${HEIMDALL_SHOWCASE_DATA_DIR}` (recordings + metadata persist
  on host); optionally mount a models dir so YOLO weights aren't re-downloaded.
- **Model weights must be pre-provisioned — assume the field network has NO internet.** Ultralytics
  downloads `yolo11n.pt` when absent and FastALPR downloads its ONNX models on first use; both succeed at
  the desk and fail on-site. **Bake the weights into the image or mount a models dir**, and verify by
  starting the container with internet access blocked.
- **CPU-only.** Base `python:3.12-slim` (arm64) + `apt-get install -y ffmpeg` + `pip install .[ml,showcase]`
  with a **CPU torch wheel**. Do **not** attempt GPU passthrough — the docker nvidia runtime is not
  registered on this host and the native GPU torch is a special `+cu130` build; GPU-in-container is a
  documented later task, not part of this deliverable. (If snappier inference is wanted on the day, the
  same app also runs natively in a venv with the GPU — but the Docker image is the deliverable.)
- `docker-compose.yml` sets `network_mode: host`, `env_file: showcase.env`, the volume, and the image.

---

## 11. Milestones (each independently demoable)

1. Autodetect + server skeleton + `/` (ui.html) + `/frame?annotate=0` (raw ISAPI snapshot) → **two live raw views**.
2. `annotate=1` (wire in YOLO + FastALPR + OverlayRenderer) → **the showcase**.
3. Recording start/stop (ffmpeg) + name→slug → **capture**.
4. Metadata form + Save → **experiment.json**.
5. `build-showcase.sh` / `launch-showcase.sh` / Dockerfile / compose → **one-command build+launch**.
6. Only if time: N3 stream selector, N4 MJPEG.

---

## 12. Risks & notes

- FastALPR is CPU-bound → keep the annotate poll ≥ ~1.5 s and infer on the **sub-stream**; record the main stream.
- ISAPI uses **digest** auth → `requests.auth.HTTPDigestAuth`.
- Cameras may be on a **different subnet** than the host when first seen (DHCP/static) — the SADP **active
  probe** still finds them; the UI shows detected hosts even if not yet routable, with a hint.
- 6 MP main-stream JPEGs are large → always downscale before inference.
- A camera going offline must not crash the server — per-request try/except, show a placeholder frame.

---

## 13. Acceptance criteria (Definition of done)

- `./build-showcase.sh --help` and `./launch-showcase.sh --help` print usage + examples + sequencing.
- `./build-showcase.sh` builds the image and (re)creates `.deployment/`; fails clearly if `showcase.env` is absent.
- `./launch-showcase.sh` fails clearly (with the "run build first" tip) when `.deployment/` is absent; otherwise launches.
- UI at `http://<host>:<port>/` shows two panels; autodetect (or env hosts) populates the camera selectors.
- Overlay toggle switches raw ↔ annotated (vehicle boxes + plate reads) per camera.
- Recording toggle writes an `.mp4` (ffmpeg `-c copy`) into the experiment dir, named with the slug.
- **Save** writes a schema-valid `experiment.json` (§5).
- **No authentication anywhere.**
- Runs in the CPU-only container on the ARM64 host via the two scripts.
- New `showcase` module passes `ruff` + `mypy`; a **smoke test** with a **mocked** ISAPI snapshot + fake
  models (reuse `heimdall_vision.models.FakeVehicleDetector/FakePlateReader`) so CI needs no camera/GPU.

---

## 14. Explicitly OUT — authentication / authorization

**No auth. None.** No login, tokens, users, TLS, RBAC, or "just in case" middleware. Lab equipment on a
private, dedicated network — anyone who reaches the port uses it, by design. Isolation is the network's
job, not this tool's. **Do not overengineer.**

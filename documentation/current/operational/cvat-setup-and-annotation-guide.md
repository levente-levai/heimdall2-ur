# CVAT — Setup & Annotation Guide

Operational guide for standing up CVAT self-hosted and doing Heimdall's annotation work:
**licence plates (text + geometry)**, **vehicle bounding boxes**, and **vehicle masks**.

Audience: whoever runs the annotation pass (you, or someone you instruct). Assumes no
recent CVAT experience.

---

## 0. Read first — the ARM64 constraint

The GB10 is **aarch64**. As verified on 2026-07-10 against the Docker Hub API:

| Image | Published architectures |
|---|---|
| `cvat/server`, `cvat/ui` | **amd64 only** |
| `postgres`, `redis`, `clickhouse/clickhouse-server`, `openpolicyagent/opa`, `traefik`, `grafana/grafana-oss` | amd64 **+ arm64** |

So a plain `docker compose up -d` will **not** give you working `cvat_server` / `cvat_ui`
on the GB10 — those two must be **built locally**. Everything else pulls arm64 natively.

Do **not** paper over this with qemu/binfmt emulation: it works, but it is slow enough to
make daily annotation unpleasant.

Two viable paths:

- **A (primary):** build the two images on the GB10 — keeps data, models and annotation
  co-located. See §1.
- **B (fallback):** host CVAT on an x86 machine. **CVAT needs no GPU**, so nothing is lost
  except co-location; pre-label on the GB10 and upload over the LAN. See §2.

---

## 1. Path A — install on the GB10 (build locally)

Prerequisites are already present (`Docker 29.2.1`, `Docker Compose v5.0.2`).

```bash
git clone https://github.com/cvat-ai/cvat
cd cvat

# Serve to other machines on the LAN (omit for localhost-only):
export CVAT_HOST=<gb10-ip-or-fqdn>

# Build cvat_server + cvat_ui for arm64. First run is slow (the UI is a Node build).
docker compose -f docker-compose.yml -f docker-compose.dev.yml build

docker compose up -d

# Create your login
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

Open **http://localhost:8080** (or `http://$CVAT_HOST:8080`).

Verify you actually got native images, not emulated ones:

```bash
docker compose ps
docker image inspect cvat/server --format '{{.Architecture}}'   # expect: arm64
```

If the build fails, don't fight it — take Path B.

## 2. Path B — host CVAT on an x86 box

Same commands, minus the `build` step (stock amd64 images pull fine):

```bash
git clone https://github.com/cvat-ai/cvat && cd cvat
export CVAT_HOST=<that-box-ip>
docker compose up -d
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

Pre-labelling still runs on the GB10 (models + data live there) and uploads over the LAN
via `cvat-sdk` (§8). Keep the instance **on-prem** — no cloud storage connectors — so plate
images never leave your network.

## 3. Migrating the old install (`vfipok-dev7`)

Do **not** try to move raw Docker volumes. Use CVAT's own backup:

- Old instance: **Project → Actions → Backup Project** → `.zip` (same exists per-task).
- New instance: **Projects → Create from backup** → upload the `.zip`.

If nothing on the old box is worth keeping, start clean — it's an old install.

## 4. Do not use Nuclio auto-annotation

CVAT's built-in serverless auto-annotation needs a Nuclio deployment plus per-model
function containers, which are x86-centric and heavy. We have a strictly better route:
**pre-label locally with our own YOLO + FastALPR, import, human-correct** (§8). It keeps
PII on the box, reuses our stack, and adds no infrastructure.

---

## 5. Mental model

- **Organization → Project → Task → Job.** Labels are defined **on the Project** and shared
  by all its tasks. Jobs are the unit of assignment/review (a task splits into jobs by
  *segment size*).
- **Shape** = an annotation on one frame. **Track** = one object across many frames, with
  **keyframes** and automatic **interpolation** between them. For video, always use tracks.
- **Attributes** hang off a label (`text`, `select`, `radio`, `checkbox`, `number`).
  *Immutable* attributes are fixed for the object (e.g. plate text); *mutable* ones may
  change per frame within a track (e.g. `occluded`).
- **`outside`** marks that the object has left the frame (ends a track segment);
  **`occluded`** marks it hidden but present.

---

## 6. Heimdall label schema

Create a Project, open the **Raw** tab of the label editor, and paste:

```json
[
  {
    "name": "vehicle",
    "color": "#33ddff",
    "type": "rectangle",
    "attributes": [
      {"name": "size_class",   "input_type": "select",   "mutable": false, "values": ["small", "mid", "large"], "default_value": "mid"},
      {"name": "vehicle_type", "input_type": "select",   "mutable": false, "values": ["car", "van", "truck", "bus", "motorcycle"], "default_value": "car"},
      {"name": "occluded_heavy", "input_type": "checkbox", "mutable": true, "values": ["false"], "default_value": "false"}
    ]
  },
  {
    "name": "plate_quad",
    "color": "#ff6600",
    "type": "polygon",
    "attributes": [
      {"name": "text",         "input_type": "text",   "mutable": false, "values": [""], "default_value": ""},
      {"name": "format",       "input_type": "select", "mutable": false, "values": ["legacy", "post_2022", "special", "unknown"], "default_value": "unknown"},
      {"name": "plate_colour", "input_type": "select", "mutable": false, "values": ["white", "green", "other"], "default_value": "white"},
      {"name": "legible",      "input_type": "checkbox", "mutable": false, "values": ["true"], "default_value": "true"}
    ]
  },
  {
    "name": "plate_box",
    "color": "#ffcc00",
    "type": "rectangle",
    "attributes": [
      {"name": "text",   "input_type": "text",   "mutable": false, "values": [""], "default_value": ""},
      {"name": "format", "input_type": "select", "mutable": false, "values": ["legacy", "post_2022", "special", "unknown"], "default_value": "unknown"}
    ]
  },
  {
    "name": "vehicle_mask",
    "color": "#66ff66",
    "type": "mask",
    "attributes": []
  }
]
```

### Why it looks like this

- **Plate geometry: use `plate_quad` (a 4-point polygon), not a rectangle.** CVAT has no
  parallelogram primitive; a polygon gives the true perspective-distorted corners. The
  axis-aligned bbox is then **derivable for free** from the corners, so the quad is strictly
  more information for the same clicks. It maps directly onto our `annotations.json` fields
  `plate_corners` and `plate_bbox_xyxy`.
  Keep `plate_box` as a faster fallback for fronto-parallel plates where the quad adds nothing.
- **Plate text is an immutable `text` attribute, entered verbatim** — real separators
  included (`AA CT-910`, `MA 04-93`). Normalisation happens only at scoring time.
- **`size_class` on the vehicle box is the Phase-2 size ground truth** we currently lack.
- Start with `text` + geometry. `format` / `plate_colour` / `legible` are cheap to fill and
  give per-family error breakdowns later — but they're optional bells and whistles.

---

## 7. Creating tasks

**From images.** Add files (or mount a share). Set **Image quality to 95–100** — the default
compresses, and OCR ground truth needs legible plates.

**From video.** Useful settings:

| Setting | Guidance |
|---|---|
| Image quality | 95+ for plate work |
| Frame step | `1` near the gate read-zone; higher to sample a long clip |
| Segment size | frames per **job** — splits work between annotators |
| Start / Stop frame | trim to the interesting span |
| Use cache | on (avoids unpacking the whole video) |

---

## 8. The real workflow: pre-annotate → human-correct

This is the point of the whole setup — turn annotation into **verification**.

1. **Pre-label on the GB10.** Run our pipeline (YOLO + FastALPR) over the media to produce
   vehicle boxes + plate geometry + plate text.
2. **Convert to a CVAT-importable format.** Use **`CVAT for images 1.1` (XML)** — it carries
   **attributes**, so the predicted plate `text` arrives pre-filled. COCO does *not* carry
   arbitrary attributes. (Or drive it programmatically: `pip install cvat-cli cvat-sdk`.)
3. **Upload:** Task → **Actions → Upload annotations** → choose the format.
4. **Correct.** Fix boxes, fix misread plates, tick `legible`.
5. **Export:** Task → **Actions → Export task dataset** → format below.
6. **Convert the export → `annotations.json`** with the bridge described in the
   [data-collection & annotation spec](../technical/epics/camera-vision-spikes/data-collection-and-annotation.md).

> **Anchoring bias is the failure mode.** A pre-filled plate string is very easy to
> rubber-stamp. Read the plate off the image before you look at the suggestion.

### Export formats

| Format | Use it for |
|---|---|
| **CVAT for images 1.1** | our primary — preserves attributes (plate text) |
| COCO 1.0 | boxes + polygons/masks (RLE); **no** arbitrary attributes |
| Datumaro | richest round-trip |
| Segmentation mask 1.1 | PNG masks |

---

## 9. Annotating — cheat sheet

**Drawing**

| Action | How |
|---|---|
| New shape | `N` → draw → `N` to finish |
| Cancel drawing | `Esc` |
| Polygon (plate quad) | `N`, click the 4 corners, `N` to close |
| Mask | select a `mask` label → brush / eraser tools in the toolbar |
| Save | `Ctrl+S` (also enable autosave) |
| Undo | `Ctrl+Z` |
| Next / previous frame | `F` / `D` |
| Play / pause | `Space` |

> Shortcuts differ between CVAT versions. **Press `F1` in the annotation view** for the
> authoritative list for your build — don't trust a table (including this one) over it.

**Video, with tracks**

- Switch the draw mode to **Track** (not Shape) before drawing.
- Annotate the object on its first frame, jump forward, adjust it → CVAT **interpolates**
  the frames between your keyframes. This is the whole efficiency win.
- Mark **`outside`** on the frame where the object leaves; **`occluded`** where it's hidden.
- Use **Propagate** (object menu) to copy a shape forward N frames.

**Attributes** are edited in the right-hand object panel — that's where you type the plate
text.

---

## 10. The three annotation types — answers

1. **Licence plate.** Text ✅ (immutable `text` attribute). Bounding box ✅ (`plate_box`
   rectangle). **Bounding parallelogram ✅ — as a 4-point polygon** (`plate_quad`); CVAT has
   no dedicated parallelogram, and a polygon is the standard, better choice. Extra
   qualifiers (old/new Hungarian style, plate colour) are `select` attributes, addable later
   without redoing geometry.
2. **Vehicle bounding box.** ✅ rectangle, with `size_class` — which also gives us the
   size-class ground truth Spike-2 Phase 2 needs.
3. **Vehicle mask.** ✅ supported. CVAT offers a **`mask`** label type (brush/eraser) *and*
   **`polygon`**. Recommend **polygon first**: faster to draw, and it exports to COCO
   polygons, which is what YOLO-seg training consumes. Use the brush `mask` only when you
   need pixel-accurate edges. (CVAT's SAM-assisted interactors would help here, but they
   need Nuclio — see §4; pre-generate masks with our own segmenter instead.)

---

## 11. GDPR & data handling

- Keep the instance **on-prem**; do not enable cloud-storage connectors.
- CVAT's volumes hold raw plate imagery → treat them like `data/`: never committed, access
  controlled, encrypted backups, deletion on request.
- Do not export raw plate strings into the repo. Committed artifacts carry **hashed +
  redacted** values (`HEIMDALL_PLATE_HASH_SALT`, fail-closed).

---

## 12. Acceptance checklist

- [ ] `docker image inspect cvat/server --format '{{.Architecture}}'` → `arm64` (Path A)
- [ ] Superuser created; UI reachable at `:8080`
- [ ] Project created from the §6 label schema
- [ ] Can draw all three: vehicle rectangle, plate quad (polygon), vehicle mask
- [ ] Pre-annotations upload (CVAT XML) with plate `text` pre-filled
- [ ] Corrected task exports cleanly
- [ ] Export → `annotations.json` round-trips through the dataset adapter

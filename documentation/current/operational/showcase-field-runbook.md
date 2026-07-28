# Showcase Field Runbook

## Build Preparation

1. Copy `showcase.env.example` to `showcase.env`.
2. Set `HEIMDALL_SHOWCASE_CAMERA_PASSWORD`.
3. Keep `HEIMDALL_SHOWCASE_HOST_MODELS_DIR` on persistent host storage, for example `/data/heimdall-models`.
4. Ensure the field user owns both mounted roots before build/launch:

   ```bash
   set -a; . showcase.env; set +a
   sudo chown -R "$(id -u):$(id -g)" \
     "${HEIMDALL_SHOWCASE_DATA_DIR:-/data/experiments}" \
     "${HEIMDALL_SHOWCASE_HOST_MODELS_DIR:-/data/heimdall-models}"
   ```

   `build-showcase.sh` and `launch-showcase.sh` refuse to continue if these paths contain root-owned cache files, because the container runs as the generated host UID/GID.
5. Put `yolo11n.pt` at the path mapped to `HEIMDALL_SHOWCASE_YOLO_MODEL` inside the container, normally `/models/yolo11n.pt`.
6. Pre-warm or stage FastALPR's ONNX/cache files under the mounted model directory. The container sets `HOME=/models`, so default FastALPR caches should be under `/models/.cache/open-image-models` and `/models/.cache/fast-plate-ocr`.
7. Run `./build-showcase.sh` before field work. It rebuilds the image **from scratch** (`--pull --no-cache`)
   so the launched container always matches the working tree; expect several minutes on arm64
   (torch/Ultralytics). Use `./build-showcase.sh --cached` **only** for local iteration — never for a field
   build, since the image bakes in `src/` and a reused layer can ship stale code while the log prints
   `CACHED`. Check `.deployment/build-info.txt` (`build_mode`, `git_commit`, `image_id`) to confirm what
   you are about to launch.

Existing fixed-name `/data/experiments/experiment.json` files from older builds are now stale/orphaned. New saves are append-only files named `<slug>__experiment__<saved-at>.json`.

## Offline Model Check

After the image is built and models are staged, verify that inference does not need WAN access:

```bash
docker run --rm --network none \
  --user "$(id -u):$(id -g)" \
  --env-file showcase.env \
  -v "${HEIMDALL_SHOWCASE_HOST_MODELS_DIR:-/data/heimdall-models}:/models" \
  heimdall-showcase:local \
  python scripts/showcase_model_smoke.py --strict
```

If this fails, fix model provisioning before going to the isolated camera network.

## Launch

```bash
./launch-showcase.sh
./launch-showcase.sh --detach
```

The scripts create the host experiment and model directories before Docker starts, so Docker should not auto-create root-owned host paths.

## Camera Bring-Up

- The app can be built and smoke-tested without real cameras.
- Until the Hikvision cameras are reset/activated and visible on the LAN, `/api/discover` may return no candidates and preview panels will show placeholder frames.
- Do not run `scripts/discover_cameras.py` while the showcase server is also discovering; they are separate processes and contend for Hikvision SADP UDP `37020`.
- Set both camera clocks to the same NTP source in the camera web UI before collecting footage intended for cross-camera alignment.

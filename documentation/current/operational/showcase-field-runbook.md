# Showcase Field Runbook

## Build Preparation

1. Copy `showcase.env.example` to `showcase.env`.
2. Set `HEIMDALL_SHOWCASE_CAMERA_PASSWORD`.
3. Keep `HEIMDALL_SHOWCASE_HOST_MODELS_DIR` on persistent host storage, for example `/data/heimdall-models`.
4. Put `yolo11n.pt` at the path mapped to `HEIMDALL_SHOWCASE_YOLO_MODEL` inside the container, normally `/models/yolo11n.pt`.
5. Pre-warm or stage FastALPR's ONNX/cache files under the mounted model directory. The container sets `HOME=/models`, so default FastALPR caches should be under `/models/.cache/open-image-models` and `/models/.cache/fast-plate-ocr`.
6. Run `./build-showcase.sh` before field work; arm64 torch/Ultralytics installs can be slow.

## Offline Model Check

After the image is built and models are staged, verify that inference does not need WAN access:

```bash
docker run --rm --network none \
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

I'll research the current landscape of open-source components for each part of your system, plus verify the hardware you mentioned. Let me dig in.The ASUS box is a DGX Spark-class machine (GB10 Grace Blackwell, 128GB unified memory, ~1000 TOPS FP4, ARM64 + Blackwell GPU on Ubuntu/DGX OS). That matters for tooling — both it and the Xavier NX are ARM64 + CUDA, so anything built on TensorRT/DeepStream ports between them. Now the software components.FastALPR looks like the most modern turnkey option. Let me check the vehicle re-ID and segmentation pieces, plus datasets.Now the datasets and the segmentation/tracking pieces, plus the NVIDIA-native path since you're on NVIDIA hardware.Let me check the NVIDIA-native pipeline option (DeepStream has a reference LPR app) and the tracking/ReID toolkit, since these run well on your hardware.Good — the NVIDIA DeepStream cascade is a strong native fit. Let me confirm the current general-purpose detector/segmenter/tracker versions so I'm not pointing you at stale releases.Here's the landscape, mapped to your requirements. Good news up front: because your ASUS box and the Xavier are both ARM64 + CUDA, almost everything below ports between them, and one or two frameworks can cover several of your features at once.

## Two realistic starting paths

**Path A — Modular Python/ONNX (recommended to *start* with).** Best for your stated goal of "compare approaches" on offline video/images first. You wire together Ultralytics YOLO + FastALPR + a tracker, swap models freely, and iterate fast.

**Path B — NVIDIA DeepStream/TAO cascade (optimization target for live).** Best raw throughput and multi-stream, tracker built in, RTSP/USB/file handled natively by GStreamer — but it's config-heavy and its stock plate models are US/China only. I'd treat this as where you go once you've picked your approach and want live multi-camera performance.

One important caveat before the components: you're in Budapest, so you care about **EU/Hungarian plates**. Two of the most "turnkey" options — NVIDIA's LPRNet and the CCPD dataset — are trained on US/Chinese plates and will read Hungarian plates poorly without retraining. I've flagged the EU-capable options below.

## License plate reading + plate bounding box (mandatory)

**FastALPR** (github.com/ankandrew/fast-alpr) is the most modern turnkey option — a high-performance ALPR framework using ONNX models: a YOLOv9 plate detector plus a swappable OCR model, optimized with ONNX Runtime. It ships ready-to-use detection and OCR models and lets you drop in your own. Its default OCR includes a "global" model, which is the reason to prefer it over the NVIDIA route for European plates. The companion repos `fast-plate-ocr` and `open-image-models` (same author) give you the OCR and plate-detector pieces standalone if you want to mix them.

Other options worth knowing:
- **NVIDIA LPDNet + LPRNet** (via the DeepStream app below) — fastest, but US/China plates only out of the box; EU needs retraining with TAO.
- **khoi03/Automatic-License-Plate-Recognition-ALPR** — a clean reference pipeline using YOLOv8 for vehicles, WPOD-NET for plate localization with perspective correction, and PaddleOCR for reading. Good to read as an architecture example.
- **OpenALPR** (github.com/openalpr/openalpr) — the classic, has a `eu` country mode, but it's old and largely unmaintained; useful mainly as a baseline.
- **Plate Recognizer / parkpow deep-license-plate-recognition** — runs on-premise including Jetson, ~21ms inference, 90+ countries. The engine is commercial (paid SDK) but the client tooling is open; good as an accuracy yardstick.

## Car bounding box (mandatory — rough is fine)

This is essentially free. Ultralytics **YOLO26** (Sept 2025, the current release) or **YOLO11** (recommended for stable production) trained on COCO already output `car`/`truck`/`bus`/`motorcycle` boxes. YOLO26 is the latest and is optimized for edge deployment with end-to-end NMS-free inference. NVIDIA's **TrafficCamNet** (ResNet-based, INT8) is the equivalent in the DeepStream path and detects vehicles/persons/signs.

A nice bonus for your input requirement: Ultralytics' `predict` source natively accepts a directory of images, a video file, a USB webcam index, *and* an RTSP URL — so your "IP cam / USB / file / image dir" abstraction is mostly solved by the framework rather than something you build.

## Car re-identification (nice-to-have)

Two tiers here. For a PoC, start with the cheap one:

- **Native ReID in Ultralytics tracking.** As of v8.3.114 (April 2025), reidentification using YOLO's own object-level features is integrated natively — set `with_reid: True` in `botsort.yaml`, no separate embedding model, near-zero latency hit. This gets you cross-frame identity for the tracking case almost for free.
- **BoxMOT** (github.com/mikel-brostrom/boxmot) if you want dedicated ReID embeddings plugged into StrongSORT/BoT-SORT/etc.
- **Dedicated vehicle-ReID models** if you need cross-camera matching: **TransReID** (damo-cv/TransReID, transformer-based, has VeRi-776 configs), **fast-reid**, or **torchreid**. Train/eval on **VeRi-776** (~50,000 images, 776 vehicle identities, 20 cameras, with license-plate and trajectory annotations) or VehicleID / VERI-Wild.

## Semantic segmentation car/non-car (nice-to-have)

Also largely covered by the detector framework:
- **YOLO26/YOLO11-seg** gives instance masks for vehicles from COCO out of the box; Ultralytics now also ships semantic-segmentation models pretrained on Cityscapes, whose classes include car/truck/bus — that's exactly your car/non-car pixel split.
- **SAM 2** (Meta) if you want promptable, very high-quality masks (heavier).
- **Mask2Former / SegFormer** (via HuggingFace transformers) fine-tuned on Cityscapes if you want a dedicated semantic segmenter to benchmark against.

## The NVIDIA-native full pipeline (Path B)

**NVIDIA-AI-IOT/deepstream_lpr_app** (and the broader `deepstream_tao_apps`) is a complete reference: a cascade of TrafficCamNet (car detection) → LPDNet (plate detection) → LPRNet (plate OCR), all TAO models, running on both Jetson and x86. There's a **Python version** (preronamajumder/deepstream-lpr-python-version) and an **RTSP multi-camera** variant (brijeshhere/RTSP_Multi_Camera...). It has a tracker stage built in, so vehicle tracking/ReID slots in there too. Caveats: the plate models are US/China only (EU retraining via TAO required), and since the GB10/DGX-Spark platform is brand-new, I'd verify current DeepStream support for its Blackwell/ARM-sbsa combo before committing — check the DeepStream release notes for your JetPack/DGX-OS version.

## Datasets to start with

For your "small standard set to compare approaches," these are the practical ones:
- **UFPR-ALPR** — 4,500 fully annotated images from 150 vehicles, real-world moving-camera scenarios, 1920×1080, with vehicle position/type and plate + character positions. Free for non-commercial research (request access). Brazilian plates, but format-agnostic for detection benchmarking.
- **RodoSol-ALPR** — 20,000 images, day/night/weather, with plate corner coordinates; good for robustness testing.
- **CCPD** — very large (250k+) Chinese plates with rich annotations (bbox, four vertices, tilt, brightness, blur). Great for detector stress-testing; not for EU OCR.
- **VeRi-776** for the ReID feature specifically.

For Hungarian/EU OCR validation specifically, you'll likely need to collect a small local set yourself (a few dozen images from your garage cameras) since public EU plate datasets are thinner — FastALPR's global model gives you a starting point to measure against.

---

**My suggested starting point:** stand up Path A on the ASUS box — Ultralytics YOLO26 (car boxes + Cityscapes semantic seg + native-ReID tracking) plus FastALPR (plate detection + EU-capable OCR), running against UFPR-ALPR/RodoSol images and a couple of your own garage clips. That single stack covers all three mandatory features and both nice-to-haves, and lets you swap components to compare. Keep DeepStream in your back pocket for when you move to live multi-camera.

Want me to put together a starter repo scaffold — a Python project with the unified input handler (file/dir/USB/RTSP), YOLO26 + FastALPR wired into one pass, and a config to toggle the ReID/segmentation features on and off? I can generate that so you have something runnable to build on.
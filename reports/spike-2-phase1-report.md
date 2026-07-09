# Spike 2 Phase 1 Evaluation

## Dataset

- Dataset: `unidata`
- Samples: `10`
- Current data role: coverage sanity check, not final acceptance.

## Primary OCR

- Status: `completed`
- Lax accuracy: `60.00%` (`6` / `10`)
- Mean CER: `0.2690`
- Per-family:
  - `legacy`: lax `66.67%`, CER `0.1389`, n=`6`
  - `post_2022`: lax `0.00%`, CER `0.9286`, n=`2`
  - `special`: lax `100.00%`, CER `0.0000`, n=`2`

## Detection Sanity

- Samples with vehicle detections: `10` / `10`
- Total vehicle detections: `36`
- Detection rate: `100.00%`
- Errors: `0`

## Alternative OCR

- Status: `unavailable`
- Lax accuracy: `0.00%` (`0` / `0`)
- Mean CER: `0.0000`
- Per-family:
- Error: `PaddleOCR installed, but PaddlePaddle runtime is unavailable: ModuleNotFoundError: No module named 'paddle'`

## Notes

- Unidata is a watermarked, string-level still-image seed set; metrics are a coverage sanity check.
- Size accuracy and live-FPS acceptance are deferred to Phase 2 calibrated gate footage.
- Strict separator-sensitive scoring was removed; Phase 1 reports lax accuracy + CER only.

## GB10 Model-Stack Smoke

- Optional `ml` extras installed in the repo venv on ARM64.
- Torch: `2.13.0+cu130`; CUDA available; device: `NVIDIA GB10`.
- Ultralytics: `8.4.90`; license metadata: `AGPL-3.0`; raw inference completed with `yolo11n.pt`.
- FastALPR: `0.4.0`; raw inference completed. ONNX Runtime reported `AzureExecutionProvider` / `CPUExecutionProvider`; GPU EP was not available, so this is a documented CPU/provider fallback for plate OCR.
- ONNX Runtime: `1.27.0`; license metadata: `MIT License`.
- Productization note: AGPL is accepted for the PoC; detector licensing remains a productization follow-up.

## Wrapper Smoke

- `UltralyticsVehicleDetector` wrapper completed on `data/samples/image.jpg`; sample produced `0` vehicle detections, which is not an acceptance signal.
- `FastAlprPlateReader` wrapper completed on `data/samples/image.jpg`; sample produced `1` plate read.
- Wrapper-level smoke was run after the wrappers landed, per the review note.

## Phase 1 Acceptance

- Full gate pipeline is implemented end to end with fake-backed CI coverage: detection -> plate read -> synthetic size estimate -> access decision -> consolidated gate event.
- Event JSONL output redacts plate text and stores hashes instead of raw strings. Hashing now
  requires `HEIMDALL_PLATE_HASH_SALT` at runtime; the report does not commit a salt value.
- Plate hashes are pseudonymization-lite for the PoC because licence plates are low-entropy
  identifiers, even with a secret salt.
- Size estimator math is covered by deterministic synthetic tests for pixel-scale and homography calibration.
- Current OCR/detection numbers above are provisional unidata sanity metrics only; they are not the Phase 2 pass/fail bar.

## Missing Data For Phase 2

1. Calibrated fixed-camera gate footage with a known calibration reference.
2. Size-class labels (`small` / `mid` / `large`) for vehicles in that footage.
3. A gate video clip for live-FPS and real multi-frame aggregation.
4. A larger non-watermarked HU plate set from real gate captures, varied by lighting / angle / night.
5. Optional plate bounding boxes if localization scoring becomes useful.

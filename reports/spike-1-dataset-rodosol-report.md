# dataset-rodosol Report

## Run

- Input: `image_dir` / `data/rodosol/images`
- Device: `cpu`
- Frames processed: `3`
- Duration: `0.001s`
- FPS: `2281.48`

## Stage Latency

| Stage | Mean ms |
|---|---:|
| `pass_through` | 0.001 |

## Primitive Benchmarks

| Operation | Iterations | Ops/s | Mean ms | Notes |
|---|---:|---:|---:|---|
| `mask_alpha_overlay` | 30 | 224.01 | 4.464 | width=1280, height=720 |
| `resize` | 30 | 4564.18 | 0.219 | width=1280, height=720 |
| `cvtColor` | 30 | 8635.51 | 0.116 | width=1280, height=720 |
| `decode_fps` | 30 | 605.63 | 1.651 | source=synthetic, width=1280, height=720 |

## Notes

- Pass-through foundation run; no ML feature logic is expected in Spike 1.
- OpenCV is used for IO and primitive overlay only; ML GPU compute remains reserved for later runtimes.
- Dataset rodosol loaded 3 samples from data/rodosol.

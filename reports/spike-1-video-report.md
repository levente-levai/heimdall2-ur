# pass-through-video Report

## Run

- Input: `video` / `data/samples/clip.mp4`
- Device: `cpu`
- Frames processed: `12`
- Duration: `0.011s`
- FPS: `1131.53`

## Stage Latency

| Stage | Mean ms |
|---|---:|
| `pass_through` | 0.000 |

## Primitive Benchmarks

| Operation | Iterations | Ops/s | Mean ms | Notes |
|---|---:|---:|---:|---|
| `mask_alpha_overlay` | 30 | 225.14 | 4.442 | width=1280, height=720 |
| `resize` | 30 | 4857.62 | 0.206 | width=1280, height=720 |
| `cvtColor` | 30 | 11022.09 | 0.091 | width=1280, height=720 |
| `decode_fps` | 12 | 1663.13 | 0.601 | source=data/samples/clip.mp4 |

## Notes

- Pass-through foundation run; no ML feature logic is expected in Spike 1.
- OpenCV is used for IO and primitive overlay only; ML GPU compute remains reserved for later runtimes.

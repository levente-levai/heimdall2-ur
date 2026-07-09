# pass-through-image Report

## Run

- Input: `image` / `data/samples/image.jpg`
- Device: `cpu`
- Frames processed: `1`
- Duration: `0.001s`
- FPS: `1373.06`

## Stage Latency

| Stage | Mean ms |
|---|---:|
| `pass_through` | 0.001 |

## Primitive Benchmarks

| Operation | Iterations | Ops/s | Mean ms | Notes |
|---|---:|---:|---:|---|
| _not run_ | 0 | 0.00 | 0.000 | disabled |

## Notes

- Pass-through foundation run; no ML feature logic is expected in Spike 1.
- OpenCV is used for IO and primitive overlay only; ML GPU compute remains reserved for later runtimes.

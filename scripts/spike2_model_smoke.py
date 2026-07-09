#!/usr/bin/env python3
"""Run Spike 2 model-stack smoke checks and print JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from heimdall_vision.models.smoke import run_model_stack_smoke


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Spike 2 raw model-stack smoke checks.")
    parser.add_argument("--image", type=Path, default=None, help="Optional image for one inference attempt.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Requested inference device.")
    parser.add_argument("--ultralytics-model", default="yolo11n.pt", help="Ultralytics model path/name.")
    parser.add_argument(
        "--no-inference",
        action="store_true",
        help="Only import packages and inspect metadata; do not download weights or run inference.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any raw-library inference check fails.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    record = run_model_stack_smoke(
        image_path=args.image,
        device=args.device,
        ultralytics_model=args.ultralytics_model,
        run_inference=not args.no_inference,
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    if args.strict:
        checks = record["checks"]
        if any(not check["inference_ok"] for check in checks):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

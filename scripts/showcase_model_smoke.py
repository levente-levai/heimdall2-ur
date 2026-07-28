#!/usr/bin/env python3
"""Smoke-load the showcase inference stack using showcase.env configuration."""

from __future__ import annotations

import argparse
import json
from typing import Any

from heimdall_vision.showcase.cameras import ShowcaseConfig, placeholder_jpeg
from heimdall_vision.showcase.inference import CameraInferenceService, InferenceOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run showcase model provisioning smoke checks.")
    parser.add_argument(
        "--no-inference",
        action="store_true",
        help="Only print resolved model configuration; do not load or run models.",
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if inference fails.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ShowcaseConfig.from_env()
    record: dict[str, Any] = {
        "config": {
            "models_dir": str(config.models_dir),
            "yolo_model": config.yolo_model,
            "fastalpr_options_configured": bool(config.fastalpr_options),
        },
        "inference": {
            "attempted": not args.no_inference,
            "ok": None,
            "error": None,
        },
    }
    if not args.no_inference:
        try:
            service = CameraInferenceService(
                options=InferenceOptions(
                    yolo_model=config.yolo_model,
                    device="cpu",
                    fastalpr_options=config.fastalpr_options,
                )
            )
            service.annotate_jpeg("smoke", placeholder_jpeg("model smoke"))
            record["inference"]["ok"] = True
        except Exception as exc:
            record["inference"]["ok"] = False
            record["inference"]["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(record, indent=2, sort_keys=True))
    if args.strict and record["inference"]["attempted"] and not record["inference"]["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


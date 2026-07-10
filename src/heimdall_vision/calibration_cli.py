"""Command line tools for Spike 3 world-model calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from heimdall_vision.world import (
    CorrespondenceSet,
    IntrinsicsConfig,
    WorldModel,
    build_ground_lut,
    calibrate_intrinsics_from_checkerboards,
    load_correspondences,
    load_site_config,
    reprojection_errors_px,
    solve_extrinsics_from_correspondences,
)

CalibrationModelType = Literal["pinhole", "rational", "fisheye"]


def _load_intrinsics_payload(path: Path) -> tuple[IntrinsicsConfig, list[float], CalibrationModelType]:
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    model_type = raw.get("model_type", "pinhole")
    if model_type not in {"pinhole", "rational", "fisheye"}:
        raise ValueError(f"unsupported model_type for calibration CLI: {model_type}")
    return (
        IntrinsicsConfig.model_validate(raw["intrinsics"]),
        [float(value) for value in raw.get("distortion", [])],
        model_type,
    )


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def _cmd_intrinsics(args: argparse.Namespace) -> int:
    data = np.load(args.points_npz)
    object_points = [np.asarray(points, dtype=np.float64) for points in data["object_points"]]
    image_points = [np.asarray(points, dtype=np.float64) for points in data["image_points"]]
    result = calibrate_intrinsics_from_checkerboards(
        object_points=object_points,
        image_points=image_points,
        image_size=(args.image_width, args.image_height),
        model_type=args.model_type,
    )
    _write_yaml(
        args.output,
        {
            "model_type": args.model_type,
            "intrinsics": result.intrinsics.model_dump(),
            "distortion": result.distortion,
            "rms_error_px": result.rms_error_px,
        },
    )
    print(f"wrote intrinsics: {args.output}")
    print(f"rms_error_px: {result.rms_error_px:.6f}")
    return 0


def _cmd_solve_extrinsics(args: argparse.Namespace) -> int:
    intrinsics, distortion, file_model_type = _load_intrinsics_payload(args.intrinsics_yaml)
    correspondences = load_correspondences(args.correspondences)
    model_type = args.model_type or file_model_type
    result = solve_extrinsics_from_correspondences(
        correspondences=correspondences,
        intrinsics=intrinsics,
        distortion=distortion,
        model_type=model_type,
    )
    _write_yaml(
        args.output,
        {
            "camera_id": correspondences.camera_id,
            "model_type": model_type,
            "extrinsics": result.extrinsics.model_dump(),
            "reprojection_error_px": result.reprojection_error_px,
            "per_point_errors_px": [float(value) for value in result.per_point_errors_px],
        },
    )
    print(f"wrote extrinsics: {args.output}")
    print(f"reprojection_error_px: {result.reprojection_error_px:.6f}")
    return 0


def _cmd_build_lut(args: argparse.Namespace) -> int:
    site = load_site_config(args.site_config)
    model = WorldModel.from_config(site, base_path=args.site_config.parent)
    camera = model.cameras[args.camera_id]
    camera_config = site.camera_by_id(args.camera_id)
    grid_spacing_m = args.grid_spacing_m
    inverse_spacing_px = args.inverse_spacing_px
    if camera_config.ground_map is not None:
        grid_spacing_m = grid_spacing_m or camera_config.ground_map.grid_spacing_m
        inverse_spacing_px = inverse_spacing_px or camera_config.ground_map.inverse_spacing_px
    lut = build_ground_lut(
        camera=camera,
        surfaces=model.surfaces_for_camera(args.camera_id),
        coverage_polygon_m=camera_config.coverage_polygon_m,
        grid_spacing_m=grid_spacing_m or 0.5,
        inverse_spacing_px=inverse_spacing_px or 8.0,
        surface_resolver=model.surface_resolver,
    )
    lut.save(args.output)
    print(f"wrote lut: {args.output}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    site = load_site_config(args.site_config)
    world_model = WorldModel.from_config(site, base_path=args.site_config.parent)
    camera = world_model.cameras[args.camera_id]
    correspondences: CorrespondenceSet = load_correspondences(args.correspondences)
    points = correspondences.points
    world_points = np.asarray([point.world_xyz for point in points], dtype=np.float64)
    image_points = np.asarray([point.image_uv for point in points], dtype=np.float64)
    reprojection_errors = reprojection_errors_px(camera, world_points, image_points)

    roundtrip_errors = []
    for point in points:
        projection = world_model.image_to_ground(args.camera_id, point.image_uv, surface_hint=args.surface_hint)
        if projection is None:
            continue
        expected_xy = np.asarray(point.world_xyz[:2], dtype=np.float64)
        roundtrip_errors.append(float(np.linalg.norm(projection.world_xyz[:2] - expected_xy)))
    payload = {
        "camera_id": args.camera_id,
        "points": len(points),
        "mean_reprojection_error_px": float(np.mean(reprojection_errors)),
        "max_reprojection_error_px": float(np.max(reprojection_errors)),
        "mean_roundtrip_error_m": float(np.mean(roundtrip_errors)) if roundtrip_errors else None,
        "max_roundtrip_error_m": float(np.max(roundtrip_errors)) if roundtrip_errors else None,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _cmd_pick_correspondences(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Could not read image: {args.image}")
    points: list[tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((float(x), float(y)))
            cv2.circle(image, (x, y), 4, (0, 255, 0), -1)
            cv2.imshow("heimdall-correspondence-picker", image)

    cv2.namedWindow("heimdall-correspondence-picker")
    cv2.setMouseCallback("heimdall-correspondence-picker", on_mouse)
    cv2.imshow("heimdall-correspondence-picker", image)
    print("Left-click image points; press q or escape to write the template.")
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in {27, ord("q")}:
            break
    cv2.destroyAllWindows()
    _write_yaml(
        args.output,
        {
            "camera_id": args.camera_id,
            "points": [
                {"id": f"p{index}", "image_uv": [u, v], "world_xyz": [0.0, 0.0, 0.0], "role": "solve"}
                for index, (u, v) in enumerate(points)
            ],
        },
    )
    print(f"wrote correspondence template: {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate Heimdall world-model cameras.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    intrinsics = subparsers.add_parser("intrinsics", help="Calibrate intrinsics from checkerboard point arrays.")
    intrinsics.add_argument("--points-npz", type=Path, required=True)
    intrinsics.add_argument("--image-width", type=int, required=True)
    intrinsics.add_argument("--image-height", type=int, required=True)
    intrinsics.add_argument("--model-type", choices=["pinhole", "rational", "fisheye"], default="pinhole")
    intrinsics.add_argument("--output", type=Path, required=True)
    intrinsics.set_defaults(func=_cmd_intrinsics)

    solve = subparsers.add_parser("solve-extrinsics", help="Solve camera extrinsics from correspondences.")
    solve.add_argument("--correspondences", type=Path, required=True)
    solve.add_argument("--intrinsics-yaml", type=Path, required=True)
    solve.add_argument("--model-type", choices=["pinhole", "rational", "fisheye"], default=None)
    solve.add_argument("--output", type=Path, required=True)
    solve.set_defaults(func=_cmd_solve_extrinsics)

    build_lut = subparsers.add_parser("build-lut", help="Build an npz ground lookup sidecar.")
    build_lut.add_argument("--site-config", type=Path, required=True)
    build_lut.add_argument("--camera-id", required=True)
    build_lut.add_argument("--grid-spacing-m", type=float, default=None)
    build_lut.add_argument("--inverse-spacing-px", type=float, default=None)
    build_lut.add_argument("--output", type=Path, required=True)
    build_lut.set_defaults(func=_cmd_build_lut)

    validate = subparsers.add_parser("validate", help="Validate reprojection and world round-trip error.")
    validate.add_argument("--site-config", type=Path, required=True)
    validate.add_argument("--camera-id", required=True)
    validate.add_argument("--correspondences", type=Path, required=True)
    validate.add_argument("--surface-hint", default=None)
    validate.add_argument("--output", type=Path, default=None)
    validate.set_defaults(func=_cmd_validate)

    picker = subparsers.add_parser("pick-correspondences", help="OpenCV-assisted image point picker.")
    picker.add_argument("--image", type=Path, required=True)
    picker.add_argument("--camera-id", required=True)
    picker.add_argument("--output", type=Path, required=True)
    picker.set_defaults(func=_cmd_pick_correspondences)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

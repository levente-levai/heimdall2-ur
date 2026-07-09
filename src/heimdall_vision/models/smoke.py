"""Best-effort GB10 model-stack smoke checks."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class PackageInventory:
    """Installed package metadata relevant to model-stack risk."""

    import_name: str
    distribution_names: list[str]
    available: bool
    version: str | None = None
    license: str | None = None
    error: str | None = None

    def to_record(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class ModelSmokeCheck:
    """One model smoke result."""

    name: str
    available: bool
    import_ok: bool = False
    inference_ok: bool = False
    device_requested: str = "auto"
    device_used: str | None = None
    gpu_available: bool | None = None
    fallback_used: bool = False
    output_summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def collect_model_stack_inventory() -> list[PackageInventory]:
    """Collect availability and license metadata without importing heavy packages."""

    return [
        package_inventory("ultralytics", ["ultralytics"]),
        package_inventory("fast_alpr", ["fast-alpr", "fast_alpr", "fastalpr"]),
        package_inventory("onnxruntime", ["onnxruntime-gpu", "onnxruntime"]),
        package_inventory("torch", ["torch"]),
    ]


def package_inventory(import_name: str, distribution_names: list[str]) -> PackageInventory:
    available = importlib.util.find_spec(import_name) is not None
    version = None
    license_name = None
    error = None
    for distribution_name in distribution_names:
        try:
            metadata = importlib.metadata.metadata(distribution_name)
            version = importlib.metadata.version(distribution_name)
            license_name = metadata.get("License") or metadata.get("Classifier")
            break
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception as exc:  # pragma: no cover - defensive metadata path
            error = str(exc)
            break
    return PackageInventory(
        import_name=import_name,
        distribution_names=distribution_names,
        available=available,
        version=version,
        license=license_name,
        error=error,
    )


def run_model_stack_smoke(
    *,
    image_path: str | Path | None = None,
    device: str = "auto",
    ultralytics_model: str = "yolo11n.pt",
    run_inference: bool = True,
) -> dict[str, object]:
    """Run best-effort raw-library smoke checks and return aggregate-safe JSON."""

    image = _load_smoke_image(image_path)
    checks = [
        run_ultralytics_smoke(image=image, device=device, model_path=ultralytics_model, run_inference=run_inference),
        run_fastalpr_smoke(image=image, device=device, run_inference=run_inference),
    ]
    return {
        "system": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "packages": [package.to_record() for package in collect_model_stack_inventory()],
        "torch": _torch_status(),
        "checks": [check.to_record() for check in checks],
    }


def run_ultralytics_smoke(
    *,
    image: np.ndarray,
    device: str = "auto",
    model_path: str = "yolo11n.pt",
    run_inference: bool = True,
) -> ModelSmokeCheck:
    cuda_available = _torch_status().get("cuda_available")
    check = ModelSmokeCheck(
        name="ultralytics",
        available=importlib.util.find_spec("ultralytics") is not None,
        device_requested=device,
        gpu_available=bool(cuda_available) if cuda_available is not None else None,
    )
    if not check.available:
        check.error = "Package is not installed."
        return check
    try:
        ultralytics = importlib.import_module("ultralytics")
        yolo_class = getattr(ultralytics, "YOLO")
        check.import_ok = True
        if not run_inference:
            return check
        model = yolo_class(model_path)
        kwargs: dict[str, Any] = {"source": image, "verbose": False}
        if device != "auto":
            kwargs["device"] = device
        results = model.predict(**kwargs)
        check.inference_ok = True
        check.device_used = device
        check.fallback_used = device == "cpu"
        check.output_summary = {"result_count": len(results)}
    except Exception as exc:  # pragma: no cover - depends on optional packages/weights
        check.error = f"{type(exc).__name__}: {exc}"
    return check


def run_fastalpr_smoke(
    *,
    image: np.ndarray,
    device: str = "auto",
    run_inference: bool = True,
) -> ModelSmokeCheck:
    check = ModelSmokeCheck(
        name="fastalpr",
        available=importlib.util.find_spec("fast_alpr") is not None,
        device_requested=device,
        gpu_available=_onnxruntime_gpu_available(),
    )
    if not check.available:
        check.error = "Package is not installed."
        return check
    try:
        module = importlib.import_module("fast_alpr")
        check.import_ok = True
        if not run_inference:
            return check
        alpr_class = getattr(module, "ALPR", None) or getattr(module, "FastALPR", None)
        if alpr_class is None:
            raise AttributeError("fast_alpr exposes neither ALPR nor FastALPR")
        reader = alpr_class()
        method = getattr(reader, "predict", None) or getattr(reader, "read", None) or getattr(reader, "run", None)
        if method is None:
            raise AttributeError("FastALPR reader exposes no predict/read/run method")
        result = method(image)
        check.inference_ok = True
        check.device_used = device
        check.fallback_used = device == "cpu" or check.gpu_available is False
        check.output_summary = {"result_type": type(result).__name__}
    except Exception as exc:  # pragma: no cover - depends on optional packages/weights/API
        check.error = f"{type(exc).__name__}: {exc}"
    return check


def _torch_status() -> dict[str, object]:
    if importlib.util.find_spec("torch") is None:
        return {"available": False, "cuda_available": False}
    try:
        torch = importlib.import_module("torch")
        cuda_available = bool(torch.cuda.is_available())
        return {
            "available": True,
            "version": getattr(torch, "__version__", None),
            "cuda_available": cuda_available,
            "cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
            "cuda_device_names": [
                torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
            ]
            if cuda_available
            else [],
        }
    except Exception as exc:  # pragma: no cover - depends on optional torch install
        return {"available": True, "cuda_available": False, "error": f"{type(exc).__name__}: {exc}"}


def _onnxruntime_gpu_available() -> bool | None:
    if importlib.util.find_spec("onnxruntime") is None:
        return None
    try:
        onnxruntime = importlib.import_module("onnxruntime")
        providers = list(onnxruntime.get_available_providers())
        return any(provider in providers for provider in {"CUDAExecutionProvider", "TensorrtExecutionProvider"})
    except Exception:  # pragma: no cover - depends on optional onnxruntime install
        return None


def _load_smoke_image(path: str | Path | None) -> np.ndarray:
    if path is not None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read smoke image: {path}")
        return image
    return np.zeros((96, 128, 3), dtype=np.uint8)

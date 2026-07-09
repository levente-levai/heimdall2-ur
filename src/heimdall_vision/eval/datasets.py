"""ALPR benchmark dataset adapters."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from heimdall_vision.config import DatasetConfig
from heimdall_vision.io import IMAGE_EXTENSIONS

BBoxXYXY = tuple[float, float, float, float]
Point = tuple[float, float]


@dataclass(slots=True)
class DatasetSample:
    """Common image + ground-truth structure for later accuracy metrics."""

    image_path: Path
    image_id: str
    plate_text: str | None = None
    vehicle_bbox_xyxy: BBoxXYXY | None = None
    plate_bbox_xyxy: BBoxXYXY | None = None
    plate_corners: list[Point] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "image_path": str(self.image_path),
            "image_id": self.image_id,
            "plate_text": self.plate_text,
            "vehicle_bbox_xyxy": list(self.vehicle_bbox_xyxy) if self.vehicle_bbox_xyxy else None,
            "plate_bbox_xyxy": list(self.plate_bbox_xyxy) if self.plate_bbox_xyxy else None,
            "plate_corners": [list(point) for point in self.plate_corners],
            "metadata": self.metadata,
        }


class DatasetAdapter(ABC):
    """Loads benchmark data into the common sample structure."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @abstractmethod
    def load(self) -> list[DatasetSample]:
        """Load dataset samples."""

    def summary(self) -> dict[str, Any]:
        samples = self.load()
        return {
            "root": str(self.root),
            "sample_count": len(samples),
            "with_plate_bbox": sum(1 for sample in samples if sample.plate_bbox_xyxy is not None),
            "with_vehicle_bbox": sum(1 for sample in samples if sample.vehicle_bbox_xyxy is not None),
            "with_plate_text": sum(1 for sample in samples if sample.plate_text),
        }


class FlexibleAlprDatasetAdapter(DatasetAdapter):
    """Flexible adapter for access-gated or fixture-backed ALPR datasets."""

    dataset_name = "alpr"

    def load(self) -> list[DatasetSample]:
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        json_path = self.root / "annotations.json"
        if json_path.exists():
            return self._load_json_annotations(json_path)
        return self._load_sidecar_annotations()

    def _load_sidecar_annotations(self) -> list[DatasetSample]:
        image_paths = _find_images(self.root)
        if not image_paths:
            raise FileNotFoundError(f"No dataset images found under: {self.root}")
        samples: list[DatasetSample] = []
        for image_path in image_paths:
            annotation = _parse_sidecar(image_path.with_suffix(".txt"))
            samples.append(
                DatasetSample(
                    image_path=image_path,
                    image_id=image_path.stem,
                    plate_text=annotation.get("plate_text"),
                    vehicle_bbox_xyxy=annotation.get("vehicle_bbox_xyxy"),
                    plate_bbox_xyxy=annotation.get("plate_bbox_xyxy"),
                    plate_corners=annotation.get("plate_corners", []),
                    metadata={"dataset": self.dataset_name},
                )
            )
        return samples

    def _load_json_annotations(self, path: Path) -> list[DatasetSample]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "images" in raw and "annotations" in raw:
            return self._load_coco_like(raw)
        records = raw.get("samples", raw) if isinstance(raw, dict) else raw
        if not isinstance(records, list):
            raise ValueError(f"Unsupported annotations.json shape: {path}")
        return [self._sample_from_record(record) for record in records]

    def _load_coco_like(self, raw: dict[str, Any]) -> list[DatasetSample]:
        images_by_id = {image["id"]: image for image in raw.get("images", [])}
        annotations_by_image: dict[Any, list[dict[str, Any]]] = {}
        for annotation in raw.get("annotations", []):
            annotations_by_image.setdefault(annotation.get("image_id"), []).append(annotation)

        samples: list[DatasetSample] = []
        for image_id, image in images_by_id.items():
            annotations = annotations_by_image.get(image_id, [])
            plate_annotation = _first_annotation(annotations, "plate")
            vehicle_annotation = _first_annotation(annotations, "vehicle")
            samples.append(
                DatasetSample(
                    image_path=self.root / image["file_name"],
                    image_id=str(image_id),
                    plate_text=plate_annotation.get("plate_text") if plate_annotation else None,
                    plate_bbox_xyxy=_bbox_from_record(plate_annotation) if plate_annotation else None,
                    vehicle_bbox_xyxy=_bbox_from_record(vehicle_annotation) if vehicle_annotation else None,
                    plate_corners=_corners_from_record(plate_annotation) if plate_annotation else [],
                    metadata={"dataset": self.dataset_name, "annotation_format": "coco_like"},
                )
            )
        return samples

    def _sample_from_record(self, record: dict[str, Any]) -> DatasetSample:
        image_value = record.get("image_path") or record.get("file_name") or record.get("image")
        if image_value is None:
            raise ValueError("Dataset record is missing image_path, file_name, or image")
        image_path = Path(image_value)
        if not image_path.is_absolute():
            image_path = self.root / image_path
        return DatasetSample(
            image_path=image_path,
            image_id=str(record.get("image_id") or image_path.stem),
            plate_text=record.get("plate_text") or record.get("plate"),
            vehicle_bbox_xyxy=(
                _bbox_from_any(record["vehicle_bbox_xyxy"], mode="xyxy")
                if record.get("vehicle_bbox_xyxy") is not None
                else _bbox_from_any(record.get("vehicle_bbox"), mode="auto")
            ),
            plate_bbox_xyxy=(
                _bbox_from_any(record["plate_bbox_xyxy"], mode="xyxy")
                if record.get("plate_bbox_xyxy") is not None
                else _bbox_from_any(record.get("plate_bbox"), mode="auto")
            ),
            plate_corners=_corners_from_any(record.get("plate_corners") or record.get("corners")),
            metadata={"dataset": self.dataset_name, "annotation_format": "record"},
        )


class UFPRAlprDatasetAdapter(FlexibleAlprDatasetAdapter):
    """UFPR-ALPR adapter.

    UFPR access is request-gated, so CI should exercise this through synthetic
    sidecar or JSON fixtures rather than depending on the real download.
    """

    dataset_name = "ufpr"


class RodoSolAlprDatasetAdapter(FlexibleAlprDatasetAdapter):
    """RodoSol-ALPR adapter and lower-friction fallback for Spike 1."""

    dataset_name = "rodosol"


class UnidataAlprDatasetAdapter(FlexibleAlprDatasetAdapter):
    """Unidata HU seed-set adapter.

    The current seed set is string-level only: image path + verbatim plate text, with no
    plate or vehicle boxes.
    """

    dataset_name = "unidata"


def load_dataset(config: DatasetConfig) -> DatasetAdapter:
    if config.kind == "ufpr":
        return UFPRAlprDatasetAdapter(config.root)
    if config.kind == "rodosol":
        return RodoSolAlprDatasetAdapter(config.root)
    if config.kind == "unidata":
        return UnidataAlprDatasetAdapter(config.root)
    raise ValueError(f"Unsupported dataset kind: {config.kind}")


def _find_images(root: Path) -> list[Path]:
    images_root = root / "images"
    search_roots = [images_root] if images_root.exists() else [root]
    seen: set[Path] = set()
    images: list[Path] = []
    for search_root in search_roots:
        if not search_root.exists():
            continue
        for path in sorted(search_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path not in seen:
                seen.add(path)
                images.append(path)
    return images


def _parse_sidecar(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    values: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        normalized = key.strip().lower().replace(" ", "_").replace("-", "_")
        value = raw_value.strip()
        if normalized in {"plate", "plate_text", "license_plate"}:
            values["plate_text"] = value
        elif normalized == "plate_bbox_xyxy":
            values["plate_bbox_xyxy"] = _bbox_from_any(value, mode="xyxy")
        elif normalized in {"plate_bbox", "position_plate"}:
            values["plate_bbox_xyxy"] = _bbox_from_any(value, mode="xywh")
        elif normalized == "vehicle_bbox_xyxy":
            values["vehicle_bbox_xyxy"] = _bbox_from_any(value, mode="xyxy")
        elif normalized in {"vehicle_bbox", "position_vehicle"}:
            values["vehicle_bbox_xyxy"] = _bbox_from_any(value, mode="xywh")
        elif normalized in {"plate_corners", "corners"}:
            values["plate_corners"] = _corners_from_any(value)
    return values


def _first_annotation(annotations: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    for annotation in annotations:
        label = str(annotation.get("label") or annotation.get("category") or annotation.get("category_name") or "")
        if kind in label.lower():
            return annotation
    if annotations and kind == "plate":
        return annotations[0]
    return None


def _bbox_from_record(record: dict[str, Any] | None) -> BBoxXYXY | None:
    if not record:
        return None
    if record.get("bbox_xyxy") is not None:
        return _bbox_from_any(record["bbox_xyxy"], mode="xyxy")
    if record.get("bbox") is not None:
        return _bbox_from_any(record["bbox"], mode="xywh")
    return _bbox_from_any(record.get("plate_bbox"), mode="auto")


def _bbox_from_any(raw: Any, mode: str = "auto") -> BBoxXYXY | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = [float(part) for part in raw.replace(",", " ").split()]
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    x1, y1, third, fourth = [float(value) for value in raw]
    if mode == "xyxy":
        return (x1, y1, third, fourth)
    if mode == "xywh":
        return (x1, y1, x1 + third, y1 + fourth)
    if third >= x1 and fourth >= y1:
        return (x1, y1, third, fourth)
    return (x1, y1, x1 + third, y1 + fourth)


def _corners_from_record(record: dict[str, Any] | None) -> list[Point]:
    if not record:
        return []
    return _corners_from_any(record.get("plate_corners") or record.get("corners"))


def _corners_from_any(raw: Any) -> list[Point]:
    if raw is None:
        return []
    if isinstance(raw, str):
        values = [float(part) for part in raw.replace(",", " ").split()]
        return [(values[index], values[index + 1]) for index in range(0, len(values) - 1, 2)]
    if isinstance(raw, list):
        points: list[Point] = []
        for point in raw:
            if isinstance(point, (list, tuple)) and len(point) == 2:
                points.append((float(point[0]), float(point[1])))
        return points
    return []

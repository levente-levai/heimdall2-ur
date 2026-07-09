"""JSONL output sink."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from heimdall_vision.pipeline import FrameContext


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class JsonlSink:
    """Writes one serialized frame/event record per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._handle: TextIO | None = None

    def open(self) -> "JsonlSink":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")
        return self

    def write_record(self, record: dict[str, Any]) -> None:
        if self._handle is None:
            raise RuntimeError("JsonlSink must be opened before writing")
        self._handle.write(json.dumps(record, default=_json_default, sort_keys=True))
        self._handle.write("\n")

    def write_context(self, context: FrameContext) -> None:
        self.write_record(context.to_record())

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "JsonlSink":
        return self.open()

    def __exit__(self, *_exc: object) -> None:
        self.close()


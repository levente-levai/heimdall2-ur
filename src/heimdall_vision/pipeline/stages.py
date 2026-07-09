"""Pipeline stage interfaces and built-in validation stages."""

from __future__ import annotations

from abc import ABC, abstractmethod

from heimdall_vision.pipeline.context import FrameContext


class Stage(ABC):
    """A pipeline stage enriches one frame context in place."""

    name: str

    @abstractmethod
    def process(self, context: FrameContext) -> FrameContext:
        """Process one frame context and return it."""

    def finalize(self) -> list[FrameContext]:
        """Emit end-of-stream contexts, if the stage buffers results."""

        return []


class PassThroughStage(Stage):
    """No-op stage used to validate the foundation harness."""

    name = "pass_through"

    def process(self, context: FrameContext) -> FrameContext:
        context.metadata["pass_through"] = True
        return context

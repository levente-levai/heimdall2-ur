"""Pipeline runner with per-stage latency measurement."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from heimdall_vision.pipeline.context import FrameContext
from heimdall_vision.pipeline.stages import Stage


@dataclass(slots=True)
class Pipeline:
    """Runs a sequence of stages over each frame context."""

    stages: list[Stage]

    def run_frame(self, context: FrameContext) -> FrameContext:
        for stage in self.stages:
            started = perf_counter()
            context = stage.process(context)
            elapsed_ms = (perf_counter() - started) * 1000.0
            context.stage_latencies_ms[stage.name] = elapsed_ms
        return context

    def finalize(self) -> list[FrameContext]:
        """Flush stages that buffer cross-frame results."""

        contexts: list[FrameContext] = []
        for index, stage in enumerate(self.stages):
            for context in stage.finalize():
                for downstream in self.stages[index + 1 :]:
                    started = perf_counter()
                    context = downstream.process(context)
                    elapsed_ms = (perf_counter() - started) * 1000.0
                    context.stage_latencies_ms[downstream.name] = elapsed_ms
                contexts.append(context)
        return contexts

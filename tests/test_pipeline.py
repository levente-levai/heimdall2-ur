import numpy as np

from heimdall_vision.pipeline import Frame, FrameContext, PassThroughStage, Pipeline, Stage


def test_pipeline_records_stage_latency() -> None:
    frame = Frame(
        frame_id=1,
        timestamp_s=0.0,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        source_id="test",
    )
    context = Pipeline([PassThroughStage()]).run_frame(FrameContext(frame=frame))

    assert context.metadata["pass_through"] is True
    assert "pass_through" in context.stage_latencies_ms
    assert context.stage_latencies_ms["pass_through"] >= 0


def test_pipeline_finalize_flushes_stage_contexts() -> None:
    frame = Frame(
        frame_id=1,
        timestamp_s=0.0,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        source_id="test",
    )

    class FinalizingStage(Stage):
        name = "finalizing"

        def process(self, context: FrameContext) -> FrameContext:
            self.context = context
            return context

        def finalize(self) -> list[FrameContext]:
            self.context.add_event("gate_event", {"event_id": "gate-1"})
            return [self.context]

    stage = FinalizingStage()
    pipeline = Pipeline([stage])
    pipeline.run_frame(FrameContext(frame=frame))

    finalized = pipeline.finalize()

    assert finalized[0].events[0].kind == "gate_event"


def test_pipeline_finalize_runs_downstream_stages() -> None:
    frame = Frame(
        frame_id=1,
        timestamp_s=0.0,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        source_id="test",
    )

    class FinalizingStage(Stage):
        name = "finalizing"

        def process(self, context: FrameContext) -> FrameContext:
            self.context = context
            return context

        def finalize(self) -> list[FrameContext]:
            return [self.context]

    class DownstreamStage(Stage):
        name = "downstream"

        def process(self, context: FrameContext) -> FrameContext:
            context.metadata["downstream_finalize_seen"] = True
            return context

    pipeline = Pipeline([FinalizingStage(), DownstreamStage()])
    pipeline.run_frame(FrameContext(frame=frame))

    finalized = pipeline.finalize()

    assert finalized[0].metadata["downstream_finalize_seen"] is True
    assert "downstream" in finalized[0].stage_latencies_ms

import numpy as np

from heimdall_vision.pipeline import Frame, FrameContext, PassThroughStage, Pipeline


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


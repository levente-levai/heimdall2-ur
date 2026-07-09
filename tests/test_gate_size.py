import numpy as np
import pytest

from heimdall_vision.config import GateCalibrationConfig, GateSizeBucketConfig
from heimdall_vision.gate import GateSizeEstimator, GateSizeStage
from heimdall_vision.pipeline import Detection, Frame, FrameContext


def _buckets() -> list[GateSizeBucketConfig]:
    return [
        GateSizeBucketConfig(name="small", min_length_m=0.0, max_length_m=4.2),
        GateSizeBucketConfig(name="mid", min_length_m=4.2, max_length_m=5.0),
        GateSizeBucketConfig(name="large", min_length_m=5.0),
    ]


def test_pixel_scale_size_estimator_buckets_vehicle() -> None:
    estimator = GateSizeEstimator(
        calibration=GateCalibrationConfig(mode="pixel_scale", pixel_width_m=0.02, pixel_height_m=0.03),
        buckets=_buckets(),
    )

    estimate = estimator.estimate((0, 0, 100, 180))

    assert estimate.width_m == pytest.approx(2.0)
    assert estimate.length_m == pytest.approx(5.4)
    assert estimate.size_class == "large"
    assert estimate.method == "pixel_scale"


def test_homography_size_estimator_uses_projected_bbox_extents() -> None:
    estimator = GateSizeEstimator(
        calibration=GateCalibrationConfig(
            mode="homography",
            image_to_ground_homography=[
                [0.02, 0.0, 0.0],
                [0.0, 0.03, 0.0],
                [0.0, 0.0, 1.0],
            ],
        ),
        buckets=_buckets(),
    )

    estimate = estimator.estimate((0, 0, 100, 140))

    assert estimate.width_m == pytest.approx(2.0)
    assert estimate.length_m == pytest.approx(4.2)
    assert estimate.size_class == "mid"
    assert estimate.method == "homography"


def test_gate_size_stage_adds_record_for_most_confident_vehicle() -> None:
    estimator = GateSizeEstimator(
        calibration=GateCalibrationConfig(mode="pixel_scale", pixel_width_m=0.01, pixel_height_m=0.02),
        buckets=_buckets(),
    )
    context = FrameContext(
        frame=Frame(0, 0.0, np.zeros((100, 100, 3), dtype=np.uint8), "gate"),
        detections=[
            Detection(bbox_xyxy=(0, 0, 10, 10), label="car", confidence=0.1),
            Detection(bbox_xyxy=(0, 0, 100, 250), label="truck", confidence=0.9),
        ],
    )

    GateSizeStage(estimator).process(context)

    assert context.metadata["size_estimate"]["size_class"] == "large"

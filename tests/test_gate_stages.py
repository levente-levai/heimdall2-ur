import numpy as np

from heimdall_vision.gate import PlateReaderStage, VehicleDetectionStage
from heimdall_vision.models import FakePlateReader, FakeVehicleDetector
from heimdall_vision.pipeline import Frame, FrameContext


def test_vehicle_detection_stage_appends_detections() -> None:
    context = FrameContext(frame=Frame(0, 0.0, np.zeros((100, 100, 3), dtype=np.uint8), "gate"))

    VehicleDetectionStage(FakeVehicleDetector()).process(context)

    assert context.detections[0].label == "car"


def test_plate_reader_stage_keeps_raw_reads_in_memory_only() -> None:
    context = FrameContext(frame=Frame(0, 0.0, np.zeros((100, 100, 3), dtype=np.uint8), "gate"))
    VehicleDetectionStage(FakeVehicleDetector()).process(context)

    PlateReaderStage(FakePlateReader(text="AA CT-910")).process(context)

    assert context.metadata["plate_reads"][0].text == "AA CT-910"
    assert any(detection.label == "license_plate" for detection in context.detections)

"""Spike 2 gate pipeline components."""

from heimdall_vision.gate.access import (
    AccessDecision,
    GateAccessPolicy,
    GateAccessStage,
    hash_plate_text,
    sanitize_gate_event_payload,
)
from heimdall_vision.gate.aggregation import GateEventAggregator
from heimdall_vision.gate.size import GateSizeEstimator, GateSizeStage, SizeEstimate
from heimdall_vision.gate.stages import NoOpPlateReader, NoOpVehicleDetector, PlateReaderStage, VehicleDetectionStage

__all__ = [
    "AccessDecision",
    "GateAccessPolicy",
    "GateAccessStage",
    "GateEventAggregator",
    "GateSizeEstimator",
    "GateSizeStage",
    "NoOpPlateReader",
    "NoOpVehicleDetector",
    "PlateReaderStage",
    "SizeEstimate",
    "VehicleDetectionStage",
    "hash_plate_text",
    "sanitize_gate_event_payload",
]

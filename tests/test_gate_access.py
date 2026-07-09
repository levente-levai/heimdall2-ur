import numpy as np

from heimdall_vision.config import GateAccessConfig, PrivacyConfig
from heimdall_vision.gate import GateAccessPolicy, GateAccessStage, hash_plate_text
from heimdall_vision.pipeline import Frame, FrameContext


def _context_with_gate_event(plate_text: str) -> FrameContext:
    context = FrameContext(
        frame=Frame(0, 0.0, np.zeros((10, 10, 3), dtype=np.uint8), "gate"),
    )
    context.add_event(
        "gate_event",
        {
            "event_id": "gate-1",
            "best_plate_text": plate_text,
            "voted_plate_text": plate_text.lower().replace("-", ""),
        },
    )
    return context


def test_gate_access_policy_uses_lax_plate_matching() -> None:
    policy = GateAccessPolicy(GateAccessConfig(allowlist=["AA CT-910"], denylist=["ABC-123"]))

    assert policy.decide("aact910").decision == "allow"
    assert policy.decide("ABC123").decision == "deny"
    assert policy.decide("XYZ-999").decision == "review"


def test_gate_access_stage_hashes_and_redacts_plate_text() -> None:
    privacy = PrivacyConfig(hash_salt="test-salt")
    stage = GateAccessStage(
        policy=GateAccessPolicy(GateAccessConfig(allowlist=["AA CT-910"])),
        privacy=privacy,
    )
    context = _context_with_gate_event("AA CT-910")

    stage.process(context)
    payload = context.events[0].payload

    assert payload["access_decision"]["decision"] == "allow"
    assert payload["plate_text"] == "<plate:redacted>"
    assert payload["plate_hash"] == hash_plate_text("aact910", salt="test-salt")
    assert "best_plate_text" not in payload
    assert "voted_plate_text" not in payload

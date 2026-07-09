"""Gate access rule stub and plate privacy controls."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from heimdall_vision.config import GateAccessConfig, PrivacyConfig
from heimdall_vision.eval import lax_normalize_plate_text
from heimdall_vision.pipeline import FrameContext, Stage


@dataclass(frozen=True, slots=True)
class AccessDecision:
    """Rule-stub access decision."""

    decision: str
    reason: str
    matched_rule: str | None = None

    def to_record(self) -> dict[str, str | None]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "matched_rule": self.matched_rule,
        }


class GateAccessPolicy:
    """Allow/deny-list rule stub using lax plate normalization."""

    def __init__(self, config: GateAccessConfig) -> None:
        self.config = config
        self.allowlist = {lax_normalize_plate_text(plate) for plate in config.allowlist}
        self.denylist = {lax_normalize_plate_text(plate) for plate in config.denylist}

    def decide(self, plate_text: str | None, driver_identity: str | None = None) -> AccessDecision:
        normalized = lax_normalize_plate_text(plate_text)
        if normalized and normalized in self.denylist:
            return AccessDecision("deny", "plate matched denylist", "denylist")
        if normalized and normalized in self.allowlist:
            return AccessDecision("allow", "plate matched allowlist", "allowlist")
        if self.config.identity_hook_enabled and driver_identity:
            return AccessDecision("review", "identity hook placeholder", "identity_hook")
        return AccessDecision(self.config.default_decision, "no matching access rule", "default")


class GateAccessStage(Stage):
    """Enrich gate events with access decisions and privacy-safe plate fields."""

    name = "gate_access"

    def __init__(self, *, policy: GateAccessPolicy, privacy: PrivacyConfig) -> None:
        self.policy = policy
        self.privacy = privacy

    def process(self, context: FrameContext) -> FrameContext:
        for event in context.events:
            if event.kind != "gate_event":
                continue
            raw_plate = event.payload.get("voted_plate_text") or event.payload.get("best_plate_text")
            decision = self.policy.decide(str(raw_plate) if raw_plate else None)
            event.payload["access_decision"] = decision.to_record()
            sanitize_gate_event_payload(event.payload, self.privacy)
        return context


def sanitize_gate_event_payload(payload: dict, privacy: PrivacyConfig) -> dict:
    """Remove raw plate strings from a gate-event payload and add safe fields."""

    raw_values = [
        value
        for key in ("voted_plate_text", "best_plate_text")
        if (value := payload.pop(key, None))
    ]
    raw_plate = str(raw_values[0]) if raw_values else None
    if raw_plate and privacy.hash_plates_at_rest:
        payload["plate_hash"] = hash_plate_text(raw_plate, salt=_resolve_hash_salt(privacy))
    if raw_plate:
        payload["plate_text"] = privacy.redacted_placeholder if privacy.redact_plate_text else raw_plate
    return payload


def hash_plate_text(plate_text: str, *, salt: str) -> str:
    normalized = lax_normalize_plate_text(plate_text)
    return hashlib.sha256(f"{salt}:{normalized}".encode()).hexdigest()


def _resolve_hash_salt(privacy: PrivacyConfig) -> str:
    salt = os.environ.get(privacy.hash_salt_env, "")
    if not salt:
        raise RuntimeError(
            "Plate hashing is enabled but the configured salt environment variable "
            f"{privacy.hash_salt_env!r} is unset or empty."
        )
    return salt

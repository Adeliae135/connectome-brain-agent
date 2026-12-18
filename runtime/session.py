"""Per-conversation temporal state for the brain runtime.

The current cognitive core still contains module-global plasticity buffers. Until
those are made explicit, the daemon serializes all requests through one active
session and does not claim cross-session isolation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class BrainSessionState:
    session_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=utc_now)
    last_activity_at: datetime = field(default_factory=utc_now)
    turn_count: int = 0
    previous_sensory_state: Any = None
    previous_prediction: Any = None
    ssm_state: Any = None
    text_context: Any = None
    cortex_state: Any = None

    def mark_turn(self) -> None:
        self.turn_count += 1
        self.last_activity_at = utc_now()

    def reset_temporal_state(self) -> None:
        self.previous_sensory_state = None
        self.previous_prediction = None
        self.ssm_state = None
        self.text_context = None
        self.cortex_state = None
        self.last_activity_at = utc_now()

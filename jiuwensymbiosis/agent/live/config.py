# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Settings of the live-dialog mode (the optional top-level ``live:`` block).

Every field has a default, so a config without a ``live:`` block runs the mode with the
measured defaults of ``design/live-dialog.md``. The cloud model (reviewer + scene
inventory) is not configured here: it is the conversation's selected ``ModelSpec``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from jiuwensymbiosis.utils.validation import require_positive_number

__all__ = ["LiveConfig"]


@dataclass
class LiveConfig:
    """Endpoints, budgets and motion tuning of the live-dialog mode."""

    decision_url: str = "http://127.0.0.1:8364"
    decision_model: str = "openjev-flash-9b"
    decision_timeout_s: float = 2.0
    # The decision GPU drops its clocks when idle and the first request after that is
    # slower; a 1 s ping keeps the p50 at ~27 ms (measured).
    heartbeat_s: float = 1.0
    reviewer_timeout_s: float = 8.0
    vlm_timeout_s: float = 25.0
    # Extra fields merged into every cloud chat-completions request body. Provider-specific
    # (a switch for non-thinking replies, for example), so none by default.
    cloud_request_extra: dict[str, Any] = field(default_factory=dict)
    # Motion: short-lookahead streaming is what keeps a Piper move preemptible.
    control_hz: float = 50.0
    lookahead_mm: float = 30.0
    # Pause target = pose + lead x velocity (the natural stopping point; measured ~0.22 s).
    pause_lead_s: float = 0.22
    blend_tol_mm: float = 12.0
    precise_tol_mm: float = 3.0
    # How close to the observation pose the arm must be for a scene inventory.
    observe_tol_mm: float = 15.0
    # A streamed move starts within ~0.1 s; no progress for this long means the target is
    # refused (Piper's firmware silently ignores an unreachable pose).
    stall_timeout_s: float = 2.0

    def __post_init__(self) -> None:
        for name in (
            "decision_timeout_s",
            "heartbeat_s",
            "reviewer_timeout_s",
            "vlm_timeout_s",
            "control_hz",
            "lookahead_mm",
            "pause_lead_s",
            "blend_tol_mm",
            "precise_tol_mm",
            "observe_tol_mm",
            "stall_timeout_s",
        ):
            require_positive_number(getattr(self, name), message=f"live.{name} must be finite and positive")
        if not 1.0 <= float(self.control_hz) <= 200.0:
            raise ValueError("live.control_hz must be within [1, 200]")
        for name in ("decision_url", "decision_model"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"live.{name} must be a nonempty string")
        if not isinstance(self.cloud_request_extra, dict):
            raise ValueError("live.cloud_request_extra must be a mapping")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> LiveConfig:
        """Build from the raw ``live:`` block; unknown keys are an error, not ignored."""
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("live must be a mapping")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown live fields: {unknown}")
        return cls(**dict(data))

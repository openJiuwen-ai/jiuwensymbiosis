# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""``build_piper_session`` — one call from YAML to a ready-to-connect session.

handles the detection-server (GroundingDINO + SAM2) sidecar lifecycle and passes
``detector_service_url`` into the Api so the user just does::

    from jiuwensymbiosis.agent import build_robot_agent


    async def run_turn(query, conversation_id):
        session = build_piper_session.from_yaml("configs/piper/<task>.yaml")
        with session:
            agent = build_robot_agent(session)
            try:
                return await agent.invoke({"query": query, "conversation_id": conversation_id})
            finally:
                await agent.close()
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jiuwensymbiosis.adapters._common.builder import make_builder, make_detector_sidecar
from jiuwensymbiosis.adapters.piper.api import PiperApi
from jiuwensymbiosis.adapters.piper.config import PiperConfig
from jiuwensymbiosis.adapters.piper.env import PiperEnv


def _attach_piper_cfg(session, cfg: PiperConfig) -> None:
    """Expose the piper config to InProcessCodeTool-executed code; stop the gripper when a run is cancelled."""
    session.extra_globals["piper_cfg"] = cfg
    session.sidecar_starters.append(_gripper_stop_on_cancel(session))


def _gripper_stop_on_cancel(session) -> Callable[..., Any]:
    """A session starter that ends the gripper commands of a run once its cancel token is set.

    A cancelled run abandons the action it was waiting on, but the close it called keeps
    commanding the gripper. The driver watches the session's cancel token as it stands at each
    check (``PiperEnv.watch_cancel``), so a close or an open that begins after it was set sends
    nothing and a running one ends at its next poll. That is the token of the run now going: one
    ``run_robot_task(cancel_token=...)`` attaches to a session already connected is seen too, and
    once a new token replaces a cancelled one the gripper takes commands again, so a command the
    cancelled run abandoned goes on if the new token arrives before that command's next poll.
    The returned callable, the session's cleanup, stops the watch.
    """

    def start() -> Callable[[], None]:
        def cancelled() -> bool:
            current = getattr(session, "cancel_token", None)
            return current is not None and current.is_set()

        session.env.watch_cancel(cancelled)
        return lambda: session.env.watch_cancel(None)

    return start


def _piper_resource_keys(cfg: PiperConfig) -> tuple[str, ...]:
    """Reserve the local host's CAN interface used by this Piper session."""
    if cfg.can_port is None:
        return ()
    port = str(cfg.can_port).strip()
    return (f"can:{port}",) if port else ()


build_piper_session = make_builder(
    PiperConfig,
    PiperEnv,
    PiperApi,
    resource_keys=_piper_resource_keys,
    # Declarative field mapping: cfg attr → PiperApi __init__ kwarg.
    # "detector.url:detector_service_url" reaches into the nested detector
    # sub-config and renames it for the Api; the rest pass through unchanged.
    api_kwargs_from_cfg=[
        "detector.url:detector_service_url",
        "z_correction_mm",
        "grasp_z_offset_mm",
        "place_z_offset_mm",
    ],
    sidecar_builders=[make_detector_sidecar()],
    managed_detector=True,
    decorate=_attach_piper_cfg,
)

"""Build a session from one ready worker snapshot without owning the worker."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from types import SimpleNamespace

from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.perception.config import DetectorConfig
from jiuwensymbiosis.simulators.common.policy_actions import DUCK_ACTIONS, JUMPER_ACTIONS
from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.common.preview_backends import POLICY_MODES, validate_backend

from ..jumper.api import JumperApi
from ..jumper.env import JumperEnv
from ..jumper.session import bind_jumper
from ..microduck.session import bind_microduck
from .api import (
    SimulationApi,
    SimulationPerceptionApi,
    SimulationPerceptionMotionApi,
    SimulationTruthApi,
    SimulationTruthMotionApi,
)
from .driver import SimulationDriver
from .env import SimulationEnv
from .manipulation import SimulationArmMotionApi, SimulationManipulationApi


def _controller(state: dict, observation_mode: str) -> tuple[str | None, Sequence[str]]:
    mode = (state.get("settings") or {}).get("robot_mode")
    robot = state.get("robot") or {}
    reported = robot.get("policy_actions", ())
    if not isinstance(reported, (list, tuple)) or not all(isinstance(name, str) for name in reported):
        raise ValueError("Invalid simulation policy action list")
    # Legacy workers lack robot_mode. Never choose one of two conflicting action sets.
    if mode is None and reported:
        names = set(reported)
        jumper, duck = bool(names.intersection(JUMPER_ACTIONS)), bool(names.intersection(DUCK_ACTIONS))
        if jumper == duck:
            raise ValueError("Cannot identify a unique controller from legacy policy actions")
        mode = "jumper" if jumper else "microduck"
    backend = state.get("backend")
    if backend is None:
        backend = (state.get("settings") or {}).get("backend")
    if backend is None:
        runtime = state.get("runtime_backend")
        if runtime == "mujoco":
            backend = "mujoco"
        elif runtime in ("genesis_nyx", "genesis_raster"):
            backend = "genesis"
        else:
            backend = "mujoco" if mode in POLICY_MODES else "genesis"
    validate_backend(backend, "inspection" if mode is None else mode)
    native = backend == "mujoco"
    if observation_mode != "visual" and native:
        raise ValueError("Jumper/Microduck 当前支持 RGB 相机观察；RGB-D 感知和真值导航尚未接入。")
    if observation_mode == "perception" and state.get("runtime_backend") == "genesis_raster":
        raise ValueError("Mac Genesis 仅支持动态演示，RGB-D 机器人感知尚未接入；请使用 Linux / NVIDIA。")
    return mode, reported


def _bind_environment(
    driver: SimulationDriver, state: dict, mode: str | None, reported: Sequence[str]
) -> SimulationEnv:
    robot = state.get("robot") or {}
    if mode == "jumper":
        env: SimulationEnv = bind_jumper(driver, reported)
    elif mode == "microduck":
        env = bind_microduck(driver, reported)
    else:
        env = SimulationEnv(driver, state=state)
    # Legacy planar workers supported both axes unless they explicitly opted out.
    env.supports_lateral = robot.get("supports_lateral", True) is True
    if robot.get("relative_navigation", True) is not True:
        driver.relative_navigation = False
        env.capabilities -= {"motion.base"}
        env.supports_lateral = False
    driver.supports_lateral = env.supports_lateral
    return env


def make_session(
    preview: SimulationPreview,
    *,
    cancelled: threading.Event | None = None,
    actions_enabled: bool = True,
    observation_mode: str = "visual",
    detector_config: DetectorConfig | None = None,
) -> RobotSession:
    state = preview.status()
    if state.get("state") != "ready":
        raise ValueError("仿真后台未就绪，无法确认机器人能力。")
    mode, reported = _controller(state, observation_mode)
    actions_enabled = actions_enabled and mode != "inspection"
    driver = SimulationDriver(preview, cancelled, actions_enabled=actions_enabled, observation_mode=observation_mode)
    env = _bind_environment(driver, state, mode, reported)
    api: BaseRobotApi
    starters = []
    detector_config = detector_config or DetectorConfig()
    if observation_mode == "ground_truth":
        if actions_enabled and "motion.tool_pose" in env.capabilities:
            api = (
                SimulationManipulationApi(env) if "grasp.parallel" in env.capabilities else SimulationArmMotionApi(env)
            )
        else:
            api = SimulationTruthMotionApi(env) if actions_enabled else SimulationTruthApi(env)
    elif observation_mode == "perception":
        if detector_config.mode == "disabled":
            raise ValueError("RGB-D perception requires an enabled detector")
        from jiuwensymbiosis.adapters._common.builder import make_detector_sidecar
        from jiuwensymbiosis.perception.detector_client import create_detector_client

        if detector_config.local is not None and not detector_config.local.use_sam2:
            raise ValueError("RGB-D perception requires SAM2 segmentation")
        client = create_detector_client(detector_config, required_backend="gdino_sam2")
        api = (SimulationPerceptionMotionApi if actions_enabled else SimulationPerceptionApi)(env, client)
        env.capabilities |= {"vision.camera", "vision.depth", "vision.detection", "vision.search"}
        if actions_enabled:
            env.capabilities |= {"motion.goal"}
        local = make_detector_sidecar()(SimpleNamespace(detector=detector_config))
        if local is not None:
            starters.append(local)

        def client_starter(token=None):
            client.bind_cancel_token(token)
            return client

        starters.append(client_starter)
    elif isinstance(env, JumperEnv) and actions_enabled:
        api = JumperApi(env)
    elif "motion.base" in env.capabilities:
        api = SimulationApi(env)
    else:
        # Policy-only bodies use the same motion lease through simulation_tools.
        api = BaseRobotApi(env)
    return RobotSession(env=env, api=api, name=env.name, sidecar_starters=starters)

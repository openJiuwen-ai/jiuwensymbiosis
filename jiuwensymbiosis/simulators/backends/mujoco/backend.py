"""MuJoCo preview session, world creation and measured policy reset."""

import math
from contextlib import contextmanager
from pathlib import Path

from ...common.preview_backends import MODES, MUJOCO_VERSION, validate_backend


@contextmanager
def engine_session(startup):
    with startup.phase("mujoco_init"):
        import mujoco

        if mujoco.__version__ != MUJOCO_VERSION:
            raise RuntimeError(f"MuJoCo 后台加载了 {mujoco.__version__}，需要 mujoco-core {MUJOCO_VERSION}。")
    yield


def create_world(settings, directory, revision=0, *, startup=None):
    validate_backend("mujoco", settings.robot_mode)
    factory = MODES[settings.robot_mode].policy_factory
    if factory is None:
        from .scene_runtime import RuntimeScene

        return RuntimeScene(settings, directory, revision, startup=startup)
    return factory(settings, directory, revision, startup=startup)


def reset_world(runtime, settings, directory, *, phase, stopping, startup):
    if settings.robot_mode == "inspection":
        return runtime, runtime.reset(phase=phase, stopping=stopping)
    if runtime.motion.active:
        raise RuntimeError("运动任务仍在执行，不能复位。")
    from ...common.base_motion import measure

    tuning = getattr(runtime.motion, "base", runtime.motion).tuning
    with phase("reset_stop"):
        runtime.stop()
        stable = 0.0
        for _ in range(round(5 / settings.dt)):
            if stopping():
                raise RuntimeError("复位已取消，保留当前世界。")
            runtime.step()
            sample = measure(runtime.robot)
            stopped = (
                math.dist(sample["linear_velocity_m_s"], (0, 0, 0)) < tuning.linear_still
                and math.dist(sample["angular_velocity_rad_s"], (0, 0, 0)) < tuning.angular_still
            )
            stable = stable + settings.dt if stopped else 0.0
            if stable >= tuning.settle_s:
                break
        else:
            raise RuntimeError("复位前未确认停车，保留当前世界。")
    with phase("reset_restore"):
        replacement = create_world(settings, directory, runtime.pose["revision"] + 1, startup=startup)
        previous = runtime.info["instance_id"]
        replacement.cycle = runtime.cycle + 1
        replacement.info["reset_generation"] = replacement.cycle
        try:
            runtime.close()
        except BaseException:
            replacement.close()
            raise
    return replacement, {
        "previous_instance_id": previous,
        "scene_instance_id": replacement.info["instance_id"],
        "reset_generation": replacement.cycle,
        "stop_confirmation": "measured",
    }


def precheck_scene(scene_id: str, directory: Path) -> None:
    """Resolve the asset through the shared index; a native world parses the MJCF when it is created."""
    from ...common.scene_catalog import resolve_scene

    resolve_scene(scene_id)


def synchronize_render() -> None:
    """The OpenGL renderer returns a complete frame, so no device stream is pending."""

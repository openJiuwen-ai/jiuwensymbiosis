"""Worker world port and lazy engine dispatch; no simulation SDK imports."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Protocol

from .preview_backends import validate_backend


class SimulationRuntime(Protocol):
    """The worker's world port, implemented by Genesis and native policy worlds."""

    settings: Any
    directory: Path
    info: dict
    pose: dict
    initial_pose: dict
    robot: Any
    renderer: Any
    motion: Any
    arm_motion: Any
    cameras: dict
    bodies: list
    indoor: Any
    steps: int
    cycle: int
    selection: dict | None

    def step(self) -> None:
        pass

    def close(self) -> None:
        pass

    def build_renderer(self, settings: Any) -> None:
        pass

    def close_renderer(self) -> None:
        pass

    def frame_size(self, name: str) -> tuple[int, int]:
        pass

    def update_camera(self, pose: dict) -> None:
        pass

    def selection_snapshot(self) -> dict | None:
        pass

    def pick(self, u: float, v: float) -> Any:
        pass

    def query_truth(self, operation: str, params: dict) -> dict:
        pass


class SimulationBackend(Protocol):
    """Engine-specific lifecycle used by the common preview worker."""

    def engine_session(self, startup) -> AbstractContextManager:
        pass

    def create_world(self, settings, directory, revision=0, *, startup=None) -> SimulationRuntime:
        pass

    def reset_world(self, runtime, settings, directory, *, phase, stopping, startup):
        pass


def backend_for(name: str) -> SimulationBackend:
    if name == "genesis":
        from ..genesis import backend

        return backend
    if name == "mujoco":
        from ..mujoco import backend as native

        return native
    raise ValueError(f"Unsupported simulation backend: {name}")


def create_runtime(settings, directory, revision=0, *, startup=None) -> SimulationRuntime:
    validate_backend(settings.backend, settings.robot_mode)
    return backend_for(settings.backend).create_world(settings, directory, revision, startup=startup)


def reset_runtime(runtime, settings, directory, *, phase=nullcontext, stopping=lambda: False, startup=None):
    return backend_for(settings.backend).reset_world(
        runtime, settings, directory, phase=phase, stopping=stopping, startup=startup
    )

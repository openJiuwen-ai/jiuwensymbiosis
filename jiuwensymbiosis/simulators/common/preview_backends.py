"""Import-light preview modes and backend capabilities shared by host and worker."""

from __future__ import annotations

import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from .. import _controllers

RobotMode = Literal["inspection", "moz1_wheels", "jumper", "microduck"]
PhysicsBackend = Literal["genesis", "mujoco"]
BackendId = Literal["mujoco", "genesis_raster", "genesis_nyx"]
MUJOCO_VERSION = "4.0.1"


@dataclass(frozen=True)
class PreviewMode:
    label: str
    engines: tuple[PhysicsBackend, ...]
    mobile_factory: Callable[..., Any] | None = None
    policy_factory: Callable[..., Any] | None = None
    extra: str = ""
    modules: tuple[str, ...] = ()
    planning: bool = False


MODES = {
    "inspection": PreviewMode("姿态检视（无控制）", ("genesis", "mujoco")),
    "moz1_wheels": PreviewMode("MOZ1 底盘物理", ("genesis",), mobile_factory=_controllers.moz1_base, planning=True),
    "jumper": PreviewMode(
        "Jumper 六足步态物理",
        ("mujoco",),
        policy_factory=_controllers.jumper_world,
        extra="jumper",
        modules=("mujoco", "onnxruntime"),
    ),
    "microduck": PreviewMode(
        "Microduck 双足步态物理",
        ("mujoco",),
        policy_factory=_controllers.microduck_world,
        extra="microduck",
        modules=("mujoco", "onnxruntime", "bam"),
    ),
}
POLICY_MODES = tuple(mode for mode, spec in MODES.items() if spec.policy_factory is not None)


@dataclass(frozen=True)
class PreviewBackend:
    id: BackendId
    renderer: str
    software_encoding: bool
    depth: bool
    truth: bool
    pick: bool

    @property
    def encoder_name(self) -> str:
        return "libx264 / ultrafast / CRF 23" if self.software_encoding else "NVENC H264 / pinned RGBA / QP 20 / P4"

    @property
    def features(self) -> dict[str, bool]:
        return {"depth": self.depth, "truth": self.truth, "pick": self.pick}


MUJOCO = PreviewBackend("mujoco", "MuJoCo OpenGL", True, False, False, False)
RASTER = PreviewBackend("genesis_raster", "Genesis Rasterizer", True, False, False, False)
NYX = PreviewBackend("genesis_nyx", "Nyx", False, True, True, True)


def validate_backend(backend: str, mode: str) -> None:
    """Validate the explicitly selected engine and controller combination."""
    if backend not in ("genesis", "mujoco") or not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Unsupported simulation backend or robot mode")
    if backend not in MODES[mode].engines:
        raise ValueError(f"{mode} is not supported by {backend}")


def preview_backend(backend: str, platform: str | None = None) -> PreviewBackend:
    if backend == "mujoco":
        return MUJOCO
    if backend != "genesis":
        raise ValueError(f"Unsupported simulation backend: {backend}")
    return RASTER if (platform or sys.platform) == "darwin" else NYX


def required_modules(backend: str, mode: str, platform: str | None = None) -> tuple[str, ...]:
    validate_backend(backend, mode)
    media = ("aiortc", "av", "PIL")
    if backend == "mujoco":
        return ("mujoco", *media, *tuple(n for n in MODES[mode].modules if n != "mujoco"))
    modules = ("genesis", "torch", *media)
    return modules if (platform or sys.platform) == "darwin" else (*modules, "gs_nyx_plugin", "gs_nyx")


def installation_extra(backend: str, mode: str, platform: str | None = None) -> str:
    validate_backend(backend, mode)
    if backend == "mujoco":
        return ",".join(filter(None, ("mujoco", MODES[mode].extra)))
    return "genesis"


def install_spec(
    backend: str,
    mode: str,
    *,
    include_gui: bool = False,
    platform: str | None = None,
) -> str:
    """Return the editable pip target (with cu130 index for Linux Genesis) for one backend/mode."""
    resolved_platform = platform or sys.platform
    extra = installation_extra(backend, mode, resolved_platform)
    if include_gui:
        extra = f"gui,{extra}"
    spec = f"'.[{extra}]'"
    if backend == "genesis" and resolved_platform == "linux":
        spec += " --extra-index-url https://download.pytorch.org/whl/cu130"
    return spec


def install_command(
    python: str,
    backend: str,
    mode: str,
    *,
    include_gui: bool = False,
    platform: str | None = None,
) -> str:
    """Return a copyable pip install repair command targeting one specific Python interpreter."""
    spec = install_spec(backend, mode, include_gui=include_gui, platform=platform)
    return f"{shlex.quote(python)} -m pip install -e {spec}"

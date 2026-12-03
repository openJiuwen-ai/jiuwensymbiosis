"""Lightweight simulation environment preflight checks without importing SDKs."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from .catalog import PROFILES

if TYPE_CHECKING or __package__ != "assets":
    from ..common.preview_backends import MUJOCO_VERSION, supports_genesis_assets
    from ..common.worker_python import mujoco_worker_python, worker_environment
else:
    from _standalone import load_module

    MUJOCO_VERSION = load_module("common.preview_backends").MUJOCO_VERSION
    supports_genesis_assets = load_module("common.preview_backends").supports_genesis_assets
    mujoco_worker_python = load_module("common.worker_python").mujoco_worker_python
    worker_environment = load_module("common.worker_python").worker_environment

__all__ = [
    "EnvironmentPreflight",
    "GpuInfo",
    "PackageCheck",
    "ProfilePreflight",
    "check_environment",
]

ProfileStatus = Literal["ready", "missing_deps", "unsupported_platform"]

MUJOCO_INSTALL_CMD = "python -m pip install -e '.[gui,mujoco,jumper,microduck]'"
GENESIS_LINUX_INSTALL_CMD = (
    "python -m pip install -e '.[gui,genesis]' --extra-index-url https://download.pytorch.org/whl/cu130"
)
GENESIS_MACOS_DEMO_CMD = "python -m pip install -e '.[gui,genesis]'"
HF_HUB_INSTALL_CMD = "python -m pip install -e '.[simulator-assets]'"


@dataclass(frozen=True)
class PackageCheck:
    name: str
    distribution: str
    installed: bool
    version: str | None = None
    expected: str | None = None
    ok: bool = False
    detail: str = ""


@dataclass(frozen=True)
class GpuInfo:
    available: bool
    name: str | None = None
    driver_version: str | None = None
    memory: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class ProfilePreflight:
    profile_id: str
    title: str
    backend: str
    status: ProfileStatus
    ready: bool
    platform_supported: bool
    summary: str
    checks: list[PackageCheck] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    install_commands: list[str] = field(default_factory=list)
    resolved_python: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvironmentPreflight:
    platform: str
    machine: str
    python_version: str
    python_executable: str
    git_available: bool
    git_lfs_available: bool
    huggingface_hub_available: bool
    gpu: GpuInfo
    profiles: dict[str, ProfilePreflight]

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "machine": self.machine,
            "python_version": self.python_version,
            "python_executable": self.python_executable,
            "git_available": self.git_available,
            "git_lfs_available": self.git_lfs_available,
            "huggingface_hub_available": self.huggingface_hub_available,
            "gpu": asdict(self.gpu),
            "profiles": {key: value.to_dict() for key, value in self.profiles.items()},
        }


def _dist_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _probe_nvidia_gpu() -> GpuInfo:
    if sys.platform != "linux":
        return GpuInfo(available=False, detail="非 Linux 平台不支持 NVIDIA Nyx 渲染")
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return GpuInfo(available=False, detail="未检测到 nvidia-smi（缺少 NVIDIA 驱动或无 NVIDIA GPU）")
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return GpuInfo(available=False, detail=f"检测 NVIDIA GPU 失败：{exc}")
    if proc.returncode != 0 or not proc.stdout.strip():
        err = proc.stderr.strip() or "nvidia-smi 返回空结果"
        return GpuInfo(available=False, detail=f"NVIDIA GPU 不可用：{err}")
    first = [part.strip() for part in proc.stdout.strip().splitlines()[0].split(",")]
    name = first[0] if len(first) > 0 else None
    driver = first[1] if len(first) > 1 else None
    memory = first[2] if len(first) > 2 else None
    return GpuInfo(available=True, name=name, driver_version=driver, memory=memory, detail="已检测到 NVIDIA GPU")


def _check_git_lfs() -> bool:
    git_bin = shutil.which("git")
    if not git_bin:
        return False
    try:
        proc = subprocess.run([git_bin, "lfs", "version"], capture_output=True, text=True, timeout=3, check=False)
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _check_package(
    name: str,
    distribution: str,
    *,
    expected_exact: str | None = None,
    expected_contains: str | None = None,
) -> PackageCheck:
    ver = _dist_version(distribution)
    if ver is None:
        return PackageCheck(
            name=name,
            distribution=distribution,
            installed=False,
            version=None,
            expected=expected_exact or expected_contains,
            ok=False,
            detail="未安装",
        )
    if expected_exact and ver != expected_exact:
        return PackageCheck(
            name=name,
            distribution=distribution,
            installed=True,
            version=ver,
            expected=expected_exact,
            ok=False,
            detail=f"当前版本 {ver}，需要 {expected_exact}",
        )
    if expected_contains and expected_contains not in ver:
        return PackageCheck(
            name=name,
            distribution=distribution,
            installed=True,
            version=ver,
            expected=f"包含 {expected_contains}",
            ok=False,
            detail=f"当前版本 {ver}，需要 CUDA 构建（{expected_contains}）",
        )
    return PackageCheck(
        name=name,
        distribution=distribution,
        installed=True,
        version=ver,
        expected=expected_exact or expected_contains,
        ok=True,
        detail=ver,
    )


def _check_mujoco_profile() -> ProfilePreflight:
    checks = [
        _check_package("mujoco-core", "mujoco-core", expected_exact=MUJOCO_VERSION),
        _check_package("aiortc", "aiortc"),
        _check_package("av", "av"),
        _check_package("onnxruntime", "onnxruntime"),
        _check_package("better-actuator-models", "better-actuator-models"),
    ]
    missing = [c.name for c in checks if not c.ok]
    try:
        # Microduck requires all Jumper modules plus bam. This is the worker's own launch probe.
        python = mujoco_worker_python("microduck", worker_environment())
    except (RuntimeError, ValueError) as exc:
        return ProfilePreflight(
            profile_id=PROFILES["mujoco_lite"].id,
            title=PROFILES["mujoco_lite"].title,
            backend=PROFILES["mujoco_lite"].backend,
            status="missing_deps",
            ready=False,
            platform_supported=True,
            summary=f"MuJoCo 后台解释器检查失败：{exc}",
            checks=checks,
            missing=missing,
            install_commands=[MUJOCO_INSTALL_CMD],
        )
    return ProfilePreflight(
        profile_id=PROFILES["mujoco_lite"].id,
        title=PROFILES["mujoco_lite"].title,
        backend=PROFILES["mujoco_lite"].backend,
        status="ready",
        ready=True,
        platform_supported=True,
        summary=f"MuJoCo {MUJOCO_VERSION} 与 Jumper / Microduck 策略依赖已就绪。后台解释器：{python}",
        checks=checks,
        resolved_python=python,
    )


def _check_genesis_profile(gpu: GpuInfo, *, hf_available: bool, git_lfs_available: bool) -> ProfilePreflight:
    warnings: list[str] = []
    if _dist_version("lerobot") is not None:
        warnings.append(
            "检测到当前环境已安装 lerobot（依赖 NumPy<2.3），与 [genesis] 的 NumPy 2.3.5 冲突，建议使用独立虚拟环境。"
        )
    if not hf_available and not git_lfs_available:
        warnings.append(f"下载备选场景 InteriorAgent 需要 huggingface-hub 或 git-lfs，可先执行：{HF_HUB_INSTALL_CMD}")

    if sys.platform == "darwin":
        checks = [
            _check_package("genesis-world", "genesis-world"),
            _check_package("torch", "torch"),
            _check_package("aiortc", "aiortc"),
            _check_package("av", "av"),
        ]
        missing = [c.name for c in checks if not c.ok]
        return ProfilePreflight(
            profile_id=PROFILES["genesis_nyx"].id,
            title=PROFILES["genesis_nyx"].title,
            backend=PROFILES["genesis_nyx"].backend,
            status="unsupported_platform",
            ready=False,
            platform_supported=False,
            summary=(
                "macOS 仅支持 Genesis Rasterizer 动态物理演示，不支持完整 Nyx 光追、USD 室内场景与 URDF 检视；"
                "建议在 macOS 上使用 Profile 1（MuJoCo）。"
            ),
            checks=checks,
            missing=missing,
            warnings=warnings,
            install_commands=[GENESIS_MACOS_DEMO_CMD] if missing else [],
        )

    if not supports_genesis_assets():
        return ProfilePreflight(
            profile_id=PROFILES["genesis_nyx"].id,
            title=PROFILES["genesis_nyx"].title,
            backend=PROFILES["genesis_nyx"].backend,
            status="unsupported_platform",
            ready=False,
            platform_supported=False,
            summary="完整 Genesis / Nyx 写实仿真仅支持 Linux x86_64 + NVIDIA GPU。",
            warnings=warnings,
        )

    checks = [
        _check_package("torch (cu130)", "torch", expected_contains="+cu130"),
        _check_package("genesis-world", "genesis-world"),
        _check_package("gs-nyx", "gs-nyx"),
        _check_package("gs-nyx-plugin", "gs-nyx-plugin"),
        _check_package("usd-core", "usd-core"),
        _check_package("aiortc", "aiortc"),
        _check_package("av", "av"),
    ]
    missing = [c.name for c in checks if not c.ok]
    if not gpu.available:
        warnings.insert(0, gpu.detail or "未检测到可用 NVIDIA GPU，无法运行 Nyx 渲染。")
        return ProfilePreflight(
            profile_id=PROFILES["genesis_nyx"].id,
            title=PROFILES["genesis_nyx"].title,
            backend=PROFILES["genesis_nyx"].backend,
            status="unsupported_platform",
            ready=False,
            platform_supported=False,
            summary="未检测到可用 NVIDIA GPU / 驱动；Nyx 写实渲染需要支持 CUDA 13.0 / OptiX / NVENC 的 NVIDIA GPU。",
            checks=checks,
            missing=missing,
            warnings=warnings,
            install_commands=[GENESIS_LINUX_INSTALL_CMD] if missing else [],
        )
    if missing:
        return ProfilePreflight(
            profile_id=PROFILES["genesis_nyx"].id,
            title=PROFILES["genesis_nyx"].title,
            backend=PROFILES["genesis_nyx"].backend,
            status="missing_deps",
            ready=False,
            platform_supported=True,
            summary=f"已检测到 {gpu.name or 'NVIDIA GPU'}，但当前 Python 环境缺少 Genesis / Nyx 依赖：{', '.join(missing)}。",
            checks=checks,
            missing=missing,
            warnings=warnings,
            install_commands=[GENESIS_LINUX_INSTALL_CMD],
        )
    return ProfilePreflight(
        profile_id=PROFILES["genesis_nyx"].id,
        title=PROFILES["genesis_nyx"].title,
        backend=PROFILES["genesis_nyx"].backend,
        status="ready",
        ready=True,
        platform_supported=True,
        summary=f"已就绪：{gpu.name or 'NVIDIA GPU'}（驱动 {gpu.driver_version or '未知'}），Genesis / Nyx 与 USD 依赖齐全。",
        checks=checks,
        warnings=warnings,
        resolved_python=sys.executable,
    )


def check_environment() -> EnvironmentPreflight:
    """Inspect current host capabilities and Python dependencies without importing heavy SDKs."""
    gpu = _probe_nvidia_gpu()
    git_available = shutil.which("git") is not None
    git_lfs_available = _check_git_lfs() if git_available else False
    hf_available = _has_module("huggingface_hub")
    return EnvironmentPreflight(
        platform=sys.platform,
        machine=platform.machine(),
        python_version=platform.python_version(),
        python_executable=sys.executable,
        git_available=git_available,
        git_lfs_available=git_lfs_available,
        huggingface_hub_available=hf_available,
        gpu=gpu,
        profiles={
            "mujoco_lite": _check_mujoco_profile(),
            "genesis_nyx": _check_genesis_profile(gpu, hf_available=hf_available, git_lfs_available=git_lfs_available),
        },
    )

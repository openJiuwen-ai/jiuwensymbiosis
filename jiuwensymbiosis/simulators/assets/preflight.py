"""Lightweight simulation environment preflight checks without importing SDKs."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from .catalog import PROFILES

if TYPE_CHECKING or __package__ != "assets":
    from ..common.preview_backends import MODES, MUJOCO_VERSION, install_command, required_modules
    from ..common.worker_python import (
        WorkerDependencyError,
        configured_interpreter,
        inspect_interpreter,
        mujoco_worker_python,
        worker_environment,
    )
else:
    from _standalone import load_module

    _preview_backends = load_module("common.preview_backends")
    MUJOCO_VERSION = _preview_backends.MUJOCO_VERSION
    MODES = _preview_backends.MODES
    install_command = _preview_backends.install_command
    required_modules = _preview_backends.required_modules
    WorkerDependencyError = load_module("common.worker_python").WorkerDependencyError
    mujoco_worker_python = load_module("common.worker_python").mujoco_worker_python
    configured_interpreter = load_module("common.worker_python").configured_interpreter
    inspect_interpreter = load_module("common.worker_python").inspect_interpreter
    worker_environment = load_module("common.worker_python").worker_environment

__all__ = [
    "EnvironmentPreflight",
    "GpuInfo",
    "PackageCheck",
    "ProfilePreflight",
    "SourceToolCheck",
    "check_environment",
    "check_source_tools",
]

ProfileStatus = Literal["ready", "missing_deps", "unsupported_platform"]

HF_HUB_INSTALL_CMD = "python -m pip install 'huggingface-hub>=1.0,<3'"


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
class SourceToolCheck:
    source_type: str
    ready: bool
    missing: list[str] = field(default_factory=list)
    detail: str = ""
    install_commands: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    engine_version: str | None = None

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
    mujoco_modes: dict[str, ProfilePreflight] = field(default_factory=dict)

    genesis_variants: dict[str, ProfilePreflight] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genesis_variants": {key: value.to_dict() for key, value in self.genesis_variants.items()},
            "platform": self.platform,
            "machine": self.machine,
            "python_version": self.python_version,
            "python_executable": self.python_executable,
            "git_available": self.git_available,
            "git_lfs_available": self.git_lfs_available,
            "huggingface_hub_available": self.huggingface_hub_available,
            "gpu": asdict(self.gpu),
            "mujoco_modes": {key: value.to_dict() for key, value in self.mujoco_modes.items()},
            "profiles": {key: value.to_dict() for key, value in self.profiles.items()},
        }


def _dist_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _has_module(module_name: str) -> bool:
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def check_source_tools(source_type: str) -> SourceToolCheck:
    """Check only the download tools needed for one asset source type.

    Never probes GPUs, physics engines, or worker Python environments.
    """
    if source_type == "git_robot":
        if shutil.which("git") is not None:
            return SourceToolCheck(source_type=source_type, ready=True, detail="git 可用")
        return SourceToolCheck(
            source_type=source_type,
            ready=False,
            missing=["git"],
            detail="未检测到 git 命令，请先安装 git 后重试。",
        )
    if source_type == "hf_dataset":
        if _has_module("huggingface_hub"):
            return SourceToolCheck(source_type=source_type, ready=True, detail="huggingface-hub 可用")
        if _check_git_lfs():
            return SourceToolCheck(source_type=source_type, ready=True, detail="git-lfs 可用")
        return SourceToolCheck(
            source_type=source_type,
            ready=False,
            missing=["huggingface-hub", "git-lfs"],
            detail=f"下载 HuggingFace 数据集需要安装 huggingface-hub 或 git-lfs。推荐执行：{HF_HUB_INSTALL_CMD}",
            install_commands=[HF_HUB_INSTALL_CMD],
        )
    if source_type == "local_import":
        return SourceToolCheck(source_type=source_type, ready=True, detail="本地目录导入无需额外下载工具")
    raise ValueError(f"未知的资产来源类型：{source_type}")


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
    versions: dict[str, str] | None = None,
) -> PackageCheck:
    ver = _dist_version(distribution) if versions is None else versions.get(distribution)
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


def _mujoco_version(python: str) -> str | None:
    if python == sys.executable:
        return _dist_version("mujoco-core") or _dist_version("mujoco")
    script = (
        "from importlib.metadata import distributions; "
        "v = {d.metadata['Name'].lower(): d.version for d in distributions()}; "
        "print(v.get('mujoco-core') or v.get('mujoco') or '')"
    )
    try:
        probe = subprocess.run([python, "-I", "-c", script], capture_output=True, text=True, timeout=4, check=True)
        return probe.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _check_mujoco_profile(mode: str = "microduck") -> ProfilePreflight:
    try:
        python = mujoco_worker_python(mode, worker_environment())
    except (RuntimeError, ValueError) as exc:
        commands = []
        missing = []
        if isinstance(exc, WorkerDependencyError):
            commands.append(install_command(exc.python, "mujoco", mode, platform=sys.platform))
            missing.append(exc.detail)
        return ProfilePreflight(
            profile_id="mujoco_lite",
            title=PROFILES["mujoco_lite"].title,
            backend="mujoco",
            status="missing_deps",
            ready=False,
            platform_supported=True,
            summary=f"MuJoCo 后台解释器检查失败：{exc.detail if isinstance(exc, WorkerDependencyError) else exc}",
            missing=missing,
            install_commands=commands,
            resolved_python=exc.python if isinstance(exc, WorkerDependencyError) else None,
            engine_version=_mujoco_version(exc.python) if isinstance(exc, WorkerDependencyError) else None,
        )
    return ProfilePreflight(
        profile_id="mujoco_lite",
        title=PROFILES["mujoco_lite"].title,
        backend="mujoco",
        status="ready",
        ready=True,
        platform_supported=True,
        summary=f"MuJoCo {MUJOCO_VERSION} （{MODES[mode].label}）运行依赖已就绪。后台解释器：{python}",
        resolved_python=python,
        engine_version=MUJOCO_VERSION,
    )


def _check_genesis_profile(
    gpu: GpuInfo,
    *,
    hf_available: bool,
    git_lfs_available: bool,
    demo: bool = False,
    mode: str = "inspection",
) -> ProfilePreflight:
    warnings: list[str] = []
    if not hf_available and not git_lfs_available:
        warnings.append(f"下载备选场景 InteriorAgent 需要 huggingface-hub 或 git-lfs，可先执行：{HF_HUB_INSTALL_CMD}")

    macos = sys.platform == "darwin"
    if not macos and (sys.platform != "linux" or platform.machine() not in {"x86_64", "AMD64"}):
        return ProfilePreflight(
            profile_id="genesis_nyx",
            title=PROFILES["genesis_nyx"].title,
            backend="genesis",
            status="unsupported_platform",
            ready=False,
            platform_supported=False,
            summary="完整 Genesis / Nyx 写实仿真仅支持 Linux x86_64 + NVIDIA GPU。",
            warnings=warnings,
        )

    packages: tuple[str, ...] = ("torch", "genesis-world", "pillow", "aiortc", "av")
    if not macos:
        packages += ("gs-nyx", "gs-nyx-plugin", "usd-core")
    versions: dict[str, str] | None = None
    probe_error = ""
    interpreter_invalid = False
    python = sys.executable
    try:
        environment = worker_environment()
        configured = configured_interpreter("genesis", environment)
        if configured is not None:
            python = configured
            missing_modules, versions = inspect_interpreter(
                python, environment, required_modules("genesis", mode), (*packages, "lerobot")
            )
            if missing_modules:
                probe_error = f"{python} 缺少 {', '.join(missing_modules)}"
    except (RuntimeError, ValueError) as exc:
        interpreter_invalid = True
        probe_error = str(exc)
    if (
        not macos
        and not interpreter_invalid
        and (_dist_version("lerobot") if versions is None else versions.get("lerobot")) is not None
    ):
        warnings.append("Genesis 环境已安装 lerobot（依赖 NumPy<2.3），与 [genesis] 的 NumPy 2.3.5 冲突。")
    checks = (
        []
        if interpreter_invalid
        else [
            _check_package(
                "torch" if macos else "torch (cu130)",
                "torch",
                expected_contains=None if macos else "+cu130",
                versions=versions,
            ),
            *(_check_package("Pillow" if name == "pillow" else name, name, versions=versions) for name in packages[1:]),
        ]
    )
    missing = [c.name for c in checks if not c.ok]
    install_commands = []
    if not interpreter_invalid and (missing or probe_error):
        install_commands.append(
            install_command(
                python,
                "genesis",
                "inspection" if macos else mode,
                include_gui=configured is None,
                platform=sys.platform,
            )
        )
    if macos:
        if demo and platform.machine() == "arm64":
            ready = not missing and not probe_error
            return ProfilePreflight(
                profile_id="genesis_nyx",
                title="Genesis Rasterizer · 内置演示",
                backend="genesis",
                status="ready" if ready else "missing_deps",
                ready=ready,
                platform_supported=True,
                summary=probe_error or (f"内置演示缺少 {', '.join(missing)}" if missing else "内置演示环境已就绪"),
                checks=checks,
                missing=missing,
                warnings=warnings,
                install_commands=install_commands,
                resolved_python=None if interpreter_invalid else python,
            )
        return ProfilePreflight(
            profile_id="genesis_nyx",
            title=PROFILES["genesis_nyx"].title,
            backend="genesis",
            status="unsupported_platform",
            ready=False,
            platform_supported=False,
            summary=(
                "macOS 仅支持 Genesis Rasterizer 动态物理演示，不支持完整 Nyx 光追、USD 室内场景与 URDF 检视；"
                "建议在 macOS 上使用 Profile 1（MuJoCo）。"
            ),
            checks=checks,
            missing=missing,
            warnings=[*warnings, probe_error] if probe_error else warnings,
        )

    if not gpu.available:
        if probe_error:
            warnings.append(probe_error)
        warnings.insert(0, gpu.detail or "未检测到可用 NVIDIA GPU，无法运行 Nyx 渲染。")
        return ProfilePreflight(
            profile_id="genesis_nyx",
            title=PROFILES["genesis_nyx"].title,
            backend="genesis",
            status="unsupported_platform",
            ready=False,
            platform_supported=False,
            summary="未检测到可用 NVIDIA GPU / 驱动；Nyx 写实渲染需要支持 CUDA 13.0 / OptiX / NVENC 的 NVIDIA GPU。",
            checks=checks,
            missing=missing,
            warnings=warnings,
            install_commands=install_commands,
            resolved_python=None if interpreter_invalid else python,
        )
    if missing or probe_error:
        return ProfilePreflight(
            profile_id="genesis_nyx",
            title=PROFILES["genesis_nyx"].title,
            backend="genesis",
            status="missing_deps",
            ready=False,
            platform_supported=True,
            summary=probe_error
            or f"已检测到 {gpu.name or 'NVIDIA GPU'}，但目标 Python 环境缺少 Genesis / Nyx 依赖：{', '.join(missing)}。",
            checks=checks,
            missing=missing,
            warnings=warnings,
            install_commands=install_commands,
            resolved_python=None if interpreter_invalid else python,
        )
    return ProfilePreflight(
        profile_id="genesis_nyx",
        title=PROFILES["genesis_nyx"].title,
        backend="genesis",
        status="ready",
        ready=True,
        platform_supported=True,
        summary=f"已就绪：{gpu.name or 'NVIDIA GPU'}（驱动 {gpu.driver_version or '未知'}），Genesis / Nyx 与 USD 依赖齐全。",
        checks=checks,
        warnings=warnings,
        resolved_python=python,
    )


def check_environment(mujoco_mode: str = "microduck", genesis_demo: bool = False) -> EnvironmentPreflight:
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
            "mujoco_lite": _check_mujoco_profile(mujoco_mode),
            "genesis_nyx": _check_genesis_profile(
                gpu, hf_available=hf_available, git_lfs_available=git_lfs_available, demo=genesis_demo
            ),
        },
    )


def check_catalog_environment(profiles: dict[str, Any]) -> EnvironmentPreflight:
    candidates = profiles["mujoco_lite"]["candidate_presets"]
    recommended = candidates[0]["robot_mode"]
    report = check_environment(recommended, profiles["genesis_nyx"]["launch_preset"]["scene_id"] == "demo")
    modes = {recommended: report.profiles["mujoco_lite"]}
    for preset in candidates[1:]:
        mode = preset["robot_mode"]
        modes[mode] = _check_mujoco_profile(mode)
    recommended_genesis = profiles["genesis_nyx"]["launch_preset"]
    kind = "demo" if recommended_genesis["scene_id"] == "demo" else "external"
    variants = {kind: report.profiles["genesis_nyx"]}
    if kind == "external":
        variants["demo"] = _check_genesis_profile(
            report.gpu,
            hf_available=report.huggingface_hub_available,
            git_lfs_available=report.git_lfs_available,
            demo=True,
        )
    return replace(report, mujoco_modes=modes, genesis_variants=variants)


def recheck_preset(preset: dict[str, Any]) -> ProfilePreflight:
    if preset["backend"] == "mujoco":
        return _check_mujoco_profile(preset["robot_mode"])
    return _check_genesis_profile(
        _probe_nvidia_gpu(),
        hf_available=_has_module("huggingface_hub"),
        git_lfs_available=_check_git_lfs(),
        demo=preset["scene_id"] == "demo",
        mode=preset.get("robot_mode", "inspection"),
    )

"""Resolve the renderer's interpreter without importing a physics SDK in the host."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .._paths import simulator_root, source_checkout
from .preview_backends import MUJOCO_VERSION, installation_extra, required_modules

MUJOCO_PYTHON_ENV = "JIUWEN_MUJOCO_PYTHON"

_PROBE = """
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import sys

expected, *modules = sys.argv[1:]
try:
    import mujoco
except Exception as exc:
    print(f"无法导入 mujoco（{type(exc).__name__}）")
    sys.exit(1)

try:
    core = version("mujoco-core")
except PackageNotFoundError:
    core = "未安装"
if mujoco.__version__ != expected or core != expected:
    print(f"加载的 mujoco 为 {mujoco.__version__}，mujoco-core 为 {core}")
    sys.exit(1)

missing = [name for name in modules if find_spec(name) is None]
if missing:
    print(f"缺少 {', '.join(missing)}")
    sys.exit(1)
"""


def _probe_mujoco(python: str, modules: tuple[str, ...], environment: dict[str, str]) -> str | None:
    try:
        check = subprocess.run(
            [python, "-P", "-c", _PROBE, MUJOCO_VERSION, *modules],
            env=environment,
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "依赖检查超时"
    except OSError:
        return "无法运行此 Python"
    if check.returncode == 0:
        return None
    messages = check.stdout.strip().splitlines()
    return messages[-1] if messages else "无法检查 MuJoCo 依赖"


def mujoco_worker_python(mode: str, environment: dict[str, str]) -> str:
    override = configured_interpreter("mujoco", environment)
    if override is not None:
        candidates = [override]
    else:
        candidates = [sys.executable]
        checkout = source_checkout()
        if checkout is not None:
            fallback = checkout / ".venv-sim4/bin/python"
            # Resolving the venv symlink would run the base interpreter instead.
            if fallback.is_file() and str(fallback) != sys.executable:
                candidates.append(str(fallback))

    modules = required_modules("mujoco", mode)
    failures: list[str] = []
    for python in candidates:
        error = _probe_mujoco(python, modules, environment)
        if error is None:
            return python
        if not failures:
            first_error = error
        failures.append(f"{python}（{error}）")
    extra = installation_extra("mujoco", mode)
    message = (
        f"MuJoCo 需要 mujoco-core {MUJOCO_VERSION}。已检查 {'、'.join(failures)}。"
        f"请在独立环境安装 .[{extra}]，或用 {MUJOCO_PYTHON_ENV} 指向该环境的 Python。"
    )
    raise WorkerDependencyError(message, candidates[0], first_error)


GENESIS_PYTHON_ENV = "JIUWEN_GENESIS_PYTHON"


def configured_interpreter(backend: str, environment: dict[str, str]) -> str | None:
    key = {"genesis": GENESIS_PYTHON_ENV, "mujoco": MUJOCO_PYTHON_ENV}[backend]
    if key not in environment:
        return None
    path = Path(environment[key]).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise RuntimeError(f"{key}={environment[key]!r} 必须指向已安装 {backend} 的 Python 绝对路径。")
    # Preserve venv symlinks: resolving one can select the base installation.
    return str(path)


_PYTHON_INVENTORY = """
import json, sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

modules, packages = json.loads(sys.argv[1])
missing = [name for name in modules if find_spec(name) is None]
versions = {}
for name in packages:
    try:
        versions[name] = version(name)
    except PackageNotFoundError:
        pass
print(json.dumps([missing, versions]))
"""


def inspect_interpreter(
    python: str, environment: dict[str, str], modules: tuple[str, ...], packages: tuple[str, ...] = ()
) -> tuple[list[str], dict[str, str]]:
    """Check the selected interpreter without loading a physics SDK into the host."""
    try:
        result = subprocess.run(
            [python, "-P", "-c", _PYTHON_INVENTORY, json.dumps((modules, packages))],
            env=environment,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        missing, versions = json.loads(result.stdout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"检查 Python 解释器超时：{python}") from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f"无法检查 Python 解释器：{python}") from exc
    return missing, versions


# Rendering, dynamic libraries, device selection, caches and locale only.
# Provider keys, proxy credentials and arbitrary host variables are not required.
_WORKER_ENV_KEYS = frozenset(
    {
        "HOME",
        "PATH",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "CUDA_CACHE_PATH",
        "GS_CACHE_FILE_PATH",
        "JIUWEN_GENESIS_CACHE_DIR",
        "JIUWENSYMBIOSIS_GENESIS_SCENE_CACHE",
        "TORCH_EXTENSIONS_DIR",
        "NUMBA_CACHE_DIR",
        "MPLCONFIGDIR",
        "MOZ1_XRDF",
        "PYTHONDONTWRITEBYTECODE",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "VK_ICD_FILENAMES",
        "VK_DRIVER_FILES",
        "VK_LAYER_PATH",
        "__GLX_VENDOR_LIBRARY_NAME",
        "__NV_PRIME_RENDER_OFFLOAD",
        "EGL_PLATFORM",
        "CONDA_PREFIX",
        "VIRTUAL_ENV",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "QD_NUM_THREADS",
        "JIUWEN_GENESIS_MACOS_BACKEND",
        "JIUWENSYMBIOSIS_RUNTIME_DIR",
        MUJOCO_PYTHON_ENV,
        GENESIS_PYTHON_ENV,
    }
)


class WorkerDependencyError(RuntimeError):
    """A worker probe failed for an existing interpreter."""

    def __init__(self, message: str, python: str, detail: str) -> None:
        super().__init__(message)
        self.python = python
        self.detail = detail


def worker_environment() -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if key in _WORKER_ENV_KEYS}
    cache_path = os.environ.get("QD_OFFLINE_CACHE_FILE_PATH")
    if cache_path is not None:
        if not cache_path.strip() or any(char in cache_path for char in ("\0", "\n", "\r")):
            raise ValueError("QD_OFFLINE_CACHE_FILE_PATH must be a non-empty local directory path")
        # Popen runs in state_dir. Resolve relative paths in the parent's cwd,
        # before crossing that boundary, without creating or clearing a cache.
        path = Path(cache_path).expanduser().resolve()
        if path.exists() and not path.is_dir():
            raise ValueError("QD_OFFLINE_CACHE_FILE_PATH must name a directory")
        environment["QD_OFFLINE_CACHE_FILE_PATH"] = str(path)
    cache_size = os.environ.get("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES")
    if cache_size is not None:
        decimal = cache_size.isascii() and cache_size.isdecimal() and len(cache_size) <= 10
        if not decimal or not 1 <= int(cache_size) <= 2147483647:
            raise ValueError("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES must be an integer in 1..2147483647 bytes")
        environment["QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES"] = str(int(cache_size))
    # Freeze the same data root for the subprocess, independent of its working directory.
    environment["JIUWENSYMBIOSIS_SIMULATOR_HOME"] = str(simulator_root())
    return environment

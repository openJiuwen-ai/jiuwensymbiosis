"""Resolve the renderer's interpreter without importing a physics SDK in the host."""

from __future__ import annotations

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
    override = environment.get(MUJOCO_PYTHON_ENV)
    if override is not None:
        configured = Path(override).expanduser()
        if not configured.is_absolute() or not configured.is_file():
            raise RuntimeError(f"{MUJOCO_PYTHON_ENV} 必须指向已安装 MuJoCo 的 Python 绝对路径。")
        candidates = [str(configured)]
    else:
        candidates = [sys.executable]
        checkout = source_checkout()
        if checkout is not None:
            fallback = checkout / ".venv-sim4/bin/python"
            # Resolving the venv symlink would run the base interpreter instead.
            if fallback.is_file() and str(fallback) != sys.executable:
                candidates.append(str(fallback))

    modules = required_modules("mujoco", mode)
    failures = []
    for python in candidates:
        error = _probe_mujoco(python, modules, environment)
        if error is None:
            return python
        failures.append(f"{python}（{error}）")
    extra = installation_extra("mujoco", mode)
    raise RuntimeError(
        f"MuJoCo 需要 mujoco-core {MUJOCO_VERSION}。已检查 {'、'.join(failures)}。"
        f"请在独立环境安装 .[{extra}]，或用 {MUJOCO_PYTHON_ENV} 指向该环境的 Python。"
    )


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
        "JIUWENSYMBIOSIS_GENESIS_SCENE_CACHE",
        "JIUWENSYMBIOSIS_RUNTIME_DIR",
        MUJOCO_PYTHON_ENV,
    }
)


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

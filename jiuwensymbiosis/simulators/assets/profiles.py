"""Declarative simulation asset profiles, provisioning, local import, and phased jobs."""

from __future__ import annotations

import errno
import json
import logging
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import urllib.error
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING or __package__ != "assets":
    from .._paths import simulator_root
else:
    from _paths import simulator_root
from .catalog import (
    ASSET_ITEMS,
    GIT_ROBOTS,
    INTERIORAGENT_REPO_ID,
    INTERIORAGENT_REVISION,
    INTERIORAGENT_URL,
    MOZ1_OFFICIAL_URL,
    PROFILES,
    AssetItemSpec,
    ProfileSpec,
    asset_backend,
    build_candidate_presets,
    is_runnable_asset,
    robot_mode_for,
    root_entry,
)
from .config import AssetConfig, RootSpec, load_config
from .downloads import (
    DownloadCancelled,
    check_cancelled,
    download_snapshot,
    fetch_pinned_git_repo,
    publish_directory,
)
from .index import AssetLibrary
from .models import Asset, AssetError
from .preflight import HF_HUB_INSTALL_CMD, check_source_tools
from .probe import probe_urdf
from .registry import PreScannedRoot, check_root_targets, prescan_root, rebuild_asset_index, register_root_entry
from .robot_assets import complete_policies, fetch_assets, register_robot, verify_galbot_release, verify_policy_bundle
from .scanners import ScanResult, scan_root

if TYPE_CHECKING:
    from .jobs import AssetJobState as AssetJobState
    from .jobs import AssetProvisioner as AssetProvisioner
    from .jobs import JobStatus as JobStatus
    from .jobs import StepStatus as StepStatus

__all__ = [
    "ASSET_ITEMS",
    "AssetItemSpec",
    "AssetJobState",
    "AssetOperationError",
    "AssetProvisioner",
    "ClassifiedError",
    "ErrorCategory",
    "INTERIORAGENT_REPO_ID",
    "INTERIORAGENT_REVISION",
    "INTERIORAGENT_URL",
    "MOZ1_OFFICIAL_URL",
    "PROFILES",
    "ProfileSpec",
    "classify_error",
    "classify_error_detail",
    "default_storage_dir",
    "fetch_interioragent",
    "import_local_asset",
    "inspect_profiles",
    "install_item",
    "install_profile",
    "load_storage_dir",
    "rebuild_asset_index",
    "save_storage_dir",
]

_DEFAULT_PREFERENCES_PATH = Path.home() / ".jiuwensymbiosis" / "simulator_assets_preferences.json"
_DEFAULT_SCAN_ROOT = scan_root

logger = logging.getLogger("jiuwensymbiosis.simulators.assets.profiles")

ErrorCategory = Literal["disk_full", "permission_denied", "network_error", "cancelled", "other"]


def _effective_scanner():
    return scan_root if scan_root is not _DEFAULT_SCAN_ROOT else None


@dataclass(frozen=True)
class ClassifiedError:
    category: ErrorCategory
    message: str
    root_cause: str
    is_network: bool


class AssetOperationError(AssetError):
    """Asset provisioning error with structured category and network-cause attribution."""

    def __init__(
        self,
        message: str,
        *,
        network_hint: bool = False,
        category: ErrorCategory | None = None,
        root_cause: str | None = None,
    ) -> None:
        super().__init__(message)
        self.network_hint = network_hint
        self.category: ErrorCategory = category or ("network_error" if network_hint else "other")
        self.root_cause = root_cause if root_cause is not None else message


def default_storage_dir() -> Path:
    """Default user-level storage directory for downloaded simulation assets."""
    return (Path.home() / ".jiuwensymbiosis" / "simulators" / "assets").expanduser()


def load_storage_dir(preferences_path: Path | None = None) -> Path:
    """Read the user's preferred asset download directory without creating files."""
    path = preferences_path or _DEFAULT_PREFERENCES_PATH
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            raw = data.get("storage_dir") if isinstance(data, dict) else None
            if isinstance(raw, str) and raw.strip():
                candidate = Path(raw).expanduser()
                if candidate.is_absolute():
                    return candidate.resolve()
    except (OSError, ValueError):
        pass
    return default_storage_dir()


def save_storage_dir(directory: Path | str, preferences_path: Path | None = None) -> Path:
    """Persist a user-selected absolute storage directory atomically."""
    raw = str(directory).strip()
    if not raw:
        raise AssetError("资产存储路径不能为空。")
    resolved = Path(raw).expanduser()
    if not resolved.is_absolute():
        raise AssetError(f"资产存储路径必须为绝对路径（可使用 ~ 开头）：{raw}")
    resolved = resolved.resolve()
    path = preferences_path or _DEFAULT_PREFERENCES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, ValueError):
            payload = {}
    payload["storage_dir"] = str(resolved)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    return resolved


_DISK_FULL_MARKERS = (
    "no space left on device",
    "enospc",
    "disk quota exceeded",
    "edquot",
    "not enough space",
    "disk full",
    "insufficient disk space",
    "磁盘空间不足",
)

_PERMISSION_DENIED_MARKERS = (
    "permission denied",
    "eacces",
    "eperm",
    "operation not permitted",
    "read-only file system",
    "erofs",
    "access is denied",
    "权限不足",
    "拒绝访问",
)

_NETWORK_MARKERS = (
    "could not resolve host",
    "failed to connect",
    "connection timed out",
    "connection reset",
    "connection refused",
    "temporary failure in name resolution",
    "name or service not known",
    "unable to access",
    "network is unreachable",
    "eof occurred in violation of protocol",
    "remote end hung up",
    "http error",
    "read timed out",
    "connecttimeout",
    "max retries exceeded",
    "proxy error",
    "early eof",
    "recv failure",
    "certificate verify failed",
    "gnutls",
)

_TLS_WORD_RE = re.compile(r"\b(?:ssl|tls)\b", re.IGNORECASE)


def _decode_stream(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, str):
        return value.strip()
    return ""


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    while queue:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        if isinstance(current, urllib.error.URLError) and isinstance(current.reason, BaseException):
            queue.append(current.reason)
        if current.__cause__ is not None:
            queue.append(current.__cause__)
        if current.__context__ is not None:
            queue.append(current.__context__)
    return chain


def _extract_diagnostic_text(chain: Sequence[BaseException]) -> tuple[str, list[str]]:
    """Return ``(searchable_text, non_empty_lines)`` without letting subprocess cmd URLs mask stderr."""
    searchable_parts: list[str] = []
    display_lines: list[str] = []
    for err in chain:
        if isinstance(err, subprocess.CalledProcessError):
            stream = _decode_stream(err.stderr) or _decode_stream(err.output)
            if stream:
                searchable_parts.append(stream)
                display_lines.extend(line.strip() for line in stream.splitlines() if line.strip())
            else:
                # Subprocess failed without stderr/stdout: preserve message for display,
                # but do not scan cmd URLs/tokens for transport attribution.
                fallback = str(err).strip() or type(err).__name__
                display_lines.append(fallback)
        elif isinstance(err, subprocess.TimeoutExpired):
            stream = _decode_stream(err.stderr) or _decode_stream(err.output)
            detail = stream or str(err).strip() or type(err).__name__
            searchable_parts.append(detail)
            display_lines.extend(line.strip() for line in detail.splitlines() if line.strip())
        else:
            detail = str(err).strip() or type(err).__name__
            searchable_parts.append(detail)
            display_lines.extend(line.strip() for line in detail.splitlines() if line.strip())
    return "\n".join(searchable_parts), display_lines


def _pick_root_cause(lines: list[str], markers: tuple[str, ...] = (), *, regex: re.Pattern[str] | None = None) -> str:
    if not lines:
        return "未知错误"
    for line in reversed(lines):
        lower = line.lower()
        if any(marker in lower for marker in markers) or (regex is not None and regex.search(line)):
            return line
    return lines[-1]


def classify_error_detail(exc: Exception, *, source: str = "") -> ClassifiedError:
    """Classify an asset provisioning error into a distinct category while preserving root cause."""
    if isinstance(exc, AssetOperationError):
        return ClassifiedError(
            category=exc.category,
            message=str(exc),
            root_cause=exc.root_cause,
            is_network=exc.network_hint,
        )

    chain = _exception_chain(exc)
    if any(isinstance(err, DownloadCancelled) for err in chain):
        detail = str(exc).strip() or "已取消下载。"
        return ClassifiedError(category="cancelled", message=detail, root_cause=detail, is_network=False)

    diagnostic_text, lines = _extract_diagnostic_text(chain)
    lower_diag = diagnostic_text.lower()

    is_disk_full = any(isinstance(err, OSError) and err.errno in {errno.ENOSPC, errno.EDQUOT} for err in chain) or any(
        marker in lower_diag for marker in _DISK_FULL_MARKERS
    )
    if is_disk_full:
        root_cause = _pick_root_cause(lines, _DISK_FULL_MARKERS)
        return ClassifiedError(
            category="disk_full",
            message=f"磁盘空间不足，请清理存储目录空间或更换目录后重试。原始错误：{root_cause}",
            root_cause=root_cause,
            is_network=False,
        )

    is_permission = any(
        isinstance(err, PermissionError)
        or (isinstance(err, OSError) and err.errno in {errno.EACCES, errno.EPERM, errno.EROFS})
        for err in chain
    ) or any(marker in lower_diag for marker in _PERMISSION_DENIED_MARKERS)
    if is_permission:
        root_cause = _pick_root_cause(lines, _PERMISSION_DENIED_MARKERS)
        return ClassifiedError(
            category="permission_denied",
            message=f"目录或文件权限不足，请检查目标目录写入权限或更换可写目录后重试。原始错误：{root_cause}",
            root_cause=root_cause,
            is_network=False,
        )

    is_network = (
        any(
            isinstance(
                err,
                (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout, subprocess.TimeoutExpired),
            )
            or any(token in type(err).__name__.lower() for token in ("timeout", "connection", "http"))
            for err in chain
        )
        or any(marker in lower_diag for marker in _NETWORK_MARKERS)
        or bool(_TLS_WORD_RE.search(diagnostic_text))
    )
    if is_network:
        root_cause = _pick_root_cause(lines, _NETWORK_MARKERS, regex=_TLS_WORD_RE)
        origin = f"（{source}）" if source else "（GitHub / HuggingFace）"
        return ClassifiedError(
            category="network_error",
            message=f"下载失败，可能是网络原因导致无法稳定连接上游资源站{origin}。请检查网络连接后重试。原始错误：{root_cause}",
            root_cause=root_cause,
            is_network=True,
        )

    root_cause = _pick_root_cause(lines)
    return ClassifiedError(category="other", message=root_cause, root_cause=root_cause, is_network=False)


def classify_error(exc: Exception, *, source: str = "") -> tuple[str, bool]:
    """Return a user-facing Chinese error message and whether network failure is likely."""
    classified = classify_error_detail(exc, source=source)
    return classified.message, classified.is_network


def fetch_interioragent(
    destination: Path,
    *,
    on_progress: Callable[[str, str, float | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download the complete official spatialverse/InteriorAgent dataset from HuggingFace."""
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"目标目录已存在，不会覆盖：{destination}")
    check_cancelled(cancel_event)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".interioragent-", dir=destination.parent))
    try:
        hf_hub: Any
        try:
            import huggingface_hub as hf_hub
        except ImportError:
            hf_hub = None

        if hf_hub is not None:
            if on_progress:
                on_progress("downloading", "正在从 HuggingFace 官方仓库完整下载 InteriorAgent（约 14 GB）…", None)
            check_cancelled(cancel_event)
            download_snapshot(INTERIORAGENT_REPO_ID, INTERIORAGENT_REVISION, staging, cancel_event=cancel_event)
        else:
            git_bin = shutil.which("git")
            if not git_bin:
                raise AssetError(
                    f"下载 InteriorAgent 需要安装 huggingface-hub 或 git-lfs。推荐执行：{HF_HUB_INSTALL_CMD}"
                )
            lfs_check = subprocess.run(
                [git_bin, "lfs", "version"], timeout=10, capture_output=True, text=True, check=False
            )
            if lfs_check.returncode != 0:
                raise AssetError(
                    f"下载 InteriorAgent 需要安装 huggingface-hub 或 git-lfs。推荐执行：{HF_HUB_INSTALL_CMD}"
                )
            if on_progress:
                on_progress("downloading", "正在通过 git-lfs 从 HuggingFace 完整克隆 InteriorAgent（约 14 GB）…", None)
            fetch_pinned_git_repo(
                git_bin,
                INTERIORAGENT_URL,
                INTERIORAGENT_REVISION,
                staging,
                lfs_pull=True,
                cancel_event=cancel_event,
                mismatch_error=lambda _: AssetError("InteriorAgent checkout 与指定版本不匹配。"),
            )
        if on_progress:
            on_progress("verifying", "正在校验 InteriorAgent 场景目录完整性…", 0.85)
        _interior_scenes(root_entry("interioragent", staging), staging)
        return publish_directory(staging, destination, cancel_event=cancel_event)
    except DownloadCancelled:
        raise
    except Exception as exc:
        classified = classify_error_detail(exc, source="HuggingFace · spatialverse/InteriorAgent")
        logger.warning(
            "InteriorAgent fetch failed [%s]: %s",
            classified.category,
            classified.root_cause,
            exc_info=exc,
        )
        raise AssetOperationError(
            classified.message,
            network_hint=classified.is_network,
            category=classified.category,
            root_cause=classified.root_cause,
        ) from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _interior_scenes_from_scan(scan: ScanResult, root: Path) -> list[Asset]:
    scenes = [asset for asset in scan.assets if is_runnable_asset("interioragent", asset)]
    if not scenes:
        raise AssetError(f"在 {root} 中未检测到可预览的 InteriorAgent USD 室内场景。")
    return scenes


def _interior_scenes(entry: dict[str, Any], root: Path) -> list[Asset]:
    return _interior_scenes_from_scan(scan_root(RootSpec.model_validate(entry), root), root)


def _resolve_moz1_root(source: Path) -> Path:
    """Normalize user-selected SpiritAI / MOZ1 directory to the scanner root."""
    resolved = source.expanduser().resolve()
    if not resolved.is_dir():
        raise AssetError(f"本地目录不存在：{resolved}")
    # Accept either SpiritAIAssets/, SpiritAIAssets/Robots/, or SpiritAIAssets/Robots/moz1/
    if (resolved / "config.yaml").is_file():
        if resolved.name != "moz1":
            raise AssetError(f"请选择 MOZ1 模型目录 moz1，当前选择为 {resolved.name}。")
        return resolved.parent
    robots_dir = resolved / "Robots"
    if robots_dir.is_dir() and any(
        (child / "config.yaml").is_file() for child in robots_dir.iterdir() if child.is_dir()
    ):
        return robots_dir
    return resolved


def import_local_asset(
    item_id: str,
    source: Path | str,
    *,
    home: Path | None = None,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Validate and register an existing local asset directory without copying or downloading."""
    if item_id not in ASSET_ITEMS:
        raise AssetError(f"未知的资产项：{item_id}")
    spec = ASSET_ITEMS[item_id]
    home = (home or simulator_root()).expanduser().resolve()
    raw_path = Path(source).expanduser()
    if not raw_path.exists():
        raise AssetError(f"指定的本地路径不存在：{raw_path}")
    resolved = raw_path.resolve()

    if spec.source_type == "git_robot":
        return register_robot(item_id, resolved, home, replace_existing=replace_existing)

    if item_id == "interioragent":
        root_dir = resolved
        entry = root_entry(item_id, root_dir)

        def validator(scan: ScanResult) -> list[Asset]:
            return _interior_scenes_from_scan(scan, root_dir)
    elif item_id == "moz1":
        root_dir = _resolve_moz1_root(resolved)
        entry = root_entry(item_id, root_dir)

        def validator(scan: ScanResult) -> list[Asset]:
            if not scan.assets:
                raise AssetError(
                    f"在 {root_dir} 中未发现有效 SpiritAI/MOZ1 机器人资产。"
                    "请选择包含 moz1/config.yaml 的 Robots 目录（或 moz1 目录本身）。"
                )
            matched = [asset for asset in scan.assets if is_runnable_asset(item_id, asset)]
            if not matched:
                raise AssetError(
                    "未找到可用于 Genesis 的 MOZ1 URDF；请检查 moz1 目录和 URDF 导出文件"
                    "（urdf/export_manifest.json 或同名 .urdf）。请先准备好包含 URDF 的目录后再导入。"
                )
            return matched
    else:
        raise AssetError(f"不支持本地导入的资产项：{item_id}")

    outcome = register_root_entry(
        entry,
        home,
        replace_existing=replace_existing,
        validate=validator,
        scanner=_effective_scanner(),
    )
    if not outcome.validated:
        raise AssetError("本地导入未返回已校验的资产")
    matched = outcome.validated
    return {
        "item_id": item_id,
        "backend": asset_backend(item_id),
        "scene_id": matched[0].id,
        "robot_mode": robot_mode_for(item_id),
        "asset_count": len(matched),
        "path": str(root_dir),
        "config": str(outcome.config),
        "total_indexed": outcome.manifest["total"],
    }


def check_install_targets(
    items: Sequence[AssetItemSpec], storage: Path, home: Path | None, *, replace_existing: bool
) -> None:
    """Use the same normalized paths and registration rules for downloads and final publication."""
    if not replace_existing:
        entries = [root_entry(item.id, storage / item.default_folder) for item in items]
        check_root_targets((home or simulator_root()).expanduser().resolve(), entries)


def install_item(
    item_id: str,
    *,
    storage_dir: Path | str | None = None,
    home: Path | None = None,
    replace_existing: bool = False,
    on_progress: Callable[[str, str, float | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Download (or reuse existing complete checkout), verify, register, and index one asset item."""
    if item_id not in ASSET_ITEMS:
        raise AssetError(f"未知的资产项：{item_id}")
    spec = ASSET_ITEMS[item_id]
    if spec.source_type == "local_import":
        raise AssetError(f"{spec.title} 不支持公开在线下载，请使用本地目录导入功能。")
    check_cancelled(cancel_event)
    home_path = (home or simulator_root()).expanduser().resolve()
    base_storage = Path(storage_dir).expanduser().resolve() if storage_dir else load_storage_dir()
    check_install_targets((spec,), base_storage, home_path, replace_existing=replace_existing)
    target = base_storage / spec.default_folder

    if spec.source_type == "git_robot":
        pre_scan: PreScannedRoot | None = None
        if target.exists():
            if on_progress:
                on_progress("verifying", f"检测到已有 {spec.title} 目录，正在校验完整性…", 0.45)
            try:
                source = GIT_ROBOTS[item_id]
                if source.bundle_manifest is not None:
                    verify_policy_bundle(target, source.bundle_manifest)
                if source.policy_entry is not None:
                    complete_policies(item_id, target, cancel_event=cancel_event)
                if source.file_digests:
                    verify_galbot_release(target)
                pre_scan = prescan_root(root_entry(item_id, target), target, scanner=_effective_scanner())
                if not pre_scan.result.assets or not is_runnable_asset(item_id, pre_scan.result.assets[0]):
                    raise AssetError(f"{spec.short_name} 策略未完整")
            except DownloadCancelled:
                raise
            except Exception as exc:
                classified = classify_error_detail(exc, source=spec.upstream_url)
                logger.warning(
                    "Existing asset verification failed for %s [%s]: %s",
                    item_id,
                    classified.category,
                    classified.root_cause,
                    exc_info=exc,
                )
                raise AssetOperationError(
                    f"目标目录 {target} 已存在但未通过校验（可清理该目录或更换存储目录后重试）：{classified.message}",
                    network_hint=classified.is_network,
                    category=classified.category,
                    root_cause=classified.root_cause,
                ) from exc
        else:
            if on_progress:
                on_progress("downloading", f"正在从上游下载 {spec.title}（{spec.approx_size}）…", 0.25)
            try:
                fetch_assets(item_id, target, cancel_event=cancel_event)
            except DownloadCancelled:
                raise
            except Exception as exc:
                classified = classify_error_detail(exc, source=spec.upstream_url)
                logger.warning(
                    "Asset download failed for %s [%s]: %s",
                    item_id,
                    classified.category,
                    classified.root_cause,
                    exc_info=exc,
                )
                raise AssetOperationError(
                    classified.message,
                    network_hint=classified.is_network,
                    category=classified.category,
                    root_cause=classified.root_cause,
                ) from exc
        check_cancelled(cancel_event)
        if on_progress:
            on_progress("registering", f"正在登记 {spec.title} 并重建索引…", 0.85)
        reg = register_robot(item_id, target, home_path, replace_existing=replace_existing, pre_scan=pre_scan)
        return {**reg, "item_id": item_id, "path": str(target)}

    if item_id == "interioragent":
        if target.exists():
            if on_progress:
                on_progress("verifying", "检测到已有 InteriorAgent 目录，正在校验场景…", 0.5)
            check_cancelled(cancel_event)
            return import_local_asset(item_id, target, home=home_path, replace_existing=replace_existing)
        fetch_interioragent(target, on_progress=on_progress, cancel_event=cancel_event)
        check_cancelled(cancel_event)
        if on_progress:
            on_progress("registering", "正在登记 InteriorAgent 并重建资产索引…", 0.92)
        return import_local_asset(item_id, target, home=home_path, replace_existing=replace_existing)

    raise AssetError(f"不支持在线安装的资产项：{item_id}")


def resolve_storage_dir(storage_dir: Path | str | None, preferences_path: Path | None) -> Path:
    if storage_dir is None:
        return load_storage_dir(preferences_path)
    raw = str(storage_dir).strip()
    if not raw:
        raise AssetError("资产存储路径不能为空。")
    resolved = Path(raw).expanduser()
    if not resolved.is_absolute():
        raise AssetError(f"资产存储路径必须为绝对路径（可使用 ~ 开头）：{raw}")
    return resolved.resolve()


def profile_install_targets(
    profile_id: str,
    *,
    include_optional: bool = False,
    item_ids: tuple[str, ...] | None = None,
) -> list[AssetItemSpec]:
    if profile_id not in PROFILES:
        raise AssetError(f"未知的仿真 Profile：{profile_id}")
    profile = PROFILES[profile_id]
    targets = [
        ASSET_ITEMS[item_id]
        for item_id in profile.item_ids
        if ASSET_ITEMS[item_id].source_type != "local_import" and (ASSET_ITEMS[item_id].required or include_optional)
    ]
    if item_ids is not None:
        if not item_ids or not set(item_ids).issubset(item.id for item in targets):
            raise AssetError("下载清单包含此默认包以外的资产。")
        targets = [item for item in targets if item.id in item_ids]
    return targets


def ensure_source_tools(items: Sequence[AssetItemSpec]) -> None:
    checked: set[str] = set()
    for item in items:
        if item.source_type in checked:
            continue
        checked.add(item.source_type)
        tool_check = check_source_tools(item.source_type)
        if not tool_check.ready:
            raise AssetError(tool_check.detail)


def install_profile(
    profile_id: str,
    *,
    storage_dir: Path | str | None = None,
    home: Path | None = None,
    include_optional: bool = False,
    item_ids: tuple[str, ...] | None = None,
    replace_existing: bool = False,
    on_progress: Callable[[str, str, float | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Install all required (and optionally add-on) online assets belonging to a profile."""
    targets = profile_install_targets(profile_id, include_optional=include_optional, item_ids=item_ids)
    check_cancelled(cancel_event)
    storage = Path(storage_dir).expanduser().resolve() if storage_dir else load_storage_dir()
    check_install_targets(targets, storage, home, replace_existing=replace_existing)
    results: list[dict[str, Any]] = []
    total = max(len(targets), 1)
    for idx, item in enumerate(targets):
        check_cancelled(cancel_event)

        def _forward(
            stage: str, label: str, ratio: float | None, *, _idx: int = idx, _item: AssetItemSpec = item
        ) -> None:
            if on_progress:
                overall = (_idx + (ratio if ratio is not None else 0.5)) / total
                on_progress(stage, f"[{_idx + 1}/{total}] {label}", min(max(overall, 0.0), 0.99))

        results.append(
            install_item(
                item.id,
                storage_dir=storage,
                home=home,
                replace_existing=replace_existing,
                on_progress=_forward,
                cancel_event=cancel_event,
            )
        )
    status = inspect_profiles(home=home)
    return {
        "profile_id": profile_id,
        "installed": results,
        "launch_preset": status["profiles"][profile_id]["launch_preset"],
    }


def check_registered_assets(
    target_id: str,
    *,
    home: Path | None = None,
    on_progress: Callable[[str, str, float | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, dict[str, str]]:
    """Read-only verification of registered root files without altering config or SQLite index."""
    is_profile = target_id in PROFILES
    items = [ASSET_ITEMS[i] for i in PROFILES[target_id].item_ids] if is_profile else [ASSET_ITEMS[target_id]]
    config = load_config((home or simulator_root()) / "configs/simulators/assets.yaml")
    roots = {root.id: root for root in config.spec.roots}
    targets = [item for item in items if config.roots.get(item.root_id) is not None] if is_profile else items
    if not targets:
        raise AssetError("当前环境尚未登记任何资产目录。")
    checked: dict[str, str] = {}
    for item in targets:
        check_cancelled(cancel_event)
        path = config.roots.get(item.root_id)
        if path is None:
            raise AssetError(f"{item.short_name} 尚未登记目录。")
        if on_progress:
            on_progress("verifying", f"正在检查 {item.short_name}：{path}", None)
        scan = scan_root(roots[item.root_id], path)
        if not any(is_runnable_asset(item.id, asset) for asset in scan.assets):
            raise AssetError(f"{item.short_name} 缺少可用文件，请检查目录：{path}")
        checked[item.id] = str(path)
    check_cancelled(cancel_event)
    return {"checked": checked}


def inspect_profiles(
    home: Path | None = None,
    *,
    preferences_path: Path | None = None,
) -> dict[str, Any]:
    """Inspect current installation status and recommended launch presets for both profiles."""
    home_path = (home or simulator_root()).expanduser().resolve()
    config_path = home_path / "configs/simulators/assets.yaml"
    default_index = home_path / "outputs/simulator-assets/index.sqlite"
    config: AssetConfig | None = None
    index_error: str | None = None
    if config_path.is_file():
        try:
            config = load_config(config_path)
        except AssetError as exc:
            index_error = str(exc)
    roots = config.roots if config else {}
    index_path = config.index if config else default_index

    indexed_by_root: dict[str, list[Asset]] = {}
    index_manifest: dict[str, Any] | None = None
    if index_path.is_file() and index_error is None:
        try:
            lib = AssetLibrary(index_path)
            index_manifest = lib.status()
            if config and config.digest != index_manifest.get("config_digest"):
                raise AssetError("资产配置与索引版本不一致，请重建资产索引。")
            offset = 0
            while True:
                page = lib.search(limit=1000, offset=offset)
                for asset in page.items:
                    indexed_by_root.setdefault(asset.root_id, []).append(asset)
                offset += len(page.items)
                if offset >= page.total:
                    break
        except AssetError as exc:
            indexed_by_root.clear()
            index_manifest = None
            index_error = str(exc)

    items_state: dict[str, dict[str, Any]] = {}
    for item_id, spec in ASSET_ITEMS.items():
        registered_path = roots.get(spec.root_id)
        root_assets = indexed_by_root.get(spec.root_id, [])
        runnable_assets = [asset for asset in root_assets if is_runnable_asset(item_id, asset)]
        if registered_path is None:
            status = "not_installed"
            detail = "尚未配置"
        elif not registered_path.is_dir():
            status = "missing_files"
            detail = f"已登记目录不存在：{registered_path}"
        elif runnable_assets:
            status = "ready"
            detail = f"已就绪（{len(runnable_assets)} 项可运行资产）"
            git_robot = GIT_ROBOTS.get(item_id)
            if git_robot is not None and git_robot.urdf_probe_role is not None:
                # Old indexes predate dependency validation; meshes can also disappear after indexing.
                try:
                    galbot = lib.resolve(runnable_assets[0].id)
                    probe_urdf(galbot.preview_path, galbot.root)
                except (ValueError, OSError, ET.ParseError) as exc:
                    runnable_assets = []
                    status, detail = "incomplete", str(exc)
        elif root_assets:
            status = "incomplete"
            detail = "已索引但缺少可运行表示（如策略权重或 URDF）"
        else:
            status = "incomplete"
            detail = "已写入配置，请重建资产索引"
        items_state[item_id] = {
            **spec.to_dict(),
            "status": status,
            "installed": status == "ready",
            "registered_path": str(registered_path) if registered_path else None,
            "asset_count": len(runnable_assets),
            "sample_scene_id": runnable_assets[0].id if runnable_assets else None,
            "status_detail": detail,
        }

    profiles_state: dict[str, dict[str, Any]] = {}
    for profile_id, profile in PROFILES.items():
        required_ids = [iid for iid in profile.item_ids if ASSET_ITEMS[iid].required]
        required_ready = all(items_state[iid]["installed"] for iid in required_ids)
        any_ready = any(items_state[iid]["installed"] for iid in profile.item_ids)

        candidates = build_candidate_presets(profile_id, items_state)
        preset = candidates[0]
        profiles_state[profile_id] = {
            **profile.to_dict(),
            "default_prompts": preset["prompts"],
            "ready": required_ready,
            "any_ready": any_ready,
            "items": [items_state[iid] for iid in profile.item_ids],
            "launch_preset": preset,
            "candidate_presets": candidates,
        }

    return {
        "home": str(home_path),
        "config_path": str(config_path),
        "index_path": str(index_path),
        "storage_dir": str(load_storage_dir(preferences_path)),
        "default_storage_dir": str(default_storage_dir()),
        "index_ready": index_manifest is not None,
        "index_total": int(index_manifest["total"]) if index_manifest else 0,
        "index_error": index_error,
        "profiles": profiles_state,
        "items": items_state,
    }


def __getattr__(name: str) -> Any:
    if name in {"AssetJobState", "AssetProvisioner", "JobStatus", "StepStatus"}:
        from . import jobs

        return getattr(jobs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

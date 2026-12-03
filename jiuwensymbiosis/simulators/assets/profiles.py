"""Declarative simulation asset profiles, provisioning, local import, and phased jobs."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import threading
import urllib.error
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING or __package__ != "assets":
    from .._paths import simulator_root
    from ..common.preview_backends import validate_backend
else:
    from _paths import simulator_root
    from _standalone import load_module

    validate_backend = load_module("common.preview_backends").validate_backend
from .catalog import (
    ASSET_ITEMS,
    INTERIORAGENT_REPO_ID,
    INTERIORAGENT_REVISION,
    INTERIORAGENT_URL,
    MOZ1_OFFICIAL_URL,
    PROFILES,
    AssetItemSpec,
    ProfileSpec,
)
from .config import AssetConfig, RootSpec, load_config
from .downloads import DownloadCancelled, check_cancelled, download_snapshot, run_download
from .index import AssetLibrary, build_index
from .models import Asset, AssetError
from .preflight import HF_HUB_INSTALL_CMD, check_environment
from .probe import probe_urdf
from .robot_assets import complete_policies, fetch_assets, register_robot, upsert_root_entry, verify_galbot_release
from .scanners import scan_root

__all__ = [
    "ASSET_ITEMS",
    "AssetItemSpec",
    "AssetJobState",
    "AssetOperationError",
    "AssetProvisioner",
    "INTERIORAGENT_REPO_ID",
    "INTERIORAGENT_REVISION",
    "INTERIORAGENT_URL",
    "MOZ1_OFFICIAL_URL",
    "PROFILES",
    "ProfileSpec",
    "classify_error",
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


def _default_preferences_path() -> Path:
    return Path.home() / ".jiuwensymbiosis" / "simulator_assets_preferences.json"


JobStatus = Literal["idle", "running", "succeeded", "failed", "cancelled"]
StepStatus = Literal["pending", "in_progress", "done", "failed", "skipped"]


class AssetOperationError(AssetError):
    """Asset provisioning error with network-cause attribution."""

    def __init__(self, message: str, *, network_hint: bool = False) -> None:
        super().__init__(message)
        self.network_hint = network_hint


def default_storage_dir() -> Path:
    """Default user-level storage directory for downloaded simulation assets."""
    return (Path.home() / ".jiuwensymbiosis" / "simulators" / "assets").expanduser()


def load_storage_dir(preferences_path: Path | None = None) -> Path:
    """Read the user's preferred asset download directory without creating files."""
    path = preferences_path or _default_preferences_path()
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
    path = preferences_path or _default_preferences_path()
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, ValueError):
            payload = {}
    payload["storage_dir"] = str(resolved)
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            tmp = Path(output.name)
            json.dump(payload, output, ensure_ascii=False, indent=2)
        tmp.replace(path)
    except OSError as exc:
        raise AssetError(f"无法保存资产存储设置：{exc}") from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return resolved


def classify_error(exc: Exception, *, source: str = "") -> tuple[str, bool]:
    """Return a user-facing Chinese error message and whether network failure is likely."""
    if isinstance(exc, AssetOperationError):
        return str(exc), exc.network_hint
    detail = str(exc).strip() or type(exc).__name__
    if isinstance(exc, subprocess.CalledProcessError) and isinstance(exc.stderr, str) and exc.stderr.strip():
        detail = exc.stderr.strip().splitlines()[-1]
    response = getattr(exc, "response", None)
    if (
        type(exc).__name__ == "GatedRepoError"
        or getattr(response, "status_code", getattr(exc, "code", None)) in {401, 403}
        or any(marker in detail for marker in ("GatedRepoError", "403 Forbidden"))
    ):
        return f"上游拒绝访问，请确认账号已获得授权并完成认证。原始错误：{detail}", False
    network_markers = (
        "could not resolve host",
        "failed to connect",
        "connection timed out",
        "connection reset",
        "connection refused",
        "temporary failure in name resolution",
        "name or service not known",
        "unable to access",
        "network is unreachable",
        "ssl",
        "tls",
        "eof occurred in violation of protocol",
        "remote end hung up",
        "http error",
        "read timed out",
        "connecttimeout",
        "max retries exceeded",
        "huggingface.co",
        "github.com",
    )
    exc_type_name = type(exc).__name__.lower()
    lower_detail = detail.lower()
    is_network = (
        isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout))
        or "timeout" in exc_type_name
        or "connection" in exc_type_name
        or "http" in exc_type_name
        or any(marker in lower_detail for marker in network_markers)
    )
    if isinstance(exc, subprocess.CalledProcessError):
        stderr_text = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
        if stderr_text:
            detail = stderr_text.splitlines()[-1]
            is_network = is_network or any(marker in stderr_text.lower() for marker in network_markers)
        is_network = is_network or any(
            token in " ".join(str(c) for c in (exc.cmd or ())).lower() for token in ("fetch", "clone", "lfs")
        )
    if "no space left on device" in detail.lower():
        return f"资产存储空间不足：{detail}", False
    if is_network:
        origin = f"（{source}）" if source else "（GitHub / HuggingFace）"
        return (
            f"下载失败，可能是网络原因导致无法稳定连接上游资源站{origin}。请检查网络连接后重试。原始错误：{detail}",
            True,
        )
    return detail, False


def _interioragent_entry(path: Path) -> dict[str, Any]:
    return {
        "id": "interioragent",
        "path": str(path.expanduser().resolve()),
        "scanner": "content_tree",
        "material_rules": "interioragent",
        "families": {
            ".": {
                "kind": "environment",
                "preview_depth": 2,
            }
        },
    }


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
    if shutil.disk_usage(destination.parent).free < 14_000_000_000:
        raise AssetError("InteriorAgent 下载至少需要约 14 GB 可用空间。")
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
                [git_bin, "lfs", "version"], capture_output=True, text=True, check=False, timeout=5
            )
            if lfs_check.returncode != 0:
                raise AssetError(
                    f"下载 InteriorAgent 需要安装 huggingface-hub 或 git-lfs。推荐执行：{HF_HUB_INSTALL_CMD}"
                )
            if on_progress:
                on_progress("downloading", "正在通过 git-lfs 从 HuggingFace 完整克隆 InteriorAgent（约 14 GB）…", None)
            for args in (
                ["init", "--quiet"],
                ["remote", "add", "origin", INTERIORAGENT_URL],
                ["fetch", "--depth=1", "origin", INTERIORAGENT_REVISION],
                ["checkout", "--detach", "FETCH_HEAD"],
            ):
                run_download([git_bin, *args], cwd=staging, cancel_event=cancel_event)
            head = run_download([git_bin, "rev-parse", "HEAD"], cwd=staging, cancel_event=cancel_event)
            if head.strip() != INTERIORAGENT_REVISION:
                raise AssetError("InteriorAgent checkout 与指定版本不匹配。")
            run_download([git_bin, "lfs", "pull", "origin"], cwd=staging, cancel_event=cancel_event)
        if on_progress:
            on_progress("verifying", "正在检查 InteriorAgent 目录中可预览的 USD 场景…", 0.85)
        _interior_scenes(_interioragent_entry(staging), staging)
        check_cancelled(cancel_event)
        destination.mkdir()
        try:
            staging.replace(destination)
        except OSError:
            destination.rmdir()
            raise
        return destination
    except DownloadCancelled:
        raise
    except Exception as exc:
        msg, net = classify_error(exc, source="HuggingFace · spatialverse/InteriorAgent")
        raise AssetOperationError(msg, network_hint=net) from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _runnable_asset(item_id: str, asset: Asset) -> bool:
    if item_id == "interioragent":
        return asset.kind == "environment" and asset.preview_mode == "static_usd"
    if item_id == "moz1":
        return asset.kind == "robot" and asset.category == "moz1" and asset.preview_mode == "urdf"
    return asset.preview_mode == ("urdf" if item_id == "galbot_one_golf" else item_id)


def _interior_scenes(entry: dict[str, Any], root: Path) -> list[Asset]:
    assets = scan_root(RootSpec.model_validate(entry), root).assets
    scenes = [asset for asset in assets if _runnable_asset("interioragent", asset)]
    if not scenes:
        raise AssetError(f"在 {root} 中未检测到可预览的 InteriorAgent USD 室内场景。")
    return scenes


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
    replace_existing: bool = True,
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
        entry = _interioragent_entry(resolved)
        scenes = _interior_scenes(entry, resolved)
        config, manifest = upsert_root_entry(entry, home, replace_existing=replace_existing)
        first = scenes[0]
        return {
            "item_id": item_id,
            "backend": "genesis",
            "scene_id": first.id,
            "robot_mode": "inspection",
            "asset_count": len(scenes),
            "path": str(resolved),
            "config": str(config),
            "total_indexed": manifest["total"],
        }

    if item_id == "moz1":
        root_dir = _resolve_moz1_root(resolved)
        entry = {"id": "spiritai", "path": str(root_dir), "scanner": "spiritai"}
        scan = scan_root(RootSpec.model_validate(entry), root_dir)
        if not scan.assets:
            raise AssetError(
                f"在 {root_dir} 中未发现有效 SpiritAI/MOZ1 机器人资产。"
                "请选择包含 moz1/config.yaml 的 Robots 目录（或 moz1 目录本身）。"
            )
        urdf_robots = [asset for asset in scan.assets if _runnable_asset(item_id, asset)]
        if not urdf_robots:
            raise AssetError(
                "未找到可用于 Genesis 的 MOZ1 URDF；请检查 moz1 目录和 URDF 导出文件"
                "（urdf/export_manifest.json 或同名 .urdf）。请先准备好包含 URDF 的目录后再导入。"
            )
        config, manifest = upsert_root_entry(entry, home, replace_existing=replace_existing)
        return {
            "item_id": item_id,
            "backend": "genesis",
            "scene_id": urdf_robots[0].id,
            "robot_mode": "moz1_wheels",
            "asset_count": len(urdf_robots),
            "path": str(root_dir),
            "config": str(config),
            "total_indexed": manifest["total"],
        }

    raise AssetError(f"不支持本地导入的资产项：{item_id}")


def install_item(
    item_id: str,
    *,
    storage_dir: Path | str | None = None,
    home: Path | None = None,
    replace_existing: bool = True,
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
    try:
        base_storage.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=base_storage):
            pass
    except OSError as exc:
        raise AssetError(f"资产目录不可写：{base_storage}：{exc}") from exc
    target = base_storage / spec.default_folder

    if spec.source_type == "git_robot":
        if target.exists():
            if on_progress:
                on_progress("verifying", f"检测到已有 {spec.title} 目录，正在校验完整性…", 0.45)
            try:
                if item_id in {"jumper", "microduck"}:
                    complete_policies(item_id, target, cancel_event=cancel_event)
                if item_id == "galbot_one_golf":
                    verify_galbot_release(target)
                scan = scan_root(
                    RootSpec.model_validate({"id": spec.root_id, "path": str(target), "scanner": spec.scanner}), target
                )
                if item_id == "microduck" and scan.assets[0].preview_mode != "microduck":
                    raise AssetError("Microduck 策略未完整")
            except DownloadCancelled:
                raise
            except Exception as exc:
                msg, net = classify_error(exc, source=spec.upstream_url)
                raise AssetOperationError(
                    f"目标目录 {target} 已存在但未通过校验（可清理该目录或更换存储目录后重试）：{msg}",
                    network_hint=net,
                ) from exc
        else:
            if on_progress:
                on_progress("downloading", f"正在从上游下载 {spec.title}（{spec.approx_size}）…", 0.25)
            try:
                fetch_assets(item_id, target, cancel_event=cancel_event)
            except DownloadCancelled:
                raise
            except Exception as exc:
                msg, net = classify_error(exc, source=spec.upstream_url)
                raise AssetOperationError(msg, network_hint=net) from exc
        check_cancelled(cancel_event)
        if on_progress:
            on_progress("registering", f"正在登记 {spec.title} 并重建索引…", 0.85)
        reg = register_robot(item_id, target, home_path, replace_existing=replace_existing)
        return {**reg, "item_id": item_id, "path": str(target)}

    if item_id == "interioragent":
        if target.exists():
            if on_progress:
                on_progress("verifying", "检测到已有 InteriorAgent 目录，正在校验场景…", 0.5)
            return import_local_asset(item_id, target, home=home_path, replace_existing=replace_existing)
        fetch_interioragent(target, on_progress=on_progress, cancel_event=cancel_event)
        check_cancelled(cancel_event)
        if on_progress:
            on_progress("registering", "正在登记 InteriorAgent 并重建资产索引…", 0.92)
        return import_local_asset(item_id, target, home=home_path, replace_existing=replace_existing)

    raise AssetError(f"不支持在线安装的资产项：{item_id}")


def install_profile(
    profile_id: str,
    *,
    storage_dir: Path | str | None = None,
    home: Path | None = None,
    include_optional: bool = False,
    replace_existing: bool = True,
    on_progress: Callable[[str, str, float | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Install all required (and optionally add-on) online assets belonging to a profile."""
    if profile_id not in PROFILES:
        raise AssetError(f"未知的仿真 Profile：{profile_id}")
    profile = PROFILES[profile_id]
    targets = [
        ASSET_ITEMS[item_id]
        for item_id in profile.item_ids
        if ASSET_ITEMS[item_id].source_type != "local_import" and (ASSET_ITEMS[item_id].required or include_optional)
    ]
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
                storage_dir=storage_dir,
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


def rebuild_asset_index(home: Path | None = None) -> dict[str, Any]:
    """Rebuild index.sqlite from the current home's configs/simulators/assets.yaml."""
    home_path = (home or simulator_root()).expanduser().resolve()
    config_path = home_path / "configs/simulators/assets.yaml"
    if not config_path.is_file():
        raise AssetError(f"尚未生成本机资产配置：{config_path}。请先下载一个 Profile 或导入本地资产目录。")
    return build_index(config_path)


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
        runnable_assets = [asset for asset in root_assets if _runnable_asset(item_id, asset)]
        if registered_path is None:
            status = "not_installed"
            detail = "尚未配置"
        elif not registered_path.is_dir():
            status = "missing_files"
            detail = f"已登记目录不存在：{registered_path}"
        elif runnable_assets:
            status = "ready"
            detail = f"已就绪（{len(runnable_assets)} 项可运行资产）"
            if item_id == "galbot_one_golf":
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

        if profile_id == "mujoco_lite":
            if items_state["microduck"]["installed"]:
                preset = {
                    "backend": "mujoco",
                    "scene_id": items_state["microduck"]["sample_scene_id"],
                    "robot_mode": "microduck",
                    "robot_id": "",
                    "label": "Microduck · 官方步态策略",
                }
            elif items_state["jumper"]["installed"]:
                preset = {
                    "backend": "mujoco",
                    "scene_id": items_state["jumper"]["sample_scene_id"],
                    "robot_mode": "jumper",
                    "robot_id": "",
                    "label": "Jumper · 官方步态策略",
                }
            else:
                preset = {
                    "backend": "mujoco",
                    "scene_id": "demo",
                    "robot_mode": "inspection",
                    "robot_id": "",
                    "label": "MuJoCo · 动态物理演示",
                }
        else:
            if items_state["interioragent"]["installed"] and items_state["moz1"]["installed"]:
                preset = {
                    "backend": "genesis",
                    "scene_id": items_state["interioragent"]["sample_scene_id"],
                    "robot_mode": "moz1_wheels",
                    "robot_id": items_state["moz1"]["sample_scene_id"],
                    "label": "InteriorAgent 室内场景 + MOZ1 底盘物理",
                }
            elif items_state["interioragent"]["installed"]:
                preset = {
                    "backend": "genesis",
                    "scene_id": items_state["interioragent"]["sample_scene_id"],
                    "robot_mode": "inspection",
                    "robot_id": "",
                    "label": "InteriorAgent · Nyx 室内场景漫游",
                }
            elif items_state["galbot_one_golf"]["installed"]:
                preset = {
                    "backend": "genesis",
                    "scene_id": items_state["galbot_one_golf"]["sample_scene_id"],
                    "robot_mode": "inspection",
                    "robot_id": "",
                    "label": "Galbot One Golf · URDF 姿态检视",
                }
            elif items_state["moz1"]["installed"]:
                preset = {
                    "backend": "genesis",
                    "scene_id": items_state["moz1"]["sample_scene_id"],
                    "robot_mode": "moz1_wheels",
                    "robot_id": "",
                    "label": "MOZ1 · 底盘物理",
                }
            else:
                preset = {
                    "backend": "genesis",
                    "scene_id": "demo",
                    "robot_mode": "inspection",
                    "robot_id": "",
                    "label": "Genesis · 动态物理演示",
                }

        try:
            validate_backend(preset["backend"], preset["robot_mode"], scene_id=preset["scene_id"])
        except ValueError:
            launch_preset = None
        else:
            launch_preset = preset
        profiles_state[profile_id] = {
            **profile.to_dict(),
            "ready": required_ready,
            "any_ready": any_ready,
            "items": [items_state[iid] for iid in profile.item_ids],
            "launch_preset": launch_preset,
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


@dataclass
class AssetJobState:
    job_id: str | None = None
    action: str | None = None
    target_id: str | None = None
    title: str = ""
    status: JobStatus = "idle"
    stage: str = "idle"
    stage_label: str = "空闲"
    progress: float | None = None
    steps: list[dict[str, str]] = field(default_factory=list)
    message: str = ""
    error: str | None = None
    network_hint: bool = False
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _initial_steps(action: str) -> list[dict[str, str]]:
    if action == "import_local":
        return [
            {"key": "verifying", "label": "校验本地目录结构与资产完整性", "status": "pending"},
            {"key": "registering", "label": "写入本机资产配置并重建索引", "status": "pending"},
        ]
    if action == "rebuild_index":
        return [{"key": "registering", "label": "扫描配置根目录并原子重建索引", "status": "pending"}]
    return [
        {"key": "preflight", "label": "检查本机环境与存储目录", "status": "pending"},
        {"key": "downloading", "label": "从官方仓库拉取资产", "status": "pending"},
        {"key": "verifying", "label": "校验文件完整性与摘要", "status": "pending"},
        {"key": "registering", "label": "写入 assets.yaml 并重建索引", "status": "pending"},
    ]


class AssetProvisioner:
    """Process-scoped background manager for asset downloads, imports, and index rebuilds."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        preferences_path: Path | None = None,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._home = home
        self._preferences_path = preferences_path
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._state = AssetJobState()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status == "running"

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.snapshot()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state.status != "running" or self._state.action not in {"install_profile", "install_item"}:
                return self._state.to_dict()
            self._cancel.set()
            self._state.stage_label = "正在取消当前任务…"
            self._append_log_locked("收到取消请求，正在安全中止并清理临时文件。")
            return self._state.to_dict()

    def _append_log_locked(self, line: str) -> None:
        stamp = datetime.now(UTC).strftime("%H:%M:%S")
        self._state.logs.append(f"[{stamp}] {line}")
        if len(self._state.logs) > 40:
            self._state.logs = self._state.logs[-40:]

    def _update_stage(self, stage: str, label: str, progress: float | None = None) -> None:
        with self._lock:
            self._state.stage = stage
            self._state.stage_label = label
            self._state.message = label
            if progress is not None:
                self._state.progress = progress
            stage_order = [step["key"] for step in self._state.steps]
            if stage in stage_order:
                active_idx = stage_order.index(stage)
                for idx, step in enumerate(self._state.steps):
                    if idx < active_idx:
                        step["status"] = "done"
                    elif idx == active_idx:
                        step["status"] = "in_progress"
                    else:
                        step["status"] = "pending"
            self._append_log_locked(label)

    def _start_job(
        self,
        *,
        action: str,
        target_id: str,
        title: str,
        worker: Callable[[Callable[[str, str, float | None], None], threading.Event], dict[str, Any]],
    ) -> dict[str, Any]:
        with self._lock:
            if self._state.status == "running":
                raise AssetError("已有资产任务正在运行，请等待完成或先取消当前任务。")
            self._cancel = threading.Event()
            self._state = AssetJobState(
                job_id=uuid.uuid4().hex[:12],
                action=action,
                target_id=target_id,
                title=title,
                status="running",
                stage="preflight" if action not in {"import_local", "rebuild_index"} else "verifying",
                stage_label=f"开始执行：{title}",
                progress=0.05,
                steps=_initial_steps(action),
                message=f"开始执行：{title}",
                started_at=datetime.now(UTC).isoformat(),
            )
            self._append_log_locked(f"启动任务：{title}")
            cancel_event = self._cancel

        def _run() -> None:
            try:
                result = worker(self._update_stage, cancel_event)
                with self._lock:
                    for step in self._state.steps:
                        step["status"] = "done"
                    self._state.status = "succeeded"
                    self._state.stage = "completed"
                    self._state.stage_label = f"已完成：{title}"
                    self._state.message = f"已完成：{title}"
                    self._state.progress = 1.0
                    self._state.result = result
                    self._state.finished_at = datetime.now(UTC).isoformat()
                    self._append_log_locked(f"任务成功完成：{title}")
                    snap = self._state.to_dict()
                if self._on_complete:
                    self._on_complete(snap)
            except DownloadCancelled as exc:
                with self._lock:
                    for step in self._state.steps:
                        if step["status"] == "in_progress":
                            step["status"] = "skipped"
                    self._state.status = "cancelled"
                    self._state.stage = "cancelled"
                    self._state.stage_label = str(exc)
                    self._state.message = str(exc)
                    self._state.finished_at = datetime.now(UTC).isoformat()
                    self._append_log_locked(str(exc))
            except Exception as exc:
                msg, net = classify_error(exc)
                with self._lock:
                    for step in self._state.steps:
                        if step["status"] == "in_progress":
                            step["status"] = "failed"
                    self._state.status = "failed"
                    self._state.stage = "failed"
                    self._state.stage_label = "操作失败"
                    self._state.message = msg
                    self._state.error = msg
                    self._state.network_hint = net
                    self._state.finished_at = datetime.now(UTC).isoformat()
                    self._append_log_locked(f"失败：{msg}")

        thread = threading.Thread(target=_run, name=f"asset-job-{action}-{target_id}", daemon=True)
        self._thread = thread
        thread.start()
        return self.snapshot()

    def start_profile_install(
        self,
        profile_id: str,
        *,
        storage_dir: Path | str | None = None,
        include_optional: bool = False,
    ) -> dict[str, Any]:
        if profile_id not in PROFILES:
            raise AssetError(f"未知的仿真 Profile：{profile_id}")
        profile = PROFILES[profile_id]

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            progress("preflight", "正在检查存储目录与下载工具…", 0.08)
            resolved_dir = (
                save_storage_dir(storage_dir, self._preferences_path)
                if storage_dir
                else load_storage_dir(self._preferences_path)
            )
            env = check_environment()
            if not env.git_available:
                raise AssetError("未检测到 git 命令，请先安装 git 后重试。")
            return install_profile(
                profile_id,
                storage_dir=resolved_dir,
                home=self._home,
                include_optional=include_optional,
                on_progress=progress,
                cancel_event=cancel,
            )

        return self._start_job(
            action="install_profile",
            target_id=profile_id,
            title=f"配置 {profile.title}",
            worker=_worker,
        )

    def start_item_install(
        self,
        item_id: str,
        *,
        storage_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        if item_id not in ASSET_ITEMS:
            raise AssetError(f"未知的资产项：{item_id}")
        spec = ASSET_ITEMS[item_id]

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            progress("preflight", "正在检查存储目录与下载工具…", 0.08)
            resolved_dir = (
                save_storage_dir(storage_dir, self._preferences_path)
                if storage_dir
                else load_storage_dir(self._preferences_path)
            )
            return install_item(
                item_id,
                storage_dir=resolved_dir,
                home=self._home,
                on_progress=progress,
                cancel_event=cancel,
            )

        return self._start_job(
            action="install_item",
            target_id=item_id,
            title=f"下载并配置 {spec.title}",
            worker=_worker,
        )

    def start_local_import(self, item_id: str, source: Path | str, *, replace_existing: bool = False) -> dict[str, Any]:
        if item_id not in ASSET_ITEMS:
            raise AssetError(f"未知的资产项：{item_id}")
        spec = ASSET_ITEMS[item_id]

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            check_cancelled(cancel)
            progress("verifying", f"正在扫描并校验本地 {spec.title} 目录…", 0.35)
            result = import_local_asset(item_id, source, home=self._home, replace_existing=replace_existing)
            progress("registering", "已完成配置写入与索引重建。", 0.95)
            return result

        return self._start_job(
            action="import_local",
            target_id=item_id,
            title=f"导入本地 {spec.title}",
            worker=_worker,
        )

    def start_rebuild_index(self) -> dict[str, Any]:
        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            check_cancelled(cancel)
            progress("registering", "正在重新扫描资产目录并重建 SQLite 索引…", 0.4)
            return rebuild_asset_index(self._home)

        return self._start_job(
            action="rebuild_index",
            target_id="index",
            title="重建仿真资产索引",
            worker=_worker,
        )

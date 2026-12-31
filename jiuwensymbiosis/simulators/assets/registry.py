"""Transactional asset root registration: lock ownership, single-scan indexing, and atomic publish/rollback."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

import yaml

if TYPE_CHECKING or __package__ != "assets":
    from .._paths import simulator_root
else:
    from _paths import simulator_root
from . import index as asset_index
from ._scan_control import scan_checkpoint
from .config import RootSpec, config_write_lock, load_config
from .models import AssetError, local_file
from .scanners import ScanResult

__all__ = [
    "PathState",
    "PreScannedRoot",
    "RegistrationOutcome",
    "RootSnapshot",
    "capture_root_snapshot",
    "check_root_targets",
    "merge_root_entry",
    "prescan_root",
    "publish_registration",
    "rebuild_asset_index",
    "register_root_entry",
    "upsert_root_entry",
    "verify_snapshot_unchanged",
]

T = TypeVar("T")


@dataclass(frozen=True)
class PathState:
    kind: Literal["file", "dir", "missing"]
    stat_key: tuple[int, int, int, int, int] | None = None
    entries: tuple[str, ...] | None = None


@dataclass(frozen=True)
class RootSnapshot:
    root: Path
    states: tuple[tuple[Path, PathState], ...]


@dataclass(frozen=True)
class PreScannedRoot:
    spec: RootSpec
    root: Path
    result: ScanResult
    snapshot: RootSnapshot


@dataclass(frozen=True)
class RegistrationOutcome(Generic[T]):
    config: Path
    manifest: dict[str, Any]
    scan: ScanResult
    validated: T | None = None


def _path_state(path: Path, *, list_dir: bool = False) -> PathState:
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return PathState("missing")
    key = (st.st_mode, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if stat.S_ISDIR(st.st_mode):
        entries = tuple(sorted(os.listdir(path))) if list_dir else None
        return PathState("dir", key, entries)
    return PathState("file", key)


def capture_root_snapshot(spec: RootSpec, root: Path, scan: ScanResult) -> RootSnapshot:
    """Capture lstat + directory-entry metadata for all scanned paths without re-reading file bytes."""
    root = root.resolve()
    watched: dict[Path, bool] = {}

    def _watch(path: Path, *, list_dir: bool = False) -> None:
        watched[path] = watched.get(path, False) or list_dir

    def _watch_ancestors(target: Path) -> None:
        current = target.parent
        while current != root and current.is_relative_to(root):
            _watch(current, list_dir=True)
            current = current.parent

    _watch(root, list_dir=True)
    content = local_file(root, spec.content_path)
    _watch(content, list_dir=True)
    _watch_ancestors(content)

    for asset in scan.assets:
        scan_checkpoint()
        for relative in asset.representations.values():
            target = local_file(root, relative)
            _watch(target)
            _watch_ancestors(target)
        manifest_rel = asset.representations.get("material_manifest")
        if manifest_rel is not None:
            manifest_dir = local_file(root, manifest_rel).parent
            files_sha = asset.material_bundle.get("files_sha256")
            if isinstance(files_sha, dict):
                for bundle_rel in files_sha:
                    if isinstance(bundle_rel, str):
                        bundle_file = local_file(manifest_dir, bundle_rel)
                        _watch(bundle_file)
                        _watch_ancestors(bundle_file)

    for relative in scan.watched_paths:
        dep = local_file(root, relative)
        _watch(dep)
        _watch_ancestors(dep)

    if spec.scanner == "content_tree":
        for family in spec.families:
            folder = local_file(content, family)
            _watch(folder, list_dir=True)
            _watch_ancestors(folder)
    elif spec.scanner == "spiritai" and content.is_dir():
        for child in sorted(content.iterdir()):
            if child.is_dir() and not child.is_symlink() and not child.name.startswith("."):
                _watch(child, list_dir=True)
                _watch(child / "config.yaml")
                _watch(child / "urdf", list_dir=True)
                _watch(child / "urdf/export_manifest.json")
                _watch(child / "urdf/materials", list_dir=True)
    elif spec.scanner == "geniesim":
        for sub in ("robot", "background", "objects", "real2sim/object_assets", "real2sim/environment_assets"):
            _watch(content / sub, list_dir=True)
    elif spec.scanner == "microduck":
        _watch(root / "policies/arena", list_dir=True)
    elif spec.scanner == "jumper":
        _watch(root / "tasks/jumper", list_dir=True)

    states = tuple((path, _path_state(path, list_dir=list_dir)) for path, list_dir in sorted(watched.items()))
    return RootSnapshot(root=root, states=states)


def verify_snapshot_unchanged(snapshot: RootSnapshot, *, phase: str) -> None:
    """Fail closed if any scanned file or directory changed between pre-scan/scan and publish."""
    for path, expected in snapshot.states:
        scan_checkpoint()
        try:
            current = _path_state(path, list_dir=expected.entries is not None)
        except OSError as exc:
            raise AssetError(f"资产目录在{phase}期间不可访问，已中止发布，保留原有配置与索引：{path}：{exc}") from exc
        if current != expected:
            raise AssetError(f"资产目录在{phase}期间发生变化，已中止发布，保留原有配置与索引：{path}")


def prescan_root(
    entry: Mapping[str, Any],
    root_path: Path | None = None,
    *,
    scanner: Callable[[RootSpec, Path], ScanResult] | None = None,
) -> PreScannedRoot:
    """Scan one root once and capture a freshness snapshot for reuse inside the registration lock."""
    root_spec = RootSpec.model_validate(entry)
    resolved = (root_path if root_path is not None else Path(str(entry["path"]))).expanduser().resolve()
    scan_fn = scanner or asset_index.scan_root
    result = scan_fn(root_spec, resolved)
    snapshot = capture_root_snapshot(root_spec, resolved, result)
    return PreScannedRoot(spec=root_spec, root=resolved, result=result, snapshot=snapshot)


def merge_root_entry(
    config: Path,
    home: Path,
    entry: Mapping[str, Any],
    root_path: Path,
    replace_existing: bool,
) -> dict[str, Any]:
    """Merge a root entry into existing assets.yaml data under the registration lock."""
    normalized = dict(entry)
    if config.is_file():
        loaded = load_config(config)
        data: dict[str, Any] = yaml.safe_load(config.read_text(encoding="utf-8"))
        existing_idx = next((idx for idx, root in enumerate(data["roots"]) if root["id"] == normalized["id"]), None)
        if existing_idx is not None:
            existing = data["roots"][existing_idx]
            existing_resolved = loaded.roots.get(str(normalized["id"]))
            same_target = existing_resolved == root_path and {k: v for k, v in existing.items() if k != "path"} == {
                k: v for k, v in normalized.items() if k != "path"
            }
            if not same_target:
                if not replace_existing:
                    raise AssetError(f"{normalized['id']} root already points elsewhere; edit assets.yaml explicitly")
                data["roots"][existing_idx] = normalized
        else:
            data["roots"].append(normalized)
    else:
        data = {"version": 1, "index": str(home / "outputs/simulator-assets/index.sqlite"), "roots": [normalized]}
    return data


def check_root_targets(home: Path, entries: list[dict[str, Any]]) -> None:
    """Reject conflicts early. Registration repeats this check under its own lock."""
    config = home / "configs/simulators/assets.yaml"
    if not config.is_file():
        return
    with config_write_lock(config):
        for entry in entries:
            scan_checkpoint()
            merge_root_entry(config, home, entry, Path(entry["path"]), replace_existing=False)


def publish_registration(
    config: Path,
    data: dict[str, Any],
    *,
    pre_scans: Mapping[str, tuple[RootSpec, Path, ScanResult]] | None = None,
    index_writer: Callable[..., dict[str, Any]] | None = None,
    verify_before_swap: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Validate candidate YAML, build staged SQLite index, and atomically swap or roll back both files."""
    # Keep the candidate YAML beside the live one so relative roots and index resolve identically.
    with tempfile.NamedTemporaryFile(dir=config.parent, suffix=".yaml", delete=False) as stream:
        candidate = Path(stream.name)
    try:
        candidate.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        loaded = load_config(candidate)
        loaded.index.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=loaded.index.parent, prefix=".register-") as directory:
            staged_index = Path(directory) / "index.sqlite"
            staged_cfg = replace(loaded, source=config, index=staged_index)
            writer = index_writer or asset_index.write_asset_index
            if writer is asset_index.write_asset_index and pre_scans:
                manifest = writer(staged_cfg, pre_scans=pre_scans)
            else:
                manifest = writer(staged_cfg)
            if verify_before_swap is not None:
                verify_before_swap()
            with tempfile.TemporaryDirectory(dir=config.parent, prefix=".register-") as backup_dir:
                previous = Path(backup_dir) / "assets.yaml"
                if config.exists():
                    shutil.copy2(config, previous)
                    shutil.copymode(previous, candidate)
                scan_checkpoint()
                candidate.replace(config)
                try:
                    staged_index.replace(loaded.index)
                except BaseException:
                    if previous.exists():
                        previous.replace(config)
                    else:
                        config.unlink(missing_ok=True)
                    raise
        return manifest
    finally:
        candidate.unlink(missing_ok=True)


def register_root_entry(
    entry: Mapping[str, Any],
    home: Path | None = None,
    *,
    replace_existing: bool = False,
    validate: Callable[[ScanResult], T] | None = None,
    pre_scan: PreScannedRoot | None = None,
    scanner: Callable[[RootSpec, Path], ScanResult] | None = None,
    index_writer: Callable[..., dict[str, Any]] | None = None,
) -> RegistrationOutcome[T]:
    """Lock config, scan/verify the target root once, build staged SQLite, and atomically publish both."""
    resolved_home = (home or simulator_root()).expanduser().resolve()
    root_spec = RootSpec.model_validate(entry)
    root_path = Path(str(entry["path"])).expanduser().resolve()
    config = resolved_home / "configs/simulators/assets.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)

    with config_write_lock(config):
        scan_checkpoint()
        data = merge_root_entry(config, resolved_home, entry, root_path, replace_existing)
        if pre_scan is not None:
            if pre_scan.spec != root_spec or pre_scan.root != root_path:
                raise AssetError(f"预检快照与待登记根目录不匹配：{root_spec.id}: {root_path}")
            verify_snapshot_unchanged(pre_scan.snapshot, phase="预检与加锁")
            scan = pre_scan.result
            snapshot = pre_scan.snapshot
        else:
            scan_fn = scanner or asset_index.scan_root
            scan = scan_fn(root_spec, root_path)
            snapshot = capture_root_snapshot(root_spec, root_path, scan)

        validated = validate(scan) if validate is not None else None
        if not scan.assets:
            raise AssetError(f"在目录 {root_path} 中未发现可索引资产，请确认选择了正确的资产目录。")

        manifest = publish_registration(
            config,
            data,
            pre_scans={root_spec.id: (root_spec, root_path, scan)},
            index_writer=index_writer,
            verify_before_swap=lambda: verify_snapshot_unchanged(snapshot, phase="索引构建与发布"),
        )
    return RegistrationOutcome(config=config, manifest=manifest, scan=scan, validated=validated)


def upsert_root_entry(
    entry: Mapping[str, Any],
    home: Path | None = None,
    *,
    replace_existing: bool = False,
    pre_scan: PreScannedRoot | None = None,
    scanner: Callable[[RootSpec, Path], ScanResult] | None = None,
    index_writer: Callable[..., dict[str, Any]] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Validate and atomically merge a root spec into assets.yaml and rebuild the index."""
    outcome: RegistrationOutcome[None] = register_root_entry(
        entry,
        home,
        replace_existing=replace_existing,
        pre_scan=pre_scan,
        scanner=scanner,
        index_writer=index_writer,
    )
    return outcome.config, outcome.manifest


def rebuild_asset_index(home: Path | None = None) -> dict[str, Any]:
    """Rebuild index.sqlite from the current home's configs/simulators/assets.yaml under the config lock."""
    home_path = (home or simulator_root()).expanduser().resolve()
    config_path = home_path / "configs/simulators/assets.yaml"
    if not config_path.is_file():
        raise AssetError(f"尚未生成本机资产配置：{config_path}。请先下载一个 Profile 或导入本地资产目录。")
    return asset_index.build_index(config_path)

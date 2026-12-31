"""Immutable, file-backed assets published by local workspace jobs."""

from __future__ import annotations

import errno
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from .models import Asset, AssetError, ResolvedAsset, local_file, relative_path

PREFIX = "library://generated/"
USD_KIND = "scene.usd/v1"


def directory() -> Path:
    from .config import simulator_root

    return simulator_root() / "outputs" / "generated-scenes"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def content_id(entry: str, files: dict[str, str]) -> str:
    identity = json.dumps([USD_KIND, entry, files], ensure_ascii=True, sort_keys=True).encode()
    return hashlib.sha256(identity).hexdigest()


def resolve(identifier: str, *, verify: bool = True) -> ResolvedAsset:
    """Resolve a registered scene. Skip file digests only for catalog browsing."""
    key = identifier.removeprefix(PREFIX)
    if not identifier.startswith(PREFIX) or not re.fullmatch("[0-9a-f]{64}", key):
        raise AssetError("无效的生成资产 ID")
    base = directory() / key
    if any(path.is_symlink() for path in (base, base / "content", base / "artifact.json")):
        raise AssetError("生成场景目录不可使用符号链接")
    try:
        description = json.loads((base / "artifact.json").read_bytes())
    except FileNotFoundError as exc:
        raise AssetError("生成资产未登记") from exc
    except (OSError, ValueError) as exc:
        raise AssetError("生成场景清单无法读取") from exc
    if not isinstance(description, dict) or description.get("kind") != USD_KIND:
        raise AssetError("生成场景清单格式错误")
    if not isinstance(description.get("title"), str) or not isinstance(description.get("entry"), str):
        raise AssetError("生成场景清单格式错误")
    files = description.get("files")
    if (
        not isinstance(files, dict)
        or description["entry"] not in files
        or not all(isinstance(v, str) for v in files.values())
    ):
        raise AssetError("生成场景清单格式错误")
    root = base / "content"
    entry = description["entry"]
    if content_id(entry, files) != key:
        raise AssetError("登记的产物清单身份已改变")
    for name, sha in files.items():
        file = local_file(root, name)
        if not file.is_file() or (verify and digest(file) != sha):
            raise AssetError(f"场景依赖已改变：{name}")
    asset = Asset(
        identifier, "generated", description["title"], "environment", "generated", {"source": entry}, "static_usd"
    )
    return ResolvedAsset(asset, {"source": local_file(root, entry)}, root)


def catalog() -> list[dict]:
    entries = []
    for path in sorted(directory().glob("*/artifact.json")):
        if re.fullmatch("[0-9a-f]{64}", path.parent.name):
            try:
                asset = resolve(PREFIX + path.parent.name, verify=False).asset
            except (AssetError, OSError) as exc:
                if __package__.startswith("jiuwensymbiosis."):
                    from jiuwensymbiosis.utils.logging import get_logger

                    get_logger(__name__).warning("跳过不可用的生成场景 %s：%s", path.parent.name, exc)
                else:
                    import warnings

                    warnings.warn(f"跳过不可用的生成场景 {path.parent.name}：{exc}", stacklevel=2)
                continue
            entries.append(
                {
                    "id": asset.id,
                    "label": asset.name,
                    "backends": ["genesis"],
                    "preview_mode": "static_usd",
                    "robot_mode": "inspection",
                }
            )
    return entries


def publish(job_root: Path, description: dict, validate_dependencies: Callable[[Path, str], object]) -> str:
    """Verify staged file digests and USD dependencies before publishing by content ID."""
    if description.get("kind") != USD_KIND:
        raise AssetError("未知的场景产物类型")
    if not isinstance(description.get("title"), str):
        raise AssetError("场景标题必须为字符串")
    manifest_key = "job_files_manifest" if "job_files_manifest" in description else "files_manifest"
    if not all(isinstance(description.get(k), str) for k in ("root", "entry", manifest_key)):
        raise AssetError("场景产物缺少根目录、入口或清单路径")
    source = local_file(job_root, description["root"])
    entry = relative_path(description["entry"])
    if Path(entry).suffix.lower() not in {".usd", ".usda", ".usdc"}:
        raise AssetError("需要一个 USD 场景入口")
    inventory_path = (
        local_file(job_root, description["job_files_manifest"])
        if "job_files_manifest" in description
        else local_file(source, description["files_manifest"])
    )
    inventory = json.loads(inventory_path.read_bytes())
    if not isinstance(inventory, dict) or entry not in inventory:
        raise AssetError("产物清单缺少 USD 入口")
    return _publish(source, entry, description["title"], inventory, validate_dependencies)


def _check_usd(root: Path, entry: str) -> None:
    try:
        from pxr import Usd, UsdUtils
    except ImportError as exc:
        raise AssetError("登记场景需要安装 usd-core") from exc
    try:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(root / entry))
        if not layers or unresolved:
            raise AssetError(f"USD 依赖无法解析：{unresolved}")
        for ref in [*(layer.realPath for layer in layers), *assets]:
            path = Path(ref).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise AssetError(f"USD 依赖超出场景目录：{ref}")
        if not Usd.Stage.Open(str(root / entry)):
            raise AssetError("无法打开 USD 场景")
    except RuntimeError as exc:
        raise AssetError(f"USD 校验失败：{exc}") from exc


def register_scene(source: Path, entry: str, title: str) -> str:
    """Snapshot a self-contained local USD package without a job service."""
    if source.is_symlink() or not source.is_dir() or directory().resolve().is_relative_to(source.resolve()):
        raise AssetError("需要独立的本地场景目录")
    if relative_path(entry) != entry or Path(entry).suffix.lower() not in {".usd", ".usda", ".usdc"}:
        raise AssetError("需要规范的 USD 场景入口")
    if not title.strip():
        raise AssetError("场景标题不能为空")
    inventory = {}
    for path in source.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise AssetError(f"场景包不允许符号链接或特殊文件：{path.name}")
        if path.is_file():
            inventory[path.relative_to(source).as_posix()] = digest(path)
    if entry not in inventory:
        raise AssetError("场景包缺少 USD 入口")
    return _publish(source, entry, title.strip(), inventory, _check_usd)


def _publish(
    source: Path,
    entry: str,
    title: str,
    inventory: dict[str, str],
    validate_dependencies: Callable[[Path, str], object],
) -> str:
    key = content_id(entry, inventory)
    parent = directory()
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".stage-") as tmp:
        stage = Path(tmp) / "package"
        content = stage / "content"
        for name, expected in inventory.items():
            if relative_path(name) != name or name == ".":
                raise AssetError("产物路径必须规范化")
            original = local_file(source, name)
            dest = local_file(content, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, dest)
            if digest(dest) != expected:
                raise AssetError(f"产物摘要不匹配：{name}")
        validate_dependencies(content, entry)
        (stage / "artifact.json").write_text(
            json.dumps(
                {"kind": USD_KIND, "entry": entry, "title": title, "files": inventory},
                ensure_ascii=False,
            ),
            encoding="utf8",
        )
        try:
            stage.rename(parent / key)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
            resolve(PREFIX + key, verify=True)
    return PREFIX + key

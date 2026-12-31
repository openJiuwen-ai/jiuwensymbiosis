"""资产身份、文件表示、统一路径边界校验与流式摘要；不包含仿真器运行能力。"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote


class AssetError(ValueError):
    """资产配置、索引或文件不可用；调用方应显示原因。"""


def file_sha256(path: Path) -> str:
    """使用流式 I/O 计算文件 SHA-256，避免将大体积二进制整文件读入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_path(value: str) -> str:
    """接受根目录内的规范 POSIX 相对路径，拒绝 URL、反斜杠和目录穿越。"""
    path = PurePosixPath(value)
    invalid_syntax = not value or "\x00" in value or "\\" in value or ":" in value
    if invalid_syntax or path.is_absolute() or ".." in path.parts:
        raise AssetError(f"需要资产根目录内的相对路径：{value!r}")
    return path.as_posix()


def resolve_within_root(
    root: Path,
    reference: object,
    *,
    base: Path | None = None,
    allow_parent: bool = False,
    allow_absolute: bool = False,
    require_file: bool = False,
    context: str | None = None,
) -> Path:
    """统一路径越界与符号链接逃逸校验，覆盖所有资产文件与清单引用边界。"""
    label = f"{context}: {reference!r}" if context else f"{reference!r}"
    if not isinstance(reference, str) or not reference or any(c in reference for c in ("\x00", "\\", ":")):
        raise AssetError(f"需要资产根目录内的相对路径：{label}")
    posix = PurePosixPath(reference)
    if not allow_absolute and (posix.is_absolute() or Path(reference).is_absolute()):
        raise AssetError(f"需要资产根目录内的相对路径：{label}")
    if not allow_parent and ".." in posix.parts:
        raise AssetError(f"需要资产根目录内的相对路径：{label}")
    root_resolved = root.resolve()
    target = ((root if base is None else base) / reference).resolve()
    if not target.is_relative_to(root_resolved):
        raise AssetError(f"资产路径越界，离开根目录：{label}")
    if require_file and not target.is_file():
        raise AssetError(f"资产依赖缺失：{label}")
    return target


def local_file(root: Path, relative: str) -> Path:
    """解析文件并检查符号链接不会离开配置的根目录。"""
    return resolve_within_root(root, relative)


def asset_id(root_id: str, relative: str) -> str:
    """同一逻辑入口的 USD 后缀变体使用同一身份。"""
    stem = PurePosixPath(relative_path(relative)).with_suffix("").as_posix()
    return f"library://{root_id}/{quote(stem, safe='/_.-~')}"


@dataclass(frozen=True)
class Asset:
    """可检索的资产；路径均相对于 root_id，不将支持格式当作控制能力。"""

    id: str
    root_id: str
    name: str
    kind: str
    category: str
    representations: dict[str, str]
    preview_mode: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    material_bundle: dict[str, Any] = field(default_factory=dict)
    material_rules: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AssetPage:
    total: int
    items: list[Asset]
    limit: int
    offset: int


@dataclass(frozen=True)
class ResolvedAsset:
    """加载前重新检查的文件路径；不声明物理或控制已经验收。"""

    asset: Asset
    paths: dict[str, Path]
    root: Path

    @property
    def preview_path(self) -> Path:
        return self.paths["genesis_urdf"] if self.asset.preview_mode == "urdf" else self.paths["source"]

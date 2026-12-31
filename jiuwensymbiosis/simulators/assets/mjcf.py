"""Local MJCF file references, inspected without loading the physics engine."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from .models import AssetError, resolve_within_root


def mjcf_files(root: Path, entry: str) -> dict[str, str]:
    """Resolve includes and file assets within the configured library root."""
    files = {"source": entry}
    seen: set[Path] = set()
    active: set[Path] = set()
    root_resolved = root.resolve()

    def checked(reference: str, *, base: Path, allow_parent: bool = True, require_file: bool = True) -> Path:
        try:
            return resolve_within_root(
                root_resolved,
                reference,
                base=base,
                allow_parent=allow_parent,
                allow_absolute=False,
                require_file=require_file,
            )
        except AssetError as exc:
            raise AssetError(f"MJCF 引用缺失或离开资产根目录：{reference}") from exc

    source = checked(entry, base=root_resolved, allow_parent=False)

    def visit(path: Path, inherited: dict[str, str], *, first: bool = False) -> None:
        if path in active:
            raise AssetError("MJCF include 存在循环")
        if path in seen:
            return
        active.add(path)
        seen.add(path)
        try:
            xml = ET.parse(path).getroot()
        except ET.ParseError as exc:
            raise AssetError(f"无效 MJCF XML：{path}") from exc
        if first and xml.tag != "mujoco":
            raise AssetError("MJCF 入口必须以 mujoco 为根元素")
        compiler = xml.find("compiler")
        options = {**inherited, **(compiler.attrib if compiler is not None else {})}
        for node in xml.iter():
            name = node.get("file")
            if not name:
                continue
            if node.tag == "include":
                reference = checked(name, base=path.parent)
                visit(reference, options)
            else:
                folder = options.get("meshdir" if node.tag == "mesh" else "texturedir", options.get("assetdir", ""))
                asset_base = checked(folder, base=source.parent, require_file=False) if folder else source.parent
                reference = checked(name, base=asset_base)
            if reference != source:
                relative = reference.relative_to(root_resolved).as_posix()
                if relative not in files.values():
                    files[f"reference_{len(files)}"] = relative
        active.remove(path)

    visit(source, {}, first=True)
    return files

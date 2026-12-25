# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Collect the wheel overlays and target dependency notices for build_ohos_core_bundle.sh."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from importlib.metadata import distribution
from pathlib import Path, PurePath

_TARGET = "aarch64-unknown-linux-ohos"
_NOTICE = "Open_Source_Software_Notice.txt"
_LICENSE_NAMES = ("LICENSE", "LICENCE", "COPYING", "UNLICENSE")
_CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"


def _wheel_path(root: Path, relative: PurePath) -> Path:
    """Reject links in the overlay or installed wheel, including links to siblings under the same root."""
    if relative.is_absolute() or ".." in relative.parts or root.is_symlink():
        raise ValueError(f"Unexpected wheel path {relative}")
    path = root
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"Unexpected wheel path {relative}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unexpected wheel path {relative}")
    return path


def copy_wheels(dest: Path) -> None:
    """Keep the installed pure Python distributions and their verified license files."""
    inventory = {}
    for name in ("openjiuwen", "json-repair"):
        dist = distribution(name)
        if name == "openjiuwen" and dist.version != "0.1.17":
            raise ValueError("Activate the Symbiosis environment with openjiuwen==0.1.17")
        if "Root-Is-Purelib: true" not in (dist.read_text("WHEEL") or ""):
            raise ValueError(f"{name} must be a pure Python wheel")
        root = dist.locate_file("")
        if not isinstance(root, Path):
            raise ValueError(f"Expected an installed wheel directory for {name}")
        licenses = []
        for item in dist.files or ():
            info = item.parts[0].endswith(".dist-info")
            if not info and item.parts[0] != name.replace("-", "_"):
                continue
            if item.suffix == ".pyc" or item.name in {"direct_url.json", "INSTALLER", "REQUESTED", "RECORD"}:
                continue
            if not item.hash or item.hash.mode != "sha256":
                raise ValueError(f"Cannot verify installed file {item}")
            data = _wheel_path(root, item).read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            if digest != item.hash.value:
                raise ValueError(f"Invalid wheel checksum for {item}")
            if info and item.name.upper().startswith(_LICENSE_NAMES) and data.strip():
                licenses.append(str(item))
            path = _wheel_path(dest, item)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not licenses:
            raise ValueError(f"No license file in {name} {dist.version} wheel metadata")
        inventory[name] = {"version": dist.version, "licenses": sorted(licenses)}
    _wheel_path(dest, Path("WHEELS.json")).write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")


def _target_packages(work: Path) -> list[dict]:
    # Only the OHOS target artifacts count. The workspace lockfile also includes
    # unrelated members, host build tools, proc macros and test dependencies.
    # Both Cargo commands run from the Rust snapshot root.
    source_dir = work / "src"
    target_dir = (source_dir / "target" / _TARGET).resolve()
    packages = {p["id"]: p for p in json.loads((work / "metadata.json").read_text(encoding="utf-8"))["packages"]}
    included = set()
    with (work / "build.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["reason"] == "compiler-artifact" and any(
                (source_dir / name).resolve().is_relative_to(target_dir) for name in event["filenames"]
            ):
                included.add(event["package_id"])
    result = [packages[key] for key in included]
    if not {"openjiuwen-py", "openjiuwen-core", "pyo3"} <= {p["name"] for p in result}:
        raise ValueError("Missing Rust Core or PyO3 target artifacts")
    return sorted(result, key=lambda p: (p["name"], p["version"], p["id"]))


def _cargo_source(package: dict, workspace: Path) -> str:
    """Keep the full locked source identity, but never publish private Cargo URLs or host paths."""
    source = package["source"]
    if source is not None:
        if not isinstance(source, str) or not source:
            raise ValueError(f"Invalid Cargo source for {package['name']}")
        return source
    root = Path(package["manifest_path"]).resolve().parent
    if not root.is_relative_to(workspace):
        raise ValueError(f"Local crate {package['name']} outside Rust snapshot")
    return "path+" + root.relative_to(workspace).as_posix()


def _supplements(notice: Path) -> set[str]:
    """Consecutive crate headings may share one source and license in a notice paragraph."""
    entries: set[str] = set()
    for paragraph in notice.read_text(encoding="utf-8").split("\n\n"):
        lines = paragraph.strip("\n").splitlines()
        fields = set()
        for line in lines:
            key, _, value = line.partition(":")
            if value.strip():
                fields.add(key)
        if not {"Source", "License"} <= fields:
            continue
        for line in lines:
            if not line.startswith("Software: "):
                break
            entries.add(line)
    return entries


def _crate_files(package: dict, stage: Path, notices: set[str], source: str, digest: str) -> list[str]:
    """Preserve original notices, including bundled subdirectories such as ring/third_party."""
    name, version = package["name"], package["version"]
    root = Path(package["manifest_path"]).parent
    declared = package["license_file"]
    paths = {
        p
        for p in root.rglob("*")
        if p.is_file() and p.name.upper().startswith((*_LICENSE_NAMES, "NOTICE", "COPYRIGHT"))
    }
    if declared:
        paths.add(root / declared)
    refs = []
    # Distinct sources may supply crates of the same name and version.
    directory = stage / "rust" / "licenses" / f"{name}-{version}"
    if source != _CRATES_IO:
        directory /= digest
    for src in sorted(paths):
        rel = src.relative_to(root)
        if ".." in rel.parts or src.is_symlink() or not src.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"License file outside {name} source tree")
        data = src.read_bytes()
        if not data.strip():
            raise ValueError(f"Empty license or notice file for {name}: {rel}")
        path = directory / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        refs.append(path.relative_to(stage).as_posix())
    if not declared and not any(p.parent == root and p.name.upper().startswith(_LICENSE_NAMES) for p in paths):
        if (name, source, package["license"]) == ("openjiuwen-py", "path+crates/ffi/py", "Apache-2.0"):
            refs.append("rust/LICENSE")
        else:
            entry = f"Software: {name} {version} ({package['license']})"
            if source != _CRATES_IO:
                entry += f" [cargo-source-sha256={digest}]"
            if entry not in notices:
                raise ValueError(
                    f"Missing license for {name} {version}. Verify upstream terms and add to {_NOTICE}: {entry}"
                )
            refs.append(f"sym/{_NOTICE}")
    return refs


def collect_licenses(work: Path, stage: Path) -> None:
    """Build a per-target inventory without publishing the builder's absolute paths."""
    rust = stage / "rust"
    license_text = (rust / "LICENSE").read_text(encoding="utf-8")
    if "Apache License" not in license_text or "END OF TERMS AND CONDITIONS" not in license_text:
        raise ValueError("Check the Rust Core license")
    if "Software: " not in (rust / _NOTICE).read_text(encoding="utf-8"):
        raise ValueError("Missing Rust Core third-party notices")
    notices = _supplements(stage / "sym" / _NOTICE)
    inventory = []
    workspace = (work / "src").resolve()
    for package in _target_packages(work):
        if not (package["license"] or package["license_file"]):
            raise ValueError(f"Missing Cargo license declaration for {package['name']}")
        source = _cargo_source(package, workspace)
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        inventory.append(
            {
                "name": package["name"],
                "version": package["version"],
                "license": package["license"],
                "source_sha256": digest,
                "files": _crate_files(package, stage, notices, source, digest),
            }
        )
    (rust / "CARGO-LICENSES.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    work_dir = Path(sys.argv[1]).resolve()
    stage_dir = work_dir / "bundle"
    copy_wheels(stage_dir / "python")
    collect_licenses(work_dir, stage_dir)

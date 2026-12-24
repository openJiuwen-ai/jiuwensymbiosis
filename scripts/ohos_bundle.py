# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Collect the wheel overlays and target dependency notices for build_ohos_core_bundle.sh."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from importlib.metadata import distribution
from pathlib import Path

_TARGET = "aarch64-unknown-linux-ohos"
_NOTICE = "Open_Source_Software_Notice.txt"
_LICENSE_NAMES = ("LICENSE", "LICENCE", "COPYING")


def copy_wheels(dest: Path) -> None:
    """Keep the installed pure Python distributions and their verified license files."""
    inventory = {}
    for name in ("openjiuwen", "json-repair"):
        dist = distribution(name)
        if name == "openjiuwen" and dist.version != "0.1.17":
            raise ValueError("Activate the Symbiosis environment with openjiuwen==0.1.17")
        if "Root-Is-Purelib: true" not in (dist.read_text("WHEEL") or ""):
            raise ValueError(f"{name} must be a pure Python wheel")
        licenses = []
        for item in dist.files or ():
            info = item.parts[0].endswith(".dist-info")
            if not info and item.parts[0] != name.replace("-", "_"):
                continue
            if item.suffix == ".pyc" or item.name in {"direct_url.json", "INSTALLER", "REQUESTED", "RECORD"}:
                continue
            if item.is_absolute() or ".." in item.parts:
                raise ValueError(f"Unexpected wheel path {item}")
            if not item.hash or item.hash.mode != "sha256":
                raise ValueError(f"Cannot verify installed file {item}")
            data = Path(item.locate()).read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            if digest != item.hash.value:
                raise ValueError(f"Invalid wheel checksum for {item}")
            if info and item.name.upper().startswith(_LICENSE_NAMES) and data.strip():
                licenses.append(str(item))
            path = dest / item
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not licenses:
            raise ValueError(f"No license file in {name} {dist.version} wheel metadata")
        inventory[name] = {"version": dist.version, "licenses": sorted(licenses)}
    (dest / "WHEELS.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")


def _target_packages(work: Path) -> list[dict]:
    # Only the OHOS target artifacts count. The workspace lockfile also includes
    # unrelated members, host build tools, proc macros and test dependencies.
    target_dir = work / "src" / "target" / _TARGET
    packages = {p["id"]: p for p in json.loads((work / "metadata.json").read_text(encoding="utf-8"))["packages"]}
    included = set()
    with (work / "build.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["reason"] == "compiler-artifact" and any(
                Path(name).is_relative_to(target_dir) for name in event["filenames"]
            ):
                included.add(event["package_id"])
    result = [packages[key] for key in included]
    if not {"openjiuwen-py", "openjiuwen-core", "pyo3"} <= {p["name"] for p in result}:
        raise ValueError("Missing Rust Core or PyO3 target artifacts")
    return sorted(result, key=lambda p: (p["name"], p["version"]))


def _crate_files(package: dict, stage: Path, notices: set[str]) -> list[str]:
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
    for src in sorted(paths):
        rel = src.relative_to(root)
        if ".." in rel.parts or src.is_symlink() or not src.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"License file outside {name} source tree")
        data = src.read_bytes()
        if not data.strip():
            raise ValueError(f"Empty license or notice file for {name}: {rel}")
        path = stage / "rust" / "licenses" / f"{name}-{version}" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        refs.append(path.relative_to(stage).as_posix())
    if not declared and not any(p.parent == root and p.name.upper().startswith(_LICENSE_NAMES) for p in paths):
        if name == "openjiuwen-py" and package["source"] is None:
            refs.append("rust/LICENSE")
        elif package["source"] == "registry+https://github.com/rust-lang/crates.io-index" and (
            f"Software: {name} {version} ({package['license']})" in notices
        ):
            refs.append(f"sym/{_NOTICE}")
        else:
            raise ValueError(f"Missing license for {name} {version}. Verify upstream terms and supplement {_NOTICE}")
    return refs


def collect_licenses(work: Path, stage: Path) -> None:
    """Build a per-target inventory without publishing the builder's absolute paths."""
    rust = stage / "rust"
    license_text = (rust / "LICENSE").read_text(encoding="utf-8")
    if "Apache License" not in license_text or "END OF TERMS AND CONDITIONS" not in license_text:
        raise ValueError("Check the Rust Core license")
    if "Software: " not in (rust / _NOTICE).read_text(encoding="utf-8"):
        raise ValueError("Missing Rust Core third-party notices")
    notices = set((stage / "sym" / _NOTICE).read_text(encoding="utf-8").splitlines())
    inventory = []
    for package in _target_packages(work):
        if not (package["license"] or package["license_file"]):
            raise ValueError(f"Missing Cargo license declaration for {package['name']}")
        inventory.append(
            {
                "name": package["name"],
                "version": package["version"],
                "license": package["license"],
                "files": _crate_files(package, stage, notices),
            }
        )
    (rust / "CARGO-LICENSES.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    work_dir = Path(sys.argv[1]).resolve()
    stage_dir = work_dir / "bundle"
    copy_wheels(stage_dir / "python")
    collect_licenses(work_dir, stage_dir)

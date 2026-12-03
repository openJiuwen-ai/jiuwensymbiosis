"""Explicit registration and pinned downloads for external policy-robot assets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING or __package__ != "assets":
    from .._paths import simulator_root
else:
    from _paths import simulator_root
from .config import RootSpec, config_write_lock, load_config
from .downloads import check_cancelled, download_file, run_download
from .index import write_asset_index
from .models import AssetError, local_file
from .policy_files import MICRODUCK_ARENA, MICRODUCK_FILES, MICRODUCK_REVISION, jumper_export_files
from .probe import probe_urdf
from .scanners import scan_root

__all__ = ["complete_policies", "fetch_assets", "register_robot", "upsert_root_entry"]

REVISIONS = {
    "jumper": ("https://github.com/KingKongRobotics/jumper.git", "198686eac0d188815d0943e9fee50de415edc80a"),
    "microduck": ("https://github.com/pollen-robotics/microduck_rl.git", "0daab160d3fb1c2cbaba16a4a19052f36709dd9e"),
    "galbot_one_golf": (
        "https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description.git",
        "2d496b053f0d4e9e2688f59fac66022f447226be",
    ),
}
POLICY_REVISION = MICRODUCK_REVISION
JUMPER_MANIFEST = "88a1e061ac17853837063cc3f1b69737042f4372fd931177ee6b4464172a3948"
GALBOT_ONE_GOLF_DIGESTS = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "urdf/galbot_one_golf.urdf": "8e7722191495d8b96ca8d64cc5dff918fb9cd673c74b70728641856d757e3b48",
}


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise AssetError(f"Asset SHA256 mismatch: {path.name}")


def verify_galbot_release(root: Path) -> None:
    for relative, digest in GALBOT_ONE_GOLF_DIGESTS.items():
        verify_digest(local_file(root, relative), digest)


def _policy_sources(body: str):
    if body == "jumper":
        revision = REVISIONS[body][1]
        for _, _, relative, digest in jumper_export_files():
            yield relative, f"https://raw.githubusercontent.com/KingKongRobotics/jumper/{revision}/{relative}", digest
        return
    for name, digest in MICRODUCK_FILES.items():
        yield (
            f"policies/{name}",
            f"https://huggingface.co/pollen-robotics/microduck-policies/resolve/{POLICY_REVISION}/{name}",
            digest,
        )
    for name, release in MICRODUCK_ARENA.items():
        for filename, digest in release["files"].items():
            url = f"https://huggingface.co/{release['repo']}/resolve/{release['revision']}/{filename}"
            yield f"policies/arena/{name}/{filename}", url, digest


def complete_policies(body: str, root: Path, *, cancel_event: threading.Event | None = None) -> None:
    """Fill a local official model checkout. Existing files are verified and never overwritten."""
    root = root.expanduser().resolve(strict=True)
    if body not in {"jumper", "microduck"}:
        raise AssetError(f"Unsupported policy robot for policy completion: {body}")
    entry = "assets/jumper/jumper.xml" if body == "jumper" else "src/mjlab_microduck/robot/microduck/scene.xml"
    if not local_file(root, entry).is_file():
        raise AssetError("An existing official robot model checkout is required")
    with tempfile.TemporaryDirectory(prefix=".policy-download-", dir=root) as temp:
        pending: list[tuple[Path, str, str]] = []
        for relative, url, digest in _policy_sources(body):
            check_cancelled(cancel_event)
            target = local_file(root, relative)
            if target.exists():
                verify_digest(target, digest)
                continue
            path = Path(temp) / str(len(pending))
            download_file(url, path, cancel_event=cancel_event)
            verify_digest(path, digest)
            pending.append((path, relative, digest))
        check_cancelled(cancel_event)
        for path, relative, digest in pending:
            target = local_file(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, target)
            except FileExistsError:
                verify_digest(target, digest)


def fetch_assets(body: str, destination: Path, *, cancel_event: threading.Event | None = None) -> None:
    """Fetch official assets once; refuse to alter any existing destination."""
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Asset directory already exists; use --source without --fetch: {destination}")
    if body not in REVISIONS:
        raise AssetError(f"Unsupported policy robot: {body}")
    git_executable = shutil.which("git")
    if git_executable is None:
        raise AssetError("Git executable is required to fetch robot assets")
    url, revision = REVISIONS[body]
    destination.parent.mkdir(parents=True, exist_ok=True)
    patterns = (
        [
            "/assets/jumper/",
            "/out/bundle_example/jumper/",
            "/LICENSE",
            "/NOTICE",
            "/licenses/",
            *("/" + rel for _, _, rel, _ in jumper_export_files()),
        ]
        if body == "jumper"
        else [
            "/urdf/galbot_one_golf.urdf",
            "/urdf/meshes/",
            "/LICENSE",
            "/README.md",
        ]
        if body == "galbot_one_golf"
        else ["/src/mjlab_microduck/robot/microduck/", "/scripts/infer_policy.py", "/LICENSE", "/LICENSE-MODELS.md"]
    )
    with tempfile.TemporaryDirectory(prefix=".robot-assets-", dir=destination.parent) as temporary:
        checkout = Path(temporary) / "checkout"
        for command in (
            [git_executable, "init", str(checkout)],
            [git_executable, "-C", str(checkout), "remote", "add", "origin", url],
            [git_executable, "-C", str(checkout), "sparse-checkout", "set", "--no-cone", *patterns],
            [git_executable, "-C", str(checkout), "fetch", "--filter=blob:none", "--depth=1", "origin", revision],
            [git_executable, "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"],
        ):
            if cancel_event is None:
                subprocess.run(
                    command,
                    check=True,
                    stdout=sys.stderr,
                    timeout=6 * 3600,
                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                )
            else:
                run_download(command, cancel_event=cancel_event)
        actual = subprocess.check_output(
            [git_executable, "-C", str(checkout), "rev-parse", "HEAD"],
            text=True,
            timeout=10,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        ).strip()
        if actual != revision:
            raise AssetError("Unexpected upstream revision")
        if body == "microduck":
            complete_policies(body, checkout, cancel_event=cancel_event)
        elif body == "galbot_one_golf":
            verify_galbot_release(checkout)
            probe_urdf(local_file(checkout, "urdf/galbot_one_golf.urdf"), checkout)
        else:
            bundle = checkout / "out/bundle_example/jumper"
            verify_digest(bundle / "bundle.json", JUMPER_MANIFEST)
            for relative, entry in json.loads((bundle / "bundle.json").read_text())["files"].items():
                path = (bundle / relative).resolve()
                if not path.is_relative_to(bundle.resolve()):
                    raise AssetError("Jumper bundle reference leaves its directory")
                verify_digest(path, entry["sha256"])
            for _, _, relative, digest in jumper_export_files():
                verify_digest(checkout / relative, digest)
        # mkdir reserves the name, protecting a destination created during the download.
        check_cancelled(cancel_event)
        destination.mkdir()
        checkout.rename(destination)


def upsert_root_entry(
    entry: dict[str, object],
    home: Path | None = None,
    *,
    replace_existing: bool = False,
) -> tuple[Path, dict[str, object]]:
    """Validate and atomically merge a root spec into assets.yaml and rebuild the index."""
    home = (home or simulator_root()).expanduser().resolve()
    root_spec = RootSpec.model_validate(entry)
    root_path = Path(str(entry["path"])).expanduser().resolve()
    scan = scan_root(root_spec, root_path)
    if not scan.assets:
        raise AssetError(f"在目录 {root_path} 中未发现可索引资产，请确认选择了正确的资产目录。")
    config = home / "configs/simulators/assets.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    with config_write_lock(config):
        data = _merged_registration(config, home, entry, root_path, replace_existing)
        manifest = _publish_registration(config, data)
    return config, manifest


def _merged_registration(
    config: Path, home: Path, entry: dict[str, object], root_path: Path, replace_existing: bool
) -> dict:
    if config.is_file():
        loaded = load_config(config)
        data: dict = yaml.safe_load(config.read_text(encoding="utf-8"))
        existing_idx = next((idx for idx, root in enumerate(data["roots"]) if root["id"] == entry["id"]), None)
        if existing_idx is not None:
            existing = data["roots"][existing_idx]
            existing_resolved = loaded.roots.get(str(entry["id"]))
            same_target = existing_resolved == root_path and {k: v for k, v in existing.items() if k != "path"} == {
                k: v for k, v in entry.items() if k != "path"
            }
            if not same_target:
                if not replace_existing:
                    raise AssetError(f"{entry['id']} root already points elsewhere; edit assets.yaml explicitly")
                data["roots"][existing_idx] = entry
        else:
            data["roots"].append(entry)
    else:
        data = {"version": 1, "index": str(home / "outputs/simulator-assets/index.sqlite"), "roots": [entry]}
    return data


def _publish_registration(config: Path, data: dict) -> dict:
    # Keep the candidate YAML beside the live one so relative roots and index resolve identically.
    with tempfile.NamedTemporaryFile(dir=config.parent, suffix=".yaml", delete=False) as stream:
        candidate = Path(stream.name)
    try:
        candidate.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        loaded = load_config(candidate)
        loaded.index.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=loaded.index.parent, prefix=".register-") as directory:
            staged_index = Path(directory) / "index.sqlite"
            manifest = write_asset_index(replace(loaded, source=config, index=staged_index))
            with tempfile.TemporaryDirectory(dir=config.parent, prefix=".register-") as backup_dir:
                previous = Path(backup_dir) / "assets.yaml"
                if config.exists():
                    shutil.copy2(config, previous)
                    shutil.copymode(previous, candidate)
                candidate.replace(config)
                try:
                    staged_index.replace(loaded.index)
                except BaseException:
                    if previous.exists():
                        previous.replace(config)
                    else:
                        config.unlink()
                    raise
        return manifest
    finally:
        candidate.unlink(missing_ok=True)


def register_robot(
    body: str,
    source: Path,
    home: Path | None = None,
    *,
    replace_existing: bool = False,
) -> dict[str, str]:
    """Append a complete external robot checkout without replacing existing roots."""
    if body not in REVISIONS:
        raise AssetError(f"Unsupported robot asset: {body}")
    source = source.expanduser().resolve()
    home = (home or simulator_root()).expanduser().resolve()
    entry: dict[str, object] = {"id": body, "path": str(source), "scanner": body}
    asset = scan_root(RootSpec.model_validate(entry), source).assets[0]
    if body == "microduck" and asset.preview_mode != "microduck":
        raise AssetError("请先下载官方 policies/velstand.onnx 和 policies/manifest.json")
    config, _ = upsert_root_entry(entry, home, replace_existing=replace_existing)
    backend = "genesis" if body == "galbot_one_golf" else "mujoco"
    robot_mode = "inspection" if body == "galbot_one_golf" else body
    return {"backend": backend, "scene_id": asset.id, "robot_mode": robot_mode, "config": str(config)}

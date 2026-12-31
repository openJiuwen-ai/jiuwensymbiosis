"""Explicit registration and pinned downloads for external policy-robot assets."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__ != "assets":
    from .._paths import simulator_root
else:
    from _paths import simulator_root
from .catalog import (
    GALBOT_ONE_GOLF_DIGESTS,
    GIT_ROBOTS,
    JUMPER_MANIFEST,
    REVISIONS,
    asset_backend,
    is_runnable_asset,
    jumper_export_files,
    policy_sources,
    robot_mode_for,
    root_entry,
)
from .downloads import _publish_checkout as _publish_checkout
from .downloads import check_cancelled, download_file, fetch_pinned_git_repo, publish_directory
from .index import write_asset_index
from .models import Asset, AssetError, file_sha256, local_file, resolve_within_root
from .probe import probe_urdf
from .registry import PreScannedRoot, publish_registration, register_root_entry
from .registry import upsert_root_entry as _registry_upsert_root_entry
from .scanners import ScanResult, scan_root

__all__ = ["complete_policies", "fetch_assets", "register_robot", "upsert_root_entry"]

_DEFAULT_SCAN_ROOT = scan_root


def verify_digest(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise AssetError(f"Asset SHA256 mismatch: {path.name}")


def verify_galbot_release(root: Path) -> None:
    for relative, digest in GALBOT_ONE_GOLF_DIGESTS.items():
        verify_digest(local_file(root, relative), digest)


def verify_policy_bundle(root: Path, manifest: str) -> None:
    """Validate the pinned Jumper manifest and every referenced file on fresh and reused installs."""
    manifest_file = local_file(root, manifest)
    verify_digest(manifest_file, JUMPER_MANIFEST)
    for relative, entry in json.loads(manifest_file.read_text(encoding="utf-8"))["files"].items():
        path = resolve_within_root(manifest_file.parent, relative, require_file=True, context="Jumper bundle")
        verify_digest(path, entry["sha256"])


def _policy_sources(body: str):
    revision = REVISIONS[body][1] if body in REVISIONS else None
    return policy_sources(body, revision=revision, export_files=jumper_export_files)


def complete_policies(body: str, root: Path, *, cancel_event: threading.Event | None = None) -> None:
    """Fill a local official model checkout. Existing files are verified and never overwritten."""
    root = root.expanduser().resolve(strict=True)
    source = GIT_ROBOTS.get(body)
    if source is None or source.policy_entry is None:
        raise AssetError(f"Unsupported policy robot for policy completion: {body}")
    if not local_file(root, source.policy_entry).is_file():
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


TIMEOUT_ENV = "JIUWENSYMBIOSIS_ASSET_GIT_TIMEOUT"
DEFAULT_GIT_TIMEOUT = 120.0


def _asset_git_timeout() -> float:
    """Resolve the asset git timeout, reporting bad input as ``AssetError``.

    A bare ``int(os.environ.get(...))`` raises an unattributed ``ValueError``
    ("invalid literal for int() with base 10: '120s'") that never names the
    variable, breaking this module's ``AssetError`` contract. ``timeout<=0`` is
    rejected too: ``subprocess`` treats it as already expired, so an operator
    who sets ``0`` meaning "no limit" would kill every fetch instantly.
    """
    raw = os.environ.get(TIMEOUT_ENV)
    if raw is None:
        return DEFAULT_GIT_TIMEOUT
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise AssetError(f"{TIMEOUT_ENV} must be a number of seconds, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise AssetError(f"{TIMEOUT_ENV} must be a positive number of seconds, got {raw!r}")
    return value


def _git_failure(
    cause: subprocess.SubprocessError | OSError,
    label: str,
    timeout: float,
    body: str,
    revision: str,
) -> AssetError:
    """Translate one failed git command into an operator-facing ``AssetError``.

    Both helpers below build their message here so the two paths cannot drift.
    The reward is not "unhandled becomes handled": the CLI already catches
    ``SubprocessError`` and ``OSError``. It is that the raw message quotes the
    temp checkout and omits the variable, so a stuck fetch reads as "network
    hung" without saying what to change.
    """
    if isinstance(cause, subprocess.TimeoutExpired):
        return AssetError(
            f"{label} timed out after {timeout:g}s for {body} ({revision[:12]}); "
            f"raise {TIMEOUT_ENV} if the network is slow"
        )
    if isinstance(cause, subprocess.CalledProcessError):
        return AssetError(f"{label} failed with exit {cause.returncode} for {body} ({revision[:12]})")
    if isinstance(cause, OSError):
        # git can vanish or become unexecutable between ``shutil.which`` and the
        # spawn. Name the file and the operation; the bare OS text does not say
        # which command of the six broke.
        detail = cause.strerror or type(cause).__name__
        return AssetError(f"{label} could not be run for {body} ({revision[:12]}): {detail}")
    # Any other SubprocessError. Kept for safety even though the two helpers
    # narrow their ``except`` clauses; see the type of ``cause`` above.
    return AssetError(f"{label} failed for {body} ({revision[:12]})")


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
    # Validate the override before creating any directory: a bad value must not
    # leave an empty destination.parent behind, which is what
    # test_fetch_rejects_invalid_git_timeout_before_creating_directories pins.
    git_timeout = _asset_git_timeout()
    source = GIT_ROBOTS[body]
    url, revision = REVISIONS[body]
    destination.parent.mkdir(parents=True, exist_ok=True)
    patterns = source.sparse_patterns(export_files=jumper_export_files)
    with tempfile.TemporaryDirectory(prefix=".robot-assets-", dir=destination.parent) as temporary:
        checkout = Path(temporary) / "checkout"
        fetch_pinned_git_repo(
            git_executable,
            url,
            revision,
            checkout,
            sparse_patterns=patterns,
            filter_blobs=True,
            cancel_event=cancel_event,
            timeout=git_timeout,
            error_mapper=lambda exc, label: _git_failure(exc, label, git_timeout, body, revision),
            mismatch_error=lambda _: AssetError("Unexpected upstream revision"),
        )
        if source.fetch_policies_on_clone:
            complete_policies(body, checkout, cancel_event=cancel_event)
        if source.file_digests:
            verify_galbot_release(checkout)
        if source.urdf_probe_role is not None:
            probe_urdf(local_file(checkout, source.required_files[source.urdf_probe_role]), checkout)
        if source.bundle_manifest is not None:
            verify_policy_bundle(checkout, source.bundle_manifest)
        if source.has_exports:
            for _, _, relative, digest in jumper_export_files():
                verify_digest(local_file(checkout, relative), digest)
        publish_directory(checkout, destination, cancel_event=cancel_event)


def _effective_scanner():
    return scan_root if scan_root is not _DEFAULT_SCAN_ROOT else None


def upsert_root_entry(
    entry: dict[str, object],
    home: Path | None = None,
    *,
    replace_existing: bool = False,
    pre_scan: PreScannedRoot | None = None,
) -> tuple[Path, dict[str, object]]:
    """Validate and atomically merge a root spec into assets.yaml and rebuild the index."""
    return _registry_upsert_root_entry(
        entry,
        home,
        replace_existing=replace_existing,
        pre_scan=pre_scan,
        scanner=_effective_scanner(),
        index_writer=write_asset_index,
    )


def _publish_registration(config: Path, data: dict[str, Any]) -> dict[str, Any]:
    return publish_registration(config, data, index_writer=write_asset_index)


def register_robot(
    body: str,
    source: Path,
    home: Path | None = None,
    *,
    replace_existing: bool = False,
    pre_scan: PreScannedRoot | None = None,
) -> dict[str, str]:
    """Append a complete external robot checkout without replacing existing roots."""
    if body not in REVISIONS:
        raise AssetError(f"Unsupported robot asset: {body}")
    source = source.expanduser().resolve()
    home = (home or simulator_root()).expanduser().resolve()
    entry = root_entry(body, source)

    def _validate_robot(scan: ScanResult) -> Asset:
        if not scan.assets:
            raise AssetError(f"在目录 {source} 中未发现可索引资产，请确认选择了正确的资产目录。")
        asset = scan.assets[0]
        if not is_runnable_asset(body, asset):
            raise AssetError("请先下载官方 policies/velstand.onnx 和 policies/manifest.json")
        return asset

    outcome = register_root_entry(
        entry,
        home,
        replace_existing=replace_existing,
        validate=_validate_robot,
        pre_scan=pre_scan,
        scanner=_effective_scanner(),
        index_writer=write_asset_index,
    )
    if outcome.validated is None:
        raise AssetError("机器人注册未返回校验结果")
    return {
        "backend": asset_backend(body),
        "scene_id": outcome.validated.id,
        "robot_mode": robot_mode_for(body),
        "config": str(outcome.config),
    }

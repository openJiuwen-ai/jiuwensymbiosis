"""Explicit registration and pinned downloads for external policy-robot assets."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import yaml

from .._paths import simulator_root
from .config import RootSpec, load_config
from .index import build_index
from .models import AssetError, local_file
from .policy_files import MICRODUCK_ARENA, MICRODUCK_FILES, MICRODUCK_REVISION, jumper_export_files
from .scanners import scan_root

__all__ = ["complete_policies", "fetch_assets", "register_robot"]

REVISIONS = {
    "jumper": ("https://github.com/KingKongRobotics/jumper.git", "198686eac0d188815d0943e9fee50de415edc80a"),
    "microduck": ("https://github.com/pollen-robotics/microduck_rl.git", "0daab160d3fb1c2cbaba16a4a19052f36709dd9e"),
}
POLICY_REVISION = MICRODUCK_REVISION
JUMPER_MANIFEST = "88a1e061ac17853837063cc3f1b69737042f4372fd931177ee6b4464172a3948"


def verify_digest(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise AssetError(f"Asset SHA256 mismatch: {path.name}")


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


def complete_policies(body: str, root: Path) -> None:
    """Fill a local official model checkout. Existing files are verified and never overwritten."""
    root = root.expanduser().resolve(strict=True)
    entry = "assets/jumper/jumper.xml" if body == "jumper" else "src/mjlab_microduck/robot/microduck/scene.xml"
    if body not in REVISIONS or not local_file(root, entry).is_file():
        raise AssetError("An existing official robot model checkout is required")
    with tempfile.TemporaryDirectory(prefix=".policy-download-", dir=root) as temp:
        pending: list[tuple[Path, str, str]] = []
        for relative, url, digest in _policy_sources(body):
            target = local_file(root, relative)
            if target.exists():
                verify_digest(target, digest)
                continue
            path = Path(temp) / str(len(pending))
            with urlopen(url, timeout=120) as response, path.open("wb") as output:
                shutil.copyfileobj(response, output)
            verify_digest(path, digest)
            pending.append((path, relative, digest))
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


def _git_spawn_options() -> dict[str, object]:
    """Detach git from our process group so forked helpers are not reparented to us.

    ``subprocess.run(timeout=...)`` only kills the direct child. ``git fetch``
    forks ``git-remote-https`` / ``index-pack``, and on POSIX those survive the
    direct child's death. Running each command in its own session keeps that
    collateral sub-tree out of our own group. The helpers are still orphaned
    rather than reaped -- ``subprocess.run`` does not expose the child pid on the
    timeout path -- so this narrows the blast radius instead of eliminating it.
    """
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _run_git(args: list[str], executable: str, timeout: float, body: str, revision: str, *, label: str) -> None:
    """Run one git command, streaming its output and mapping failures onto ``AssetError``."""
    try:
        subprocess.run(  # noqa: S603 - fixed argv, executable resolved via shutil.which
            [executable, *args],
            check=True,
            stdout=sys.stderr,
            timeout=timeout,
            **_git_spawn_options(),
        )
    except subprocess.TimeoutExpired as exc:
        raise _git_failure(exc, label, timeout, body, revision) from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise _git_failure(exc, label, timeout, body, revision) from exc


def _run_git_output(
    args: list[str],
    executable: str,
    timeout: float,
    body: str,
    revision: str,
    *,
    label: str,
) -> str:
    """Run one git command and return its stdout, mapping failures the same way."""
    try:
        return subprocess.check_output(  # noqa: S603 - fixed argv, resolved executable
            [executable, *args],
            text=True,
            timeout=timeout,
            **_git_spawn_options(),
        ).strip()
    except subprocess.TimeoutExpired as exc:
        raise _git_failure(exc, label, timeout, body, revision) from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise _git_failure(exc, label, timeout, body, revision) from exc


def _publish_checkout(checkout: Path, destination: Path) -> None:
    """Move the finished checkout onto the placeholder directory.

    ``destination`` was created empty by ``fetch_assets`` to reserve the name. POSIX
    ``rename`` replaces an empty directory, so it succeeds as-is. Windows raises
    ``FileExistsError``/``WinError 183`` even for an empty target, so the placeholder
    is removed only on that failure and the rename retried once. Doing the ``rmdir``
    unconditionally would reopen the window the placeholder exists to close: on POSIX
    a concurrent writer's empty directory would be silently replaced.
    """
    try:
        checkout.rename(destination)
        return
    except OSError:
        if os.name != "nt":
            raise
    # Windows only. The placeholder must still be the empty directory we created;
    # if anything was written into it, refuse rather than delete someone's files.
    try:
        destination.rmdir()
    except OSError as exc:
        raise AssetError(f"Cannot publish assets to a non-empty destination: {destination}") from exc
    try:
        checkout.rename(destination)
    except OSError as exc:
        raise AssetError(f"Cannot move downloaded assets into place: {destination}") from exc


def fetch_assets(body: str, destination: Path) -> None:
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
        else ["/src/mjlab_microduck/robot/microduck/", "/scripts/infer_policy.py", "/LICENSE", "/LICENSE-MODELS.md"]
    )
    with tempfile.TemporaryDirectory(prefix=".robot-assets-", dir=destination.parent) as temporary:
        checkout = Path(temporary) / "checkout"
        for args, label in (
            (["init", str(checkout)], "git init"),
            (["-C", str(checkout), "remote", "add", "origin", url], "git remote add"),
            (["-C", str(checkout), "sparse-checkout", "set", "--no-cone", *patterns], "git sparse-checkout"),
            (["-C", str(checkout), "fetch", "--filter=blob:none", "--depth=1", "origin", revision], "git fetch"),
            (["-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"], "git checkout"),
        ):
            _run_git(args, git_executable, git_timeout, body, revision, label=label)
        actual = _run_git_output(
            ["-C", str(checkout), "rev-parse", "HEAD"],
            git_executable,
            git_timeout,
            body,
            revision,
            label="git rev-parse",
        )
        if actual != revision:
            raise AssetError("Unexpected upstream revision")
        if body == "microduck":
            complete_policies(body, checkout)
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
        # mkdir reserves the name, protecting against a destination created while
        # the download was in flight.
        destination.mkdir()
        _publish_checkout(checkout, destination)


def register_robot(body: str, source: Path, home: Path | None = None) -> dict[str, str]:
    """Append a complete external robot checkout without replacing existing roots."""
    if body not in REVISIONS:
        raise AssetError(f"Unsupported policy robot: {body}")
    source = source.expanduser().resolve()
    home = (home or simulator_root()).expanduser().resolve()
    entry = {"id": body, "path": str(source), "scanner": body}
    asset = scan_root(RootSpec.model_validate(entry), source).assets[0]
    if body == "microduck" and asset.preview_mode != "microduck":
        raise AssetError("请先下载官方 policies/velstand.onnx 和 policies/manifest.json")
    config = home / "configs/simulators/assets.yaml"
    if config.is_file():
        load_config(config)
        data = yaml.safe_load(config.read_text())
        existing = next((root for root in data["roots"] if root["id"] == body), None)
        if existing is not None and existing != entry:
            raise AssetError(f"{body} root already points elsewhere; edit assets.yaml explicitly")
        if existing is None:
            data["roots"].append(entry)
    else:
        data = {"version": 1, "index": str(home / "outputs/simulator-assets/index.sqlite"), "roots": [entry]}
    config.parent.mkdir(parents=True, exist_ok=True)
    candidate = config.with_suffix(".candidate.yaml")
    try:
        candidate.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        load_config(candidate)
        candidate.replace(config)
    finally:
        candidate.unlink(missing_ok=True)
    build_index(load_config(config))
    return {"backend": "mujoco", "scene_id": asset.id, "robot_mode": body, "config": str(config)}

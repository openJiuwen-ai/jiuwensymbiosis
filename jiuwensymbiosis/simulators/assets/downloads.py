"""Unified asset download runner with process-group cleanup, pinned git fetch, and atomic publish.

Standard library only so ``python -P downloads.py file|snapshot ...`` runs cleanly in isolation.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.request import urlopen


class DownloadCancelled(RuntimeError):
    pass


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled("已取消当前资产操作。")


def _taskkill_path() -> Path:
    root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
    if not root.is_absolute():
        raise OSError("Windows system directory must be absolute")
    return root / "System32" / "taskkill.exe"


def _kill_process_group(pid: int) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                [str(_taskkill_path()), "/F", "/T", "/PID", str(pid)], check=True, capture_output=True, timeout=5
            )
        else:
            os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except (OSError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning("Could not terminate download process group %s: %s", pid, exc)


def run_download(
    command: list[str],
    *,
    cancel_event: threading.Event | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
) -> str:
    """Run one transfer subprocess in its own process group and SIGKILL the group on cancel/timeout."""
    check_cancelled(cancel_event)
    deadline = None if timeout is None else time.monotonic() + timeout
    with subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as process:
        try:
            while True:
                check_cancelled(cancel_event)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout if timeout is not None else 0.0)
                wait_s: float | None
                if cancel_event is not None:
                    wait_s = min(0.2, remaining) if remaining is not None else 0.2
                else:
                    wait_s = remaining
                try:
                    output, error = process.communicate(timeout=wait_s)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            # Git, Git LFS, and transfer helpers inherit this process group; reap the entire group.
            _kill_process_group(process.pid)
            process.communicate()
            raise
        check_cancelled(cancel_event)
        if process.returncode:
            _kill_process_group(process.pid)
            raise subprocess.CalledProcessError(process.returncode, command, output=output, stderr=error)
        return output


def fetch_pinned_git_repo(
    git_executable: str,
    url: str,
    revision: str,
    checkout_dir: Path,
    *,
    sparse_patterns: Sequence[str] | None = None,
    filter_blobs: bool = False,
    lfs_pull: bool = False,
    cancel_event: threading.Event | None = None,
    timeout: float | None = None,
    error_mapper: Callable[[subprocess.SubprocessError | OSError, str], Exception] | None = None,
    mismatch_error: Callable[[str], Exception] | None = None,
) -> Path:
    """Clone and verify one pinned git commit through the unified process-group runner."""

    def _run(args: list[str], label: str) -> str:
        try:
            return run_download([git_executable, *args], cancel_event=cancel_event, timeout=timeout)
        except (subprocess.SubprocessError, OSError) as exc:
            if error_mapper is not None:
                raise error_mapper(exc, label) from exc
            raise

    steps: list[tuple[list[str], str]] = [
        (["init", str(checkout_dir)], "git init"),
        (["-C", str(checkout_dir), "remote", "add", "origin", url], "git remote add"),
    ]
    if sparse_patterns is not None:
        steps.append(
            (["-C", str(checkout_dir), "sparse-checkout", "set", "--no-cone", *sparse_patterns], "git sparse-checkout")
        )
    fetch_args = ["-C", str(checkout_dir), "fetch"]
    if filter_blobs:
        fetch_args.append("--filter=blob:none")
    fetch_args.extend(["--depth=1", "origin", revision])
    steps.append((fetch_args, "git fetch"))
    steps.append((["-C", str(checkout_dir), "checkout", "--detach", "FETCH_HEAD"], "git checkout"))

    for args, label in steps:
        _run(args, label)

    actual = _run(["-C", str(checkout_dir), "rev-parse", "HEAD"], "git rev-parse").strip()
    if actual != revision:
        raise (
            mismatch_error(actual)
            if mismatch_error is not None
            else ValueError(f"Unexpected upstream revision: {actual}")
        )
    if lfs_pull:
        _run(["-C", str(checkout_dir), "lfs", "pull", "origin"], "git lfs pull")
    return checkout_dir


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
    from .models import AssetError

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


def publish_directory(staged: Path, destination: Path, *, cancel_event: threading.Event | None = None) -> Path:
    """Atomically publish a verified staged directory onto a non-existent destination."""
    check_cancelled(cancel_event)
    # mkdir reserves the destination atomically, refusing to overwrite existing user data.
    destination.mkdir()
    try:
        _publish_checkout(staged, destination)
    except BaseException:
        try:
            destination.rmdir()
        except OSError:
            pass
        raise
    return destination


def download_file(
    url: str,
    path: Path,
    *,
    cancel_event: threading.Event | None = None,
    timeout: float | None = 120.0,
) -> None:
    try:
        if cancel_event is not None:
            run_download(
                [sys.executable, "-P", __file__, "file", url, str(path)], cancel_event=cancel_event, timeout=timeout
            )
            return
        with urlopen(url, timeout=timeout) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def download_snapshot(repo: str, revision: str, path: Path, *, cancel_event: threading.Event | None = None) -> None:
    if cancel_event is not None:
        run_download([sys.executable, "-P", __file__, "snapshot", repo, revision, str(path)], cancel_event=cancel_event)
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=str(path))


if __name__ == "__main__":
    if sys.argv[1] == "file":
        download_file(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == "snapshot":
        download_snapshot(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        raise SystemExit("unknown download operation")

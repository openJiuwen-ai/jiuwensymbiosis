"""Transfer pinned policy files and dataset snapshots with cancellable subprocesses."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen


class DownloadCancelled(RuntimeError):
    pass


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled("已取消当前资产操作。")


def run_download(command: list[str], *, cancel_event: threading.Event | None, cwd: Path | None = None) -> str:
    check_cancelled(cancel_event)
    deadline = time.monotonic() + 6 * 3600
    with (
        tempfile.TemporaryFile() as stdout,
        tempfile.TemporaryFile() as stderr,
        subprocess.Popen(
            command,
            cwd=cwd,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        ) as process,
    ):
        try:
            while True:
                check_cancelled(cancel_event)
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, 6 * 3600)
                try:
                    process.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        check_cancelled(cancel_event)
        stream = stderr if process.returncode else stdout
        stream.seek(max(0, stream.tell() - 16384))
        tail = stream.read().decode(errors="replace")
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, stderr=tail)
        return tail


def download_file(url: str, path: Path, *, cancel_event: threading.Event | None = None) -> None:
    if cancel_event is not None:
        run_download([sys.executable, "-P", __file__, "file", url, str(path)], cancel_event=cancel_event)
        return
    if urlsplit(url).scheme != "https":
        raise ValueError("policy files require HTTPS")
    # Individual policy files are much smaller than the full 180 MB Microduck bundle.
    limit = 256 * 1024**2
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "download"
        with urlopen(url, timeout=120) as response, pending.open("wb") as output:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError("policy redirect requires HTTPS")
            for block in iter(lambda: response.read(1024**2), b""):
                if output.tell() + len(block) > limit:
                    raise ValueError("policy file exceeds 256 MiB")
                output.write(block)
        pending.replace(path)


def download_snapshot(repo: str, revision: str, path: Path, *, cancel_event: threading.Event | None = None) -> None:
    if cancel_event is not None:
        run_download([sys.executable, "-P", __file__, "snapshot", repo, revision, str(path)], cancel_event=cancel_event)
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="operation", required=True)
    file = commands.add_parser("file")
    file.add_argument("url")
    snapshot = commands.add_parser("snapshot")
    snapshot.add_argument("repo")
    snapshot.add_argument("revision")
    for command in (file, snapshot):
        command.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.operation == "file":
        download_file(args.url, args.path)
    else:
        download_snapshot(args.repo, args.revision, args.path)

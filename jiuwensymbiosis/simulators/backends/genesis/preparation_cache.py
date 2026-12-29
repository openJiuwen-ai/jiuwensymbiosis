"""Disposable, content-addressed USD preparation results shared by local workers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def cache_root() -> Path | None:
    override = os.environ.get("JIUWEN_GENESIS_CACHE_DIR")
    if override == "off":
        return None
    if override:
        return Path(override).expanduser().resolve()
    base = os.environ.get("XDG_CACHE_HOME")
    home = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return home / "jiuwensymbiosis" / "genesis"


def atomic_write(path: Path, data: bytes) -> None:
    """Keep concurrent readers on complete files, including across filesystems."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        staged.replace(path)


class PreparationCache:
    """Validate the key and payload together. An unavailable cache is always a miss."""

    def __init__(self, kind: str):
        root = cache_root()
        self.directory = None if root is None else root / kind

    def read(self, key: str) -> bytes | None:
        if self.directory is None:
            return None
        try:
            with (self.directory / key[:2] / key).open("rb") as stream:
                checksum = stream.read(32)
                data = stream.read()
        except OSError:
            return None
        if not data or hashlib.sha256(key.encode() + data).digest() != checksum:
            return None
        return data

    def write(self, key: str, data: bytes) -> None:
        if self.directory is None:
            return
        checksum = hashlib.sha256(key.encode() + data).digest()
        try:
            atomic_write(self.directory / key[:2] / key, checksum + data)
        except OSError:
            # A read-only cache must not turn a valid shader into a failed conversion.
            return

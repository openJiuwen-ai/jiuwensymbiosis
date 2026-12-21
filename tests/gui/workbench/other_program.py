# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Another program holding devices, as the Runtime's per-device admission sees it, without a second process."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import IO, Any


class OtherProgram:
    """Holds devices the way another program's lease does: their locks, and reservation records naming it.

    What makes it another program is that no lease of this process holds those records, not the ``pid`` they
    name. By default they name this very process, as after a pid was reused or in a container where every
    program runs as PID 1: nothing may count them as this process's for that.
    """

    def __init__(self, pid: int | None = None) -> None:
        self.pid = os.getpid() if pid is None else pid
        self.held: list[str] = []
        self._locks: list[IO[str]] = []
        self._records: list[Path] = []

    def hold(self, resources: Any, keys: Iterable[str]) -> None:
        """Take ``keys`` from ``resources`` (a Runtime's ``ResourceManager``); a key held already stays held."""
        for key in keys:
            if key in self.held:
                continue
            lock = resources._path(key, ".lock").open("a+")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:  # someone else holds it: this program does not, so its handle goes
                lock.close()
                raise
            self._locks.append(lock)
            record = resources._path(key, ".json")
            owner = {"operation_id": "elsewhere", "generation": "g", "pid": self.pid, "operation": "task"}
            record.write_text(json.dumps({"resource": key, **owner, "state": "reserved"}))
            self._records.append(record)
            self.held.append(key)

    def leave(self) -> None:
        """Let every device go, as that program does when it ends; it holds nothing afterwards."""
        for record in self._records:
            record.unlink(missing_ok=True)
        for lock in self._locks:
            lock.close()
        self._records.clear()
        self._locks.clear()
        self.held.clear()

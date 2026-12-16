# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Stdout boundary for console scripts that emit JSON.

Kept out of ``jiuwensymbiosis.cli`` so agent code can redirect machine output
without importing the CLI package.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator
from typing import TextIO


@contextlib.contextmanager
def _machine_output(as_json: bool) -> Iterator[TextIO]:
    """Keep third-party logs on stderr while ``--json`` builds its payload.

    Importing the agent stack writes openjiuwen's console log to whatever
    ``sys.stdout`` is at handler-creation time. Redirecting before those imports
    means a fresh CLI process binds its console sink to stderr; the payload is
    then written to the saved stream, so stdout stays valid JSON (#18).

    This is a process-global, console-script boundary. When stdout is the real
    process stream, the file descriptor itself is redirected so child processes
    and C extensions (for example a local detector sidecar) cannot inherit fd 1
    and pollute the JSON. Captured or wrapped streams fall back to the Python
    object redirect.
    """
    out = sys.stdout
    if not as_json:
        yield out
        return
    err = sys.stderr
    use_real_stdout = out is sys.__stdout__
    with contextlib.redirect_stdout(err):
        if not use_real_stdout:
            yield out
            return
        try:
            fd, err_fd = out.fileno(), err.fileno()
        except (AttributeError, OSError, ValueError):
            yield out
            return

        out.flush()
        saved_fd = os.dup(fd)
        try:
            os.dup2(err_fd, fd)
            try:
                with os.fdopen(saved_fd, "w", encoding="utf-8", closefd=False) as payload:
                    yield payload
            finally:
                try:
                    out.flush()
                finally:
                    os.dup2(saved_fd, fd)
        finally:
            os.close(saved_fd)


__all__ = ["_machine_output"]

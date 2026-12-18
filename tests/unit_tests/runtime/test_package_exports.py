# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""What ``jiuwensymbiosis.runtime`` exports to a trusted in-process host is the worker's own code."""

from __future__ import annotations


def test_a_trusted_host_reuses_the_worker_s_own_pieces_from_the_package():
    """The workbench conversation and maintenance tools take these from the package, not from its modules: a
    star import must bind each to the very object the worker uses."""
    from jiuwensymbiosis.runtime import events, log_capture, session_cleanup, worker

    namespace: dict = {}
    exec("from jiuwensymbiosis.runtime import *", namespace)

    assert namespace["TaskEventRail"] is events.TaskEventRail
    assert namespace["LogCapture"] is log_capture.LogCapture
    assert namespace["Sanitizer"] is log_capture.Sanitizer
    assert namespace["settle_session"] is session_cleanup.settle_session
    assert namespace["settle_deferred"] is session_cleanup.settle_deferred
    assert namespace["with_cleanup_errors"] is session_cleanup.with_cleanup_errors
    assert namespace["runtime_agent_block"] is worker.runtime_agent_block


def test_importing_the_package_loads_no_rail_or_openjiuwen():
    """The host-only event rail and agent-block rule load on first use, so a plain import stays light."""
    import subprocess
    import sys
    from pathlib import Path

    script = (
        "import sys, jiuwensymbiosis.runtime\n"
        "loaded = sorted(m for m in sys.modules if m.startswith(('openjiuwen', 'jiuwensymbiosis.rails')))\n"
        "print(loaded)\n"
    )
    root = Path(__file__).resolve().parents[3]
    child = subprocess.run(
        [sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=60, check=True
    )

    assert child.stdout.strip().splitlines()[-1] == "[]"

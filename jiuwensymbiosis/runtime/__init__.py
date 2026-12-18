"""Headless task submission and local resource admission.

Importing this package does not load a GUI, calibration or an adapter. Bindings
load the selected adapter only when prepare_binding() is called.

Besides single tasks, the package exports what a trusted in-process host that drives its own
session reuses (the built-in workbench does, for its conversation and its maintenance tools): the
task event rail, credential redaction and log capture, the teardown protocol, and the rule for a
YAML agent block. These are not part of the plugin interface and may change with the worker. The
event rail and the agent-block rule load on first use, so importing this package loads no agent
rail or openjiuwen.
"""

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.artifacts import decode_frame
from jiuwensymbiosis.runtime.jobs import Runtime, RuntimeClosedError
from jiuwensymbiosis.runtime.log_capture import LogCapture, Sanitizer
from jiuwensymbiosis.runtime.resources import (
    TASK_OPERATION,
    ProcessSlotBlockedError,
    ProcessSlotBusyError,
    ResourceBlockedError,
    ResourceBusyError,
    ResourceLease,
    ResourceManager,
)
from jiuwensymbiosis.runtime.results import normalize_result
from jiuwensymbiosis.runtime.session_cleanup import settle_deferred, settle_session, with_cleanup_errors
from jiuwensymbiosis.runtime.store import RequestConflictError

__all__ = [
    "Runtime",
    "RuntimeClosedError",
    "CleanupReport",
    "ResourceManager",
    "ResourceLease",
    "TASK_OPERATION",
    "ResourceBusyError",
    "ResourceBlockedError",
    "ProcessSlotBusyError",
    "ProcessSlotBlockedError",
    "RequestConflictError",
    "prepare_binding",
    "default_workspace",
    "BindingSnapshot",
    "decode_frame",
    "normalize_result",
    "TaskEventRail",
    "LogCapture",
    "Sanitizer",
    "settle_session",
    "settle_deferred",
    "with_cleanup_errors",
    "runtime_agent_block",
]


def __getattr__(name):
    if name in {"prepare_binding", "BindingSnapshot", "default_workspace"}:
        from jiuwensymbiosis.runtime import bindings

        return getattr(bindings, name)
    if name == "TaskEventRail":
        from jiuwensymbiosis.runtime.events import TaskEventRail

        return TaskEventRail
    if name == "runtime_agent_block":
        from jiuwensymbiosis.runtime.worker import runtime_agent_block

        return runtime_agent_block
    raise AttributeError(name)

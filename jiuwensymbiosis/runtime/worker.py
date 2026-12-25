"""Single-task execution through the existing agent, planner, rails and session."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_robot_task
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError
from jiuwensymbiosis.api.outcome_result import preflight_failure, valid_task_outcome
from jiuwensymbiosis.api.outcome_spec import env_preflight_error, parse_outcome
from jiuwensymbiosis.errors import error_code
from jiuwensymbiosis.runtime.log_capture import LogCapture, Sanitizer
from jiuwensymbiosis.runtime.results import WrappedResult, normalize_result, wrap_task_result
from jiuwensymbiosis.runtime.session_cleanup import (
    redacted_report,
    settle_deferred,
    settle_session,
    with_cleanup_errors,
)
from jiuwensymbiosis.utils.logging import get_logger

if TYPE_CHECKING:
    from jiuwensymbiosis.runtime.bindings import BindingSnapshot
    from jiuwensymbiosis.runtime.jobs import Runtime
    from jiuwensymbiosis.runtime.resources import ResourceLease

logger = get_logger(__name__)
_FORBIDDEN_OPTIONS = {"model", "model_spec", "extra_rails", "rails", "workspace", "extra_tools"}


def runtime_agent_block(config_data: dict[str, Any]) -> dict[str, Any]:
    """The YAML ``agent`` block a Runtime host may run: a mapping without host-owned keys.

    The host supplies the model, workspace, rails and tools; the YAML must not. Hosts that
    build their agent configuration themselves (the workbench conversation) apply the same rule.
    """
    agent = config_data.get("agent")
    if agent is None:
        return {}
    if not isinstance(agent, dict):
        raise TypeError("agent must be a mapping")
    _reject_host_owned(set(agent))
    return agent


def _reject_host_owned(keys: set[str]) -> None:
    forbidden = _FORBIDDEN_OPTIONS.intersection(keys)
    if forbidden:
        raise ValueError(f"runtime agent options do not accept {sorted(forbidden)}")


def build_agent_config(binding, options):
    if not isinstance(options, dict):
        raise ValueError("agent_options must be an object")
    data = binding.config_data()
    agent = runtime_agent_block(data)
    _reject_host_owned(set(options))
    config = RobotAgentConfig.from_dict(agent, overrides=options)
    config.validate(for_execution=True)
    config.model_spec = ModelSpec(**(data.get("model") or {}))
    config.workspace = str(binding.workspace)
    return config


class EventEmitter:
    def __init__(self, runtime, job_id, token, sanitize):
        self.runtime, self.job_id, self.token, self.sanitize = runtime, job_id, token, sanitize

    def event(self, kind, data):
        try:
            self.runtime.store.append_event(self.job_id, kind, self.sanitize(data))
        except Exception as exc:
            self.runtime.storage_failed(exc)
            self.token.set()
            raise

    def step_started(self, data):
        self.event("step_started", data)

    def step_finished(self, data):
        self.event("step_finished", data)

    def safety_event(self, data):
        self.event("safety_event", data)

    def frame(self, rgb):
        ref = self.runtime.artifacts.frame(self.job_id, rgb)
        if ref:
            self.event("frame", ref)

    def step_frame(self, index, rgb):
        ref = self.runtime.artifacts.frame(self.job_id, rgb, slot=str(index))
        if ref:
            self.event("step_frame", {"index": index, "artifact": ref})


class EventLogHandler(LogCapture):
    """Publish captured records as this job's ``log`` events."""

    def __init__(self, emitter):
        super().__init__(lambda data: emitter.event("log", data), emitter.sanitize)


@dataclass(frozen=True)
class JobRequest:
    """Everything one background task owns: identity, binding, lease and cancel."""

    runtime: Runtime
    job_id: str
    binding: BindingSnapshot
    query: str
    options: dict
    lease: ResourceLease
    token: CancelToken
    outcome: dict[str, object] | None = None


def _sanitize_result(wrapped_result: WrappedResult, sanitize: Sanitizer) -> dict[str, Any]:
    """Bound once. A truncated checklist can look like an entirely successful one."""
    clean: dict[str, Any] = sanitize(wrapped_result)
    if clean.get("outcome_requested"):
        payload = clean.get("result")
        if isinstance(payload, dict) and "outcome" in payload:
            task_outcome = payload["outcome"]
            raw = wrapped_result["result"]
            original = raw.get("outcome") if isinstance(raw, dict) else None
            if (
                not valid_task_outcome(original)
                or not valid_task_outcome(task_outcome)
                or len(task_outcome["checks"]) != len(original["checks"])
            ):
                del payload["outcome"]
    return clean


def run_job(request: JobRequest) -> None:
    runtime, job_id, binding, query, options, lease, token = (
        request.runtime,
        request.job_id,
        request.binding,
        request.query,
        request.options,
        request.lease,
        request.token,
    )
    from jiuwensymbiosis.runtime.events import TaskEventRail

    sanitize = Sanitizer(binding.config_data())
    emitter = EventEmitter(runtime, job_id, token, sanitize)
    handler = EventLogHandler(emitter)
    log = get_logger("jiuwensymbiosis")

    def detach_log() -> None:
        log.removeHandler(handler)
        handler.close()

    def publish_outcome(report: CleanupReport, phase: str) -> None:
        """Record a pass without letting a storage failure strand the next one."""
        try:
            runtime.store.update(
                job_id,
                {"phase": phase if report.released else "blocked", "result": published_result},
                event_kind="run_finished" if report.released else "blocked",
                event_data=published_result
                if report.released
                else sanitize({"cleanup": {**asdict(report), "released": False}}),
            )
        except Exception as exc:
            runtime.storage_failed(exc)
        # Detach before releasing the process slot to a new owner.
        if report.released:
            detach_log()
        runtime.record_cleanup(job_id, lease, report, sanitize=sanitize)

    def execute(session, config):
        task_options = {}
        if request.outcome is not None:
            token.raise_if_set()
            spec = parse_outcome(request.outcome)
            environment = getattr(session, "environment", "unknown")
            code = env_preflight_error(spec, environment=environment, env=getattr(session, "env", None))
            if code:
                return preflight_failure(spec, run_id=job_id, environment=environment, code=code)
            task_options["outcome"] = request.outcome
        config.extra_rails = [TaskEventRail(emitter, session, should_stop=token.is_set, redact=sanitize)]
        runtime.store.update(job_id, {"phase": "connecting"}, event_kind="connecting", event_data={})
        session.connect()
        token.raise_if_set()
        runtime.store.update(
            job_id,
            {"phase": "running"},
            event_kind="run_started",
            event_data={"query": sanitize(query), "adapter": binding.adapter},
        )
        from jiuwensymbiosis.env.protocol import JointDriver

        try:
            observation = session.env.get_observation()
        except Exception as exc:
            logger.debug("initial observation unavailable: %s", exc)
        else:
            if isinstance(getattr(session.env, "low_level", None), JointDriver) and observation.joints:
                pose = {
                    "binding_id": binding.binding_id,
                    "adapter": binding.adapter,
                    "joints": [float(v) for v in observation.joints],
                }
                runtime.store.update(job_id, {"start_pose": pose}, event_kind="start_pose", event_data=pose)
            if observation.rgb is not None:
                emitter.frame(observation.rgb)
        return run_robot_task(
            session, query, config, conversation_id=f"gui-{job_id}", cancel_token=token, **task_options
        )

    session = None
    config = None
    unrecoverable_cleanup: tuple[str, ...] = ()
    wrapped_result: WrappedResult = {"ok": False, "error": "execution did not start"}
    log.addHandler(handler)
    try:
        token.raise_if_set()
        config = build_agent_config(binding, options)
        handler.setLevel(config.logging.level.upper())
        config.logging.configure()
        session = binding.build_session()
        session.cancel_token = token
        config.prepare_session(session)
        result = execute(session, config)
        wrapped_result = wrap_task_result(result, outcome_requested=request.outcome is not None)
        wrapped_result["conversation_id"] = f"gui-{job_id}"
        wrapped_result["workspace"] = str(binding.workspace)
    except (RunCancelled, asyncio.CancelledError):
        wrapped_result = {
            "ok": True,
            "result": {"result_type": "stopped", "output": "cancelled"},
            "workspace": str(binding.workspace),
        }
    except Exception as exc:
        if isinstance(exc, HardwareCleanupError):
            unrecoverable_cleanup = (str(exc),)
        logger.exception("Task execution failed")
        wrapped_result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "error_type": type(exc).__name__,
            "error_code": error_code(exc),
        }
    finally:
        # Wait for real helper completion before attempting device disconnect.
        # If the bounded wait expires, publish blocked while the owner remains
        # alive to finish cleanup when that helper eventually returns.
        report = CleanupReport(errors=unrecoverable_cleanup)
        try:
            report = settle_session(session, token, runtime.cleanup_timeout, errors=unrecoverable_cleanup)
            if config is not None:
                trace_root = (
                    Path(config.modules.tracing.dir)
                    if config.modules.tracing.dir
                    else Path(binding.workspace) / "traces"
                )
                references = [
                    runtime.artifacts.register_trace(job_id, path)
                    for path in sorted(trace_root.glob(f"gui-{job_id}_*.json"))[:128]
                ]
                if references:
                    runtime.store.update(
                        job_id, {"artifacts": references}, event_kind="artifacts", event_data={"references": references}
                    )
            if request.outcome is not None:
                wrapped_result["outcome_requested"] = True
                wrapped_result["workspace"] = str(binding.workspace)
                wrapped_result["conversation_id"] = f"gui-{job_id}"
            wrapped_result["log_tail"] = "\n".join(handler.tail)
            published_result = _sanitize_result(wrapped_result, sanitize)
            phase = normalize_result(published_result)
            publish_outcome(report, phase)
            if report.pending_work:
                report = settle_deferred(session, token, errors=unrecoverable_cleanup)
                publish_outcome(report, phase)
        except Exception as exc:
            runtime.storage_failed(exc)
            # A persistence failure must not skip resource cleanup. Preserve
            # uncertain reports, while clean hardware can still be released.
            if session is not None and not lease.released:
                try:
                    report = settle_deferred(session, token)
                except Exception as cleanup_error:
                    report = CleanupReport(
                        errors=(str(cleanup_error),), pending_work=token.pending_work, connected=True
                    )
            report = with_cleanup_errors(report, unrecoverable_cleanup)
            try:
                if report.released:
                    detach_log()
                runtime.resources.finish(lease, redacted_report(report, sanitize))
            except Exception:
                logger.exception("Resource cleanup could not be recorded")
        finally:
            detach_log()

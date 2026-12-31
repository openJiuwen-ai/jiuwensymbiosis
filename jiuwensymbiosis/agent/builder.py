# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Build a single-robot Core agent or describe a future subagent."""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from types import ModuleType
from typing import Any

from jiuwensymbiosis.agent.abstractions import AgentCard
from jiuwensymbiosis.agent.config import (
    ROBOT_PROMPT_TEMPLATE,
    Mode,
    ModulesConfig,
    RailConfig,
    RobotAgentConfig,
    body_motion_constraints,
    build_model,
)
from jiuwensymbiosis.agent.harness import SkillUseRail, SubAgentConfig, create_agent
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.agent.trace import TraceRail
from jiuwensymbiosis.skills import SKILLS_DIR
from jiuwensymbiosis.utils.logging import TraceLogHandler

_JIUWENSYMBIOSIS_SETTINGS = Path.home() / ".jiuwensymbiosis" / "settings.json"

logger = logging.getLogger(__name__)

__all__ = [
    "body_motion_constraints",
    "build_robot_agent",
    "build_robot_agent_config",
]


def _read_settings_workspace() -> str | None:
    """Read workspace path from ``~/.jiuwensymbiosis/settings.json``."""
    try:
        if _JIUWENSYMBIOSIS_SETTINGS.exists():
            data = json.loads(_JIUWENSYMBIOSIS_SETTINGS.read_text(encoding="utf-8"))
            # json.loads returns Any; value is str|None at runtime
            return data.get("workspace")  # type: ignore[no-any-return]
    except (json.JSONDecodeError, OSError):
        pass
    return None


def _resolve_workspace(session: RobotSession, workspace: str | None) -> str:
    """Resolve the agent workspace path.

    Priority: explicit ``workspace`` argument > ``$JIUWENSYMBIOSIS_WORKSPACE`` >
    ``~/.jiuwensymbiosis/settings.json`` > ``~/.jiuwensymbiosis/{session.name}_workspace/``.

    The directory is created on first use for Core and per-task traces.
    Built-in skills are read directly from the package.
    """
    if workspace:
        path = Path(workspace).expanduser().resolve()
    else:
        env_ws = os.environ.get("JIUWENSYMBIOSIS_WORKSPACE")
        if env_ws:
            path = Path(env_ws).expanduser().resolve()
        else:
            settings_ws = _read_settings_workspace()
            if settings_ws:
                path = Path(settings_ws).expanduser().resolve()
            else:
                path = (Path.home() / ".jiuwensymbiosis" / f"{session.name}_workspace").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _format_tool_list(api: Any) -> str:
    """Format available tools as a bullet list for diagnostics."""
    from jiuwensymbiosis.tools.builder import list_tool_meta

    metas = list_tool_meta(api)
    if not metas:
        return "(no tools)"
    return "\n".join(f"- {m['name']}: {m['description']}" for m in metas)


class _RailRegistry:
    """Registry managing rail activation conditions and dynamic imports.

    Centralises all rail configuration and provides methods to check whether
    a rail should be enabled based on current session flags and capabilities.
    """

    _rails: list[RailConfig] = [
        RailConfig(
            rail_class_path="jiuwensymbiosis.rails.visual_feedback.VisualFeedbackRail",
            required_flags=["visual_feedback"],
            required_capabilities=["vision.camera"],
        ),
        RailConfig(
            rail_class_path="jiuwensymbiosis.rails.safety.SafetyRail",
            required_flags=["safety"],
            required=True,
            # Every capability the rail has a policy for (see _CAPABILITY_WATCH_TOOLS):
            # a body that can only drive or only raise its torso still gets pre-flight checks.
            any_capabilities=[
                "motion.cartesian",
                "motion.joint",
                "motion.base",
                "motion.lift",
                "motion.waist",
            ],
        ),
        RailConfig(
            rail_class_path="jiuwensymbiosis.rails.recovery.RecoveryRail",
            required_flags=["recovery"],
            # Any actuated robot benefits from post-failure recovery, not just
            # Cartesian/gripper arms: mobile-base / joint / dual-arm bodies too.
            # The rail prefers ``recovery_home()`` and falls back to ``home()`` if unavailable.
            any_capabilities=[
                "motion.cartesian",
                "motion.joint",
                "motion.base",
                "grasp.suction",
                "grasp.parallel",
                "motion.dual_arm",
                "manipulation.access",
            ],
        ),
    ]

    @classmethod
    def get_enabled_rails(
        cls,
        flag_states: dict[str, bool],
        session_capabilities: set[str],
        session: Any,
    ) -> list[Any]:
        """Return all rail instances whose activation conditions are met.

        Args:
            flag_states: Mapping of flag names to boolean values.
            session_capabilities: Available session capabilities.
            session: ``RobotSession`` passed to each rail constructor.

        Returns:
            List of instantiated rail objects.
        """
        enabled_rails: list[Any] = []
        for config in cls._rails:
            if cls._should_enable(flag_states, session_capabilities, config):
                stage = "import"
                try:
                    rail_class = cls._import_rail_class(config.rail_class_path)
                    stage = "construct"
                    enabled_rails.append(rail_class(session))
                except (ImportError, AttributeError) as e:
                    if config.required:
                        raise
                    logger.warning("Failed to %s %s: %s", stage, config.rail_class_path, e)
        return enabled_rails

    @classmethod
    def _should_enable(
        cls,
        flag_states: dict[str, bool],
        session_capabilities: set[str],
        config: RailConfig,
    ) -> bool:
        """Check whether a rail's activation conditions are satisfied."""
        if not all(flag_states.get(flag, False) for flag in config.required_flags):
            return False
        if config.required_capabilities:
            if not all(cap in session_capabilities for cap in config.required_capabilities):
                return False
        if config.any_capabilities:
            if not any(cap in session_capabilities for cap in config.any_capabilities):
                return False
        return True

    @classmethod
    def _import_rail_class(cls, rail_class_path: str) -> Any:
        """Dynamically import a rail class from its fully-qualified path."""
        module_path, class_name = rail_class_path.rsplit(".", 1)
        module: ModuleType = importlib.import_module(module_path)
        return getattr(module, class_name)


def _inject_trace_sinks(rails: list[Any], trace_rail: TraceRail | None) -> None:
    """Publish trace sinks together. Clearing tracing only removes builder-owned sinks."""
    frame_sink = _TraceFrameSink(trace_rail) if trace_rail and trace_rail.save_frames else None
    sinks = (("trace_sink", TraceRail, trace_rail), ("frame_sink", _TraceFrameSink, frame_sink))
    missing = object()
    changes: list[tuple[Any, str, Any]] = []
    try:
        for rail in rails:
            if rail is trace_rail:
                continue
            for name, owner, value in sinks:
                try:
                    descriptor = getattr(type(rail), name, None)
                    if isinstance(descriptor, property) and descriptor.fset is None:
                        continue
                    previous = getattr(rail, name, missing)
                    if previous is missing or (trace_rail is None and not isinstance(previous, owner)):
                        continue
                    restore = None if _closed_trace_sink(previous) else previous
                    changes.append((rail, name, restore))
                    setattr(rail, name, value)
                except (AttributeError, TypeError) as exc:
                    logger.warning("Failed to update %s on %r: %s", name, rail, exc)
    except BaseException as primary:
        for rail, name, previous in reversed(changes):
            try:
                # A setter can fail either before or after publishing a sink.
                if getattr(rail, name, missing) is not previous:
                    setattr(rail, name, previous)
            except BaseException as cleanup:
                primary.add_note(f"Restoring {name} failed: {cleanup!r}")
        raise


class _TraceFrameSink:
    """Builder-owned frame sink, distinguishable from caller-owned callbacks."""

    def __init__(self, trace_rail: TraceRail) -> None:
        self.trace_rail = trace_rail

    def __call__(self, rgb: Any, _tool_name: str) -> str | None:
        return self.trace_rail.save_frame_for_sink(rgb)


def _closed_trace_sink(sink: Any) -> bool:
    if isinstance(sink, _TraceFrameSink):
        sink = sink.trace_rail
    return isinstance(sink, TraceRail) and sink.closed


def _clear_retired_sinks(rails: list[Any], primary: BaseException) -> None:
    """Drop stale bindings even on rails not reached before a build failure."""
    for rail in rails:
        for name in ("trace_sink", "frame_sink"):
            try:
                if _closed_trace_sink(getattr(rail, name, None)):
                    setattr(rail, name, None)
            except BaseException as cleanup:
                primary.add_note(f"Clearing retired {name} failed: {cleanup!r}")


def _replace_session_trace_rail(session: RobotSession, trace_rail: TraceRail | None) -> None:
    """Replace the session-owned TraceRail, closing any prior builder instance."""
    previous = getattr(session, "_trace_rail", None)
    if previous is not None and previous is not trace_rail:
        # Leave the old reference available to disconnect() if teardown fails.
        previous.close()
    session.attach_trace_rail(trace_rail)


def _attach_trace_log_handlers(trace_rail: TraceRail, loggers: list[str], level: int) -> None:
    """Record ownership before the first logger is modified so rollback can detach it."""
    handler = TraceLogHandler(sink=trace_rail, level=level)
    trace_rail.attach_log_handler(handler, tuple(loggers))
    for name in loggers:
        logging.getLogger(name).addHandler(handler)


def _resolve_rails(
    session: RobotSession,
    modules: ModulesConfig,
    extra_rails: list[Any] | None,
) -> list[Any]:
    """Resolve module switches against session capabilities."""
    flag_states = {name: getattr(modules, name).enabled for name in ("visual_feedback", "safety", "recovery")}
    rails = _RailRegistry.get_enabled_rails(flag_states, set(session.env.capabilities), session)
    if extra_rails:
        rails.extend(extra_rails)
    return rails


def _actuation_caps(caps: set[str]) -> set[str]:
    """Capabilities that move hardware.

    Every ``motion.*``, ``grasp.*`` and ``manipulation.*`` string counts: a
    base, lifter, waist, servo stream, goal drive, dual arm, paddle gripper,
    or barrier mechanism is actuation even when the body has no Cartesian arm.
    ``planning.reachability``, vision, speech, ``simulation.truth`` and
    ``sorting.command`` do not match and stay eligible for parallel tool calls.
    """
    actuated: set[str] = set()
    prefixes = ("motion.", "grasp.", "manipulation.")
    for cap in caps:
        if isinstance(cap, str) and cap.startswith(prefixes):
            actuated.add(cap)
    return actuated


def _assert_sequential_for_motion(config: RobotAgentConfig, session: RobotSession) -> None:
    """Reject ``parallel_tool_calls=True`` when the env can move/actuate.

    Concurrent motion is physically unsafe, and openjiuwen's per-tool
    ``ctx.extra`` is a shared dict, so parallel dispatch races every rail that
    keys on the current step (TraceRail, VisualFeedbackRail). Non-actuation
    caps (vision / speech / reachability) are unaffected.
    """
    if not config.execution.stepagent.parallel_tool_calls:
        return
    caps = set(getattr(session.env, "capabilities", frozenset()) or frozenset())
    conflict = _actuation_caps(caps)
    if conflict:
        raise ValueError(
            f"parallel_tool_calls=True is not allowed with motion/grasp/manipulation "
            f"capabilities ({sorted(conflict)}): concurrent actuation is "
            f"physically unsafe and races the rail stack via shared ctx.extra."
        )


def _assert_no_tracing_with_parallel(config: RobotAgentConfig) -> None:
    """Reject ``parallel_tool_calls=True`` together with ``modules.tracing.enabled=True``.

    TraceRail keys its current step via the shared ``ctx.extra`` dict and
    ``entries[-1]`` — both race under parallel dispatch, so the trace would
    silently attach events to the wrong step. Tracing + parallel is not
    supported; pick one.
    """
    if config.execution.stepagent.parallel_tool_calls and config.modules.tracing.enabled:
        raise ValueError(
            "modules.tracing.enabled=True is not supported with parallel_tool_calls=True: "
            "TraceRail keys the current step via shared ctx.extra / entries[-1], "
            "which races under parallel dispatch. Disable tracing or use sequential."
        )


def _build_tools(
    session: RobotSession,
    mode: Mode,
    extra_tools: list[Any] | None,
    skills_enabled: bool = False,
    *,
    require_dispatcher: bool = False,
    tool_allowlist: frozenset[str] | None = None,
) -> list[Any]:
    """Build tool list for the agent based on operating mode and skill flag.

    Args:
        session: RobotSession providing api and globals.
        mode: ``"tool"`` / ``"code"`` / ``"hybrid"``.
        extra_tools: Additional tools to include.
        skills_enabled: Append ``RobotControlTool`` when ``True``.

    Returns:
        List of openjiuwen ``Tool`` / ``LocalFunction`` instances.
    """
    from jiuwensymbiosis.tools.builder import build_robot_tools
    from jiuwensymbiosis.tools.inproc_code import make_inproc_code_tool
    from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

    tools: list[Any] = []
    if mode in ("tool", "hybrid"):
        # planner_only: the LLM's tool list is the shared vocabulary, not every
        # dispatchable method. Bring-up / calibration tools stay reachable through
        # RobotControlTool and scripts; they just don't compete for attention here.
        tools.extend(build_robot_tools(session.api, env=session.env, planner_only=True))
    if mode in ("code", "hybrid"):
        tools.append(make_inproc_code_tool(session.globals_provider))
    if skills_enabled or require_dispatcher:
        tools.append(RobotControlTool(session.api, env=session.env))
    if extra_tools:
        tools.extend(extra_tools)
    return tools if tool_allowlist is None else [tool for tool in tools if tool.card.name in tool_allowlist]


def _maybe_append_skill_rail(rails: list[Any], skills_enabled: bool, session: RobotSession) -> list[Any]:
    """Append ``SkillUseRail`` when ``skills_enabled`` is set.

    Loads skills from the built-in ``jiuwensymbiosis/skills/`` directory
    without exposing generic tools (bash / code / read_file).
    """
    if not skills_enabled:
        return rails
    from jiuwensymbiosis.tools.robot_control_tool import _effective_capabilities

    rails.append(
        SkillUseRail(
            skills_dir=str(SKILLS_DIR),
            skill_mode="auto_list",
            include_tools=False,
            capabilities=_effective_capabilities(session.api, session.env),
        )
    )
    return rails


def _build_system_prompt(session: RobotSession, custom_prompt: str | None, mode: Mode = "hybrid") -> str:
    """Render ``ROBOT_PROMPT_TEMPLATE`` for this session.

    Only the robot name is interpolated; tool descriptions reach the LLM
    through the OpenAI ``tools`` field, not through prose duplication.

    When the agent runs an in-process code tool (``mode`` in ``code``/``hybrid``),
    the names available to that code (``env``, ``api``, ``np`` + any
    ``extra_globals``) are appended so the model knows what it can reference —
    otherwise ``extra_globals`` helpers stay invisible to the LLM.
    """
    if custom_prompt is not None:
        return custom_prompt
    desc = session.describe()
    base = ROBOT_PROMPT_TEMPLATE.format(robot_name=desc["name"]) + body_motion_constraints(desc)
    if mode not in ("code", "hybrid"):
        return base
    globals_section = _render_globals_section(session)
    if globals_section:
        return base + "\n\n" + globals_section
    return base


def _render_globals_section(session: RobotSession) -> str:
    """One prose line listing the names ``InProcessCodeTool`` injects.

    Reflected from ``session.globals_provider()`` so ``extra_globals`` additions
    are auto-documented without the adapter author editing the prompt.
    """
    keys = list(session.globals_provider().keys())
    if not keys:
        return ""
    names = ", ".join(f"`{k}`" for k in keys)
    return (
        "在代码模式（run_python）中，以下全局变量可直接使用："
        f"{names}。多步控制流可写进 run_python，把最终值赋给 RESULT。"
    )


def build_robot_agent(
    session: RobotSession,
    config: RobotAgentConfig | None = None,
) -> Any:
    """Build a ready-to-invoke ``RobotReActAgent`` bound to one robot session.

    Args:
        session: ``RobotSession`` with connected env and api.
        config: Omit to use the stepagent profile. An explicit configuration
            must set ``execution.mode="stepagent"``; a default-constructed
            ``RobotAgentConfig()`` selects fastagent and is rejected here.
            Use ``run_robot_task`` to dispatch by ``execution.mode``.

    Returns:
        A ``RobotReActAgent`` instance. Call ``await agent.close()`` when done. Invoke with
        ``asyncio.run(agent.invoke({"query": "...", "conversation_id": "..."}))``.

    The session's ``connect()`` / ``disconnect()`` is the caller's
    responsibility (use ``with session:`` for clean teardown).
    """
    return _build_agent(session, config or RobotAgentConfig(execution={"mode": "stepagent"}), fast=False)


def _assert_stepagent_mode(config: RobotAgentConfig) -> None:
    if config.execution.mode != "stepagent":
        raise ValueError(
            "build_robot_agent and build_robot_agent_config require "
            f"agent.execution.mode='stepagent'; got {config.execution.mode!r}. "
            "Construct RobotAgentConfig(execution={'mode': 'stepagent'}) for these builders, "
            "or use run_robot_task to dispatch by execution.mode."
        )


def _build_fast_agent(session: RobotSession, config: RobotAgentConfig) -> Any:
    """Build the fast runner's dispatcher and rails without loading skill documents."""
    return _build_agent(session, config, fast=True)


def _build_agent(session: RobotSession, config: RobotAgentConfig, *, fast: bool) -> Any:
    config.validate()
    if not fast:
        _assert_stepagent_mode(config)
        _assert_sequential_for_motion(config, session)
        _assert_no_tracing_with_parallel(config)
    # Propagate the strictness flag onto the session BEFORE the caller connects
    # it (typical: ``agent = build_robot_agent(session); with session: ...``).
    # If the session is already connected this is a no-op for this connect cycle.
    session.strict_capabilities = config.strict_capabilities
    # Centralised logging: one uniform format across all modules,
    # optional file output. Idempotent.
    config.logging.configure()
    model = config.model or build_model(config.model_spec)
    tools = _build_tools(
        session,
        "tool" if fast else config.execution.stepagent.mode,
        config.extra_tools,
        skills_enabled=config.modules.skills.enabled,
        require_dispatcher=fast,
        tool_allowlist=config.tool_allowlist,
    )
    rails = _resolve_rails(
        session,
        config.modules,
        config.extra_rails,
    )
    rails = _maybe_append_skill_rail(rails, config.modules.skills.enabled and not fast, session)
    sys_prompt = _build_system_prompt(
        session, config.execution.stepagent.system_prompt, mode=config.execution.stepagent.mode
    )
    workspace = _resolve_workspace(session, config.workspace)

    # Execution trace: TraceRail has high callback priority so it creates the
    # active step before safety/recovery/feedback rails emit events.
    trace_rail: TraceRail | None = None
    if config.modules.tracing.enabled:
        import logging as _logging

        trace_dir = config.modules.tracing.dir or str(Path(workspace) / "traces")
        trace_rail = TraceRail(
            session,
            workspace=workspace,
            max_entries=config.modules.tracing.max_entries,
            max_frames=config.modules.tracing.max_frames,
            save_frames=config.modules.tracing.save_frames,
            console=config.modules.tracing.console,
            capture_loggers=tuple(config.modules.tracing.capture_loggers),
            capture_log_level=_logging.WARNING,
            traces_dir=Path(trace_dir),
        )
        rails.insert(0, trace_rail)

        # Online diagnosis: depends on TraceRail (reads its active trace via
        # ctx.extra["trace_rail"]). Config validation rejects diagnosis without
        # tracing; attach it here after the trace exists.
        if config.modules.diagnosis.enabled:
            from jiuwensymbiosis.rails.diagnosis import DiagnosisRail

            rails.insert(
                0,
                DiagnosisRail(
                    session,
                    max_chars=config.modules.diagnosis.max_chars,
                    history_steps=config.modules.diagnosis.history_steps,
                    history_kinds=tuple(config.modules.diagnosis.history_kinds),
                ),
            )

    # Agent construction is lazy. Finish it before changing the caller's
    # rails or replacing a previous session's trace.
    agent = create_agent(
        robot_session=session,
        extra_tools=config.extra_tools,
        _builder_tools=True,
        model=model,
        system_prompt=sys_prompt,
        tools=tools,
        rails=rails,
        max_iterations=config.execution.stepagent.max_iterations,
        workspace=workspace,
        parallel_tool_calls=False if fast else config.execution.stepagent.parallel_tool_calls,
    )
    try:
        _replace_session_trace_rail(session, trace_rail)
        if trace_rail is not None:
            _attach_trace_log_handlers(trace_rail, list(config.modules.tracing.capture_loggers), logging.WARNING)
        # Only publish sinks once registration and log attachment have succeeded.
        _inject_trace_sinks(rails, trace_rail)
        return agent
    except BaseException as primary:
        try:
            if trace_rail is not None:
                trace_rail.close()
                if getattr(session, "_trace_rail", None) is trace_rail:
                    session.attach_trace_rail(None)
        except BaseException as cleanup:
            # Keep the session reference on close failure for disconnect() to retry.
            primary.add_note(f"Trace rollback failed: {cleanup!r}")
        finally:
            # close() retires the rail before attempting any fallible cleanup.
            # An injection setter may have published it and then failed to restore.
            _clear_retired_sinks(rails, primary)
        raise


def build_robot_agent_config(
    session: RobotSession,
    *,
    config: RobotAgentConfig | None = None,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Return a ``SubAgentConfig`` for multi-robot top-level agents.

    This describes a robot only. Executable delegation requires Runtime admission.

    Args:
        session: ``RobotSession`` for this sub-agent.
        config: Omit to use the stepagent profile. An explicit configuration
            must set ``execution.mode="stepagent"``; fastagent configurations
            (including ``RobotAgentConfig()``) raise ``ValueError``.
        name: Override sub-agent name (defaults to ``"robot_{session.name}"``).
        description: Override sub-agent description.

    Returns:
        A Symbiosis ``SubAgentConfig`` instance.
    """
    config = config or RobotAgentConfig(execution={"mode": "stepagent"})
    config.validate()
    _assert_stepagent_mode(config)
    _assert_sequential_for_motion(config, session)
    _assert_no_tracing_with_parallel(config)
    model = config.model or build_model(config.model_spec)
    tools = _build_tools(
        session,
        config.execution.stepagent.mode,
        config.extra_tools,
        skills_enabled=config.modules.skills.enabled,
        tool_allowlist=config.tool_allowlist,
    )
    rails = _resolve_rails(
        session,
        config.modules,
        config.extra_rails,
    )

    agent_name = name or f"robot_{session.name}"
    return SubAgentConfig(
        agent_card=AgentCard(
            name=agent_name,
            description=description or f"Robot control agent for {session.name}.",
        ),
        system_prompt=config.execution.stepagent.system_prompt,
        tools=tools,
        rails=rails,
        model=model,
        max_iterations=config.execution.stepagent.max_iterations,
        parallel_tool_calls=config.execution.stepagent.parallel_tool_calls,
    )

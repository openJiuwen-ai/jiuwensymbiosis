# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unified task entry — the speed switch between the two execution mechanisms.

``run_robot_task(session, query, config)`` dispatches on ``config.execution.mode``:

* ``"stepagent"``: build the ``RobotReActAgent`` and ``invoke`` it — per-step LLM
  orchestration, many round-trips. Identical to calling ``build_robot_agent`` +
  ``agent.invoke`` directly. For single-step debugging / verification.

* ``"fastagent"`` (default): ``plan_task`` composes skills or derives a plan from
  action contracts. ``run_sequence`` executes the validated steps without a
  per-step LLM call and can request a new plan if the world changes.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import monotonic
from typing import Any, cast

from jiuwensymbiosis.agent.abstractions import (
    AgentCallbackContext,
    AgentCallbackEvent,
    InvokeInputs,
    create_agent_session,
)
from jiuwensymbiosis.agent.builder import _build_fast_agent, build_robot_agent
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, cancellable_await
from jiuwensymbiosis.agent.config import RobotAgentConfig
from jiuwensymbiosis.agent.fast.sequence import qualifiers_for, special_ops_for_capabilities
from jiuwensymbiosis.agent.harness.robot_agent import ToolCompletionRail
from jiuwensymbiosis.agent.outcome import (
    EvidenceUnavailable,
    ExecutionFacts,
    FinalEvidence,
    RunEvidence,
    attach_outcome,
    bind_scene,
    collect_evidence,
    evaluate,
)
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.api.outcome_result import preflight_failure
from jiuwensymbiosis.api.outcome_spec import declared_effectors, parse_outcome
from jiuwensymbiosis.api.state import CONTAINMENT_RELATIONS
from jiuwensymbiosis.env.base import env_capabilities
from jiuwensymbiosis.env.final_state import FinalState

logger = logging.getLogger(__name__)

__all__ = ["run_robot_task", "run_fast_task"]


@contextmanager
def _finish_with(runner: asyncio.Runner, cleanup, *args):
    """Run an async cleanup from the synchronous runner, preserving the primary failure."""
    try:
        yield
    except BaseException as primary:
        try:
            runner.run(cleanup(*args))
        except BaseException as secondary:
            primary.add_note(f"Cleanup failed: {secondary!r}")
        raise
    else:
        runner.run(cleanup(*args))


def run_robot_task(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig | None = None,
    *,
    conversation_id: str | None = None,
    cancel_token: CancelToken | None = None,
    outcome: Mapping[str, object] | None = None,
) -> Any:
    """Run a task on ``session`` using the mechanism selected by ``config.execution.mode``.

    The session's ``connect()``/``disconnect()`` is the caller's responsibility
    (use ``with session:``).

    An explicit token applies only to this task. Passing None or omitting
    it inherits the host's session token. The host retains the hardware lease
    until outstanding driver work has finished, even after cancellation.

    Pass the unwrapped outcome mapping to request final checks in this session.
    Without it the original executor result is returned unchanged.
    """
    config = config or RobotAgentConfig()
    config.validate(for_execution=True)
    return _run_task(session, query, config, conversation_id, cancel_token, outcome)


@dataclass
class _SequenceResult:
    """Set only at the return from run_sequence, before callbacks see its result."""

    ok: bool | None = None


def _run_task(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig,
    conversation_id: str | None,
    cancel_token: CancelToken | None,
    outcome: Mapping[str, object] | None,
) -> Any:
    spec = parse_outcome(outcome) if outcome is not None else None
    with session.task_scope(cancel_token) as token:
        fast = config.execution.mode == "fastagent"
        if spec is None:
            if fast:
                return _run_fast_task(session, query, config, conversation_id, token)
            return _run_step_task(session, query, config, conversation_id or f"task-{uuid.uuid4().hex[:8]}")

        run_id = uuid.uuid4().hex
        environment = session.environment
        try:
            scene = bind_scene(session, spec, token)
            effectors = declared_effectors(spec, session.env)
        except EvidenceUnavailable as exc:
            _check_cancel(token)
            return preflight_failure(spec, run_id=run_id, environment=environment, code=exc.code)

        _check_cancel(token)
        calls = ToolCompletionRail()
        config = replace(config, extra_rails=calls.surround(config.extra_rails or []))
        conv_id = conversation_id or f"task-{run_id}"
        raw: Any
        if fast:
            sequence = _SequenceResult()
            raw = _run_fast_task(session, query, config, conv_id, token, sequence=sequence)
            # Planning can fail before a sequence exists. A callback cannot certify execution.
            ok = sequence.ok
            if ok is None and raw.get("ok") is False:
                ok = False
            execution = ExecutionFacts(ok, sequence.ok)
        else:
            raw = _run_step_task(session, query, config, conv_id)
            kind = raw.get("result_type") if isinstance(raw, Mapping) else getattr(raw, "result_type", None)
            if kind == "stopped":
                return raw
            reported = raw.get("ok", True) if isinstance(raw, Mapping) else getattr(raw, "ok", True)
            ok = True if kind == "answer" else None
            if kind == "error" or reported is not True:
                ok = False
            execution = ExecutionFacts(ok, None)

        _check_cancel(token)
        run = RunEvidence(run_id, environment, scene, effectors=effectors)
        if execution.execution_ok is not True:
            evidence = FinalEvidence(run, FinalState(), (), ("not_executed",))
        elif token is not None and token.pending_work:
            evidence = FinalEvidence(run, FinalState(), (), ("pending_work",))
        elif calls.unfinished:
            evidence = FinalEvidence(run, FinalState(), (), ("unfinished_change",))
        else:
            # Both executors have completed recovery, callbacks and agent cleanup.
            sampled_after = monotonic()
            evidence = collect_evidence(session, spec, run, token, sampled_after=sampled_after)
        task_outcome = evaluate(spec, execution, evidence)
        result = attach_outcome(raw, task_outcome)
        _check_cancel(token)
        return result


def _run_step_task(session: RobotSession, query: str, config: RobotAgentConfig, conv_id: str) -> Any:
    agent = build_robot_agent(session, config)

    async def invoke():
        try:
            result = await agent.invoke({"query": query, "conversation_id": conv_id})
        except BaseException as primary:
            try:
                await agent.close()
            except BaseException as secondary:
                primary.add_note(f"Agent cleanup failed: {secondary!r}")
            raise
        await agent.close()
        return result

    return asyncio.run(invoke())


def _action_param_sig(fn: Any) -> str:
    """Render a bound action's call params as ``(a, b?)`` — ``?`` = optional (has a
    default). Feeds the compiler exact param names for every action so it never
    invents them (e.g. ``target`` instead of ``box``). Object-agnostic: params are
    the same regardless of which object the task names.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return ""
    parts = [
        name + ("?" if p.default is not inspect.Parameter.empty else "")
        for name, p in params.items()
        if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    return "(" + ", ".join(parts) + ")"


def _check_cancel(token: CancelToken | None) -> None:
    if token is not None:
        token.raise_if_set()


def _scan_for(api: Any, names: list[str], token: CancelToken | None = None) -> tuple[list[dict], list[str]]:
    """Detect each name via the standing detector.

    Returns ``(found, scanned)`` — ``scanned`` lists only the names the detector actually
    answered for. A name whose detector call RAISED is absent from both: a broken detector
    is not evidence of absence, and reporting "looked for it, not there" off a crash would
    hand the planner a fact nobody established.
    """
    found: list[dict] = []
    scanned: list[str] = []
    for n in names:
        _check_cancel(token)
        try:
            res = api.analyze_scene(n)
        except RunCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - detector is best-effort
            logger.debug("[fast] analyze_scene(%r) failed: %s", n, exc)
            continue
        if isinstance(res, dict) and res.get("ok"):
            found.extend(res.get("objects") or [])
            scanned.append(n)
    return found, scanned


def _split_by_qualifier(
    objs: list[dict], refs: list[dict], reference: str, relation: str
) -> tuple[list[dict], list[dict]]:
    """Split ``objs`` into (satisfies ``<relation> reference``, seen but does not).

    Same predicate the grasp path uses, so the pre-plan prompt and execution agree on which
    apple the task means. When the reference wasn't found or either side lacks measured
    bounds nothing is judged — everything stays in the first list, because a qualifier we
    could not evaluate must not silently disqualify the only candidate.
    """
    from jiuwensymbiosis.perception import scene3d

    ref = next((r for r in refs if r.get("object") == reference and scene3d.has_extent(r)), None)
    if ref is None:
        return objs, []
    ok, rejected = [], []
    for obj in objs:
        if not scene3d.has_extent(obj):
            ok.append(obj)
        elif scene3d.relation_holds(obj, ref, relation):
            ok.append(obj)
        else:
            rejected.append(obj)
    return ok, rejected


def _perceive_scene(
    session: Any,
    targets: list[str],
    references: list[str] | None = None,
    grounding: dict[str, dict] | None = None,
) -> dict | None:
    """Pre-plan scene perception (NO LLM): detect the parsed targets AND the references
    they are located by, aggregated into an ``analyze_scene``-shaped summary for LLM②.

    References are scanned too because a reference the planner can SEE is what lets it
    reason about the target it CANNOT: told "the apple in the drawer", a prompt that
    reports only "apple 未见" is scene-blind, while one that also reports "drawer 在
    (0.6,0,0.7)" hands the model something its own commonsense can act on.

    Best-effort: returns ``None`` if the api has no ``analyze_scene`` / no
    ``vision.detection`` capability / nothing at all is detected — the compiler then
    plans scene-blind (backward compatible).
    """
    api = getattr(session, "api", None)
    if api is None or not hasattr(api, "analyze_scene"):
        return None
    if "vision.detection" not in getattr(api, "capabilities", frozenset()):
        return None
    token = getattr(session, "cancel_token", None)
    objects, scanned_t = _scan_for(api, targets, token)
    refs, scanned_r = _scan_for(api, [r for r in (references or []) if r not in targets], token)
    _check_cancel(token)
    # Apply the task's own qualifier ("the apple IN the drawer") before anything is reported.
    # Skipping this is how a scene with two same-label objects gets the wrong one advertised at a
    # concrete coordinate — and the planner then has every reason to go grasp it.
    unqualified: list[dict] = []
    for name in list(grounding or {}):
        same = [obj for obj in objects if obj.get("object") == name]
        quals = qualifiers_for(grounding, name)
        if not same or not quals:
            continue
        # Several qualifiers on one name mean several DIFFERENT objects the task wants
        # ("the box beside the banana" and "the box in the cabinet"). An instance is kept
        # if it satisfies any of them; only one satisfying none is out.
        keep: list[dict] = []
        for g in quals:
            kept, _ = _split_by_qualifier(same, refs, g["reference"], g["relation"])
            keep.extend(obj for obj in kept if obj not in keep)
        rejected = [obj for obj in same if obj not in keep]
        if rejected:
            objects = [obj for obj in objects if obj not in rejected]
            unqualified.append(
                {
                    "object": name,
                    "reference": " / ".join(g["reference"] for g in quals),
                    "relation": " / ".join(g["relation"] for g in quals),
                    "count": len(rejected),
                    "nearest_mm": min(
                        (
                            obj.get("distance_mm")
                            for obj in rejected
                            if isinstance(obj.get("distance_mm"), (int, float))
                        ),
                        default=None,
                    ),
                }
            )
    # The intersection, not the api alone: the judge lives on the Api and the URDF it reads
    # lives on the Env, so either half missing means the body cannot actually answer.
    from jiuwensymbiosis.tools.robot_control_tool import _effective_capabilities

    has_reach = "planning.reachability" in _effective_capabilities(api, getattr(session, "env", None))
    looked_for = [*scanned_t, *scanned_r]
    if not objects and not refs:
        # Nothing found. Still report WHAT WAS LOOKED FOR: "we scanned for apple and drawer and saw
        # neither" tells the planner to search before reaching, whereas returning None tells it
        # nothing happened at all. If the body has a URDF reach model, add its reach envelope as a
        # prior so it can reason "reachable only after moving" instead of planning scene-blind.
        blind: dict[str, Any] = {"count": 0, "objects": []}
        if looked_for:
            blind["missing"] = looked_for
        if unqualified:
            blind["unqualified"] = unqualified
        if has_reach:
            _check_cancel(token)
            try:
                prior = api.describe_reach()
            except RunCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - best-effort
                logger.debug("[fast] describe_reach failed: %s", exc)
                prior = None
            if prior:
                blind["reach_prior"] = prior
        return blind if (looked_for or "reach_prior" in blind) else None
    # Annotate each detected object with the framework reachability capability (URDF IK at the current
    # body pose). Capability-gated: bodies without planning.reachability get no field.
    if has_reach:
        # References get it too: whether the drawer is within reach is exactly what decides
        # "open it from here" vs "drive up to it first".
        for obj in (*objects, *refs):
            _check_cancel(token)
            try:
                verdict = api.check_reachable(obj)
            except RunCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - precheck is best-effort
                logger.debug("[fast] reachability precheck failed: %s", exc)
                continue
            # None means the judge could not decide (no URDF, no IK solution attempted) —
            # OMIT the field rather than writing False. ``bool(None)`` would tell the planner
            # every object is out of reach, which is the framework's "unknown is never false"
            # rule broken on the one field that decides whether to drive up to something.
            if verdict is not None:
                obj["reachable"] = bool(verdict)
    objects.sort(key=lambda obj: obj.get("distance_mm", float("inf")))
    refs.sort(key=lambda obj: obj.get("distance_mm", float("inf")))
    scene: dict[str, Any] = {"count": len(objects), "objects": objects}
    if refs:
        scene["references"] = refs
    if unqualified:
        scene["unqualified"] = unqualified
    # What was LOOKED FOR but not found is as informative as what was: it is the difference
    # between "the apple isn't here" and "nobody ever looked". Only stated when a scan ran.
    seen = {obj.get("object") for obj in (*objects, *refs)}
    missing = [n for n in looked_for if n not in seen]
    if missing:
        scene["missing"] = missing
    return scene


def _blocked_access(scene: Any, grounding: Mapping[str, Mapping[str, str]] | None) -> dict[str, str]:
    """``{thing: what the pre-plan look found in its way}`` — the evidence for check 5.

    Two routes, because a barrier reaches the planner two different ways:

    * **The task named it** — "the box IN the cabinet", and the look found the cabinet but
      not the box. Something is closing it; the box cannot be taken until that is dealt with.
    * **Only the camera knows** — a crate measured sitting ON the box. Nobody mentioned it,
      because the person giving the task neither knew nor cared. This is the common case for
      obstruction, and it is why the check cannot be driven off the task text alone.

    Absence of evidence stays absence: a thing nobody looked for, or a reference nobody
    found, produces no entry. What is returned is only ever "we saw this in the way".
    """
    if not isinstance(scene, dict):
        return {}
    from jiuwensymbiosis.perception import scene3d

    objects = scene.get("objects") or []
    refs = scene.get("references") or []
    missing = set(scene.get("missing") or [])
    seen = {obj.get("object"): obj for obj in (*objects, *refs) if obj.get("object")}
    out: dict[str, str] = {}
    for target in list(grounding or {}):
        for g in qualifiers_for(grounding, target):
            ref = g["reference"]
            if g["relation"] in CONTAINMENT_RELATIONS and target in missing and ref in seen:
                out[target] = str(ref)
                break
    for obj in objects:
        name = obj.get("object")
        if not name or name in out or not scene3d.has_extent(obj):
            continue
        for other in (*objects, *refs):
            if other is obj or not scene3d.has_extent(other) or other.get("object") == name:
                continue
            try:
                on_top = scene3d.relation_holds(obj, other, "under")
            except Exception as exc:  # noqa: BLE001 - a predicate that cannot judge blocks nothing
                logger.debug("[fast] relation_holds(%r under %r) failed: %s", name, other.get("object"), exc)
                continue
            if on_top:
                out[name] = str(other.get("object"))
                break
    return out


def _resolve_fast_special_ops(
    caps: frozenset[str] | set[str],
    api: Any,
    env: Any,
    *,
    enabled: bool = True,
) -> frozenset[str]:
    """Derive the authorized fast-path special ops from session capabilities.

    Which op the capabilities allow comes from ``special_ops_for_capabilities``.
    ``vision.eye_to_hand`` authorizes ``track_grasp`` only, and only with a grasp
    capability. Without that marker, servo plus detection authorizes
    ``track_detect``.

    ``ServoBinding`` needs ``api.get_pose`` plus at least one dispatch sink —
    ``api.servo_to_tip`` OR ``env.servo_to_flange`` (it falls back to the env
    verb). Requiring both would wrongly disable tracking for an adapter that
    only implements the env sink. Binding and the tracking switch are not
    capabilities; this function applies them on top of the capability rule.

    ``enabled`` is the ``RobotAgentConfig.execution.fastagent.tracking.enabled`` switch: when
    False the runner-owned servo ops are withheld regardless of capabilities, so
    the fast path compiles to plain per-op steps only.
    """
    if not enabled:
        return frozenset()
    binding_available = callable(getattr(api, "get_pose", None)) and (
        callable(getattr(api, "servo_to_tip", None)) or callable(getattr(env, "servo_to_flange", None))
    )
    if not binding_available:
        return frozenset()
    return special_ops_for_capabilities(caps)


def run_fast_task(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig,
    *,
    conversation_id: str | None = None,
    cancel_token: CancelToken | None = None,
    outcome: Mapping[str, object] | None = None,
) -> dict:
    """Fast path: plan the task into an action sequence, then run it through the
    SAME agent + rails the slow path uses — no per-step LLM.

    Planning is ``plan_task``: compose registered skills when the library covers the
    task, derive a sequence from the action contracts when it does not. Which tier
    ran is reported back as ``plan_tier``. Both tiers stay available mid-run: if the
    measured state contradicts a step's pre-conditions, the runner re-plans the
    remainder from what the world actually is rather than failing there.

    Fast and stepagent share tool/rail assembly. The fast builder always adds
    the action dispatcher and leaves skill documents to the planner, then drives
    ``ability_manager`` with the precompiled sequence instead of looping the LLM.
    SafetyRail / RecoveryRail apply to discrete actions. Model-feedback modules
    are stepagent-only; tracking owns its internal control checks.

    ``conversation_id`` seeds the trace's run token (its JSON filename + frames
    subdir). The runner initializes the rails and shares one callback context
    across BEFORE_INVOKE and AFTER_INVOKE, even when tracing is disabled.
    The sequence result is available to AFTER_INVOKE on success.
    Token lifetime, optional outcome checks and hardware ownership are the
    same as for run_robot_task.
    """
    config.validate(for_execution=True)
    if config.execution.mode != "fastagent":
        raise ValueError("run_fast_task requires agent.execution.mode=fastagent")
    return cast(dict, _run_task(session, query, config, conversation_id, cancel_token, outcome))


def _run_fast_task(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig,
    conversation_id: str | None,
    cancel_token: CancelToken | None,
    *,
    sequence: _SequenceResult | None = None,
) -> dict:
    # Imported lazily so the slow path never pulls in the realtime stack.
    from jiuwensymbiosis.agent.fast import (
        DEFAULT_REGISTRY,
        RecallPolicy,
        parse_sequence,
        plan_task,
        run_sequence,
    )
    from jiuwensymbiosis.agent.fast.ability_exec import build_ability_executor
    from jiuwensymbiosis.agent.fast.planner import parse_task
    from jiuwensymbiosis.api.world_state import WorldState
    from jiuwensymbiosis.tools.robot_control_tool import _build_action_index, _effective_capabilities

    config.logging.configure()
    spec = config.model_spec
    if spec is None:
        return {"ok": False, "reason": "no_model_spec", "query": query}

    tracking = config.execution.fastagent.tracking
    recall_cfg = config.execution.fastagent.recall
    # planner_only: this index is BOTH the vocabulary the planner is shown and the
    # allow-list ``parse_sequence`` validates against, so narrowing it here is what
    # actually keeps a bring-up tool out of a plan (a prompt instruction would not).
    action_index = _build_action_index(session.api, env=session.env, planner_only=True)
    action_sigs = {name: _action_param_sig(fn) for name, fn in action_index.items()}
    skills_md = DEFAULT_REGISTRY.skills_markdown() if config.modules.skills.enabled else []

    # Tracking is runner-owned. An env may supply servo IO without an API action.
    caps = env_capabilities(session.env)
    special_ops = _resolve_fast_special_ops(
        caps, session.api, session.env, enabled=config.execution.fastagent.tracking.enabled
    )

    # ① LLM① parse the task → structured intent (targets); ② perceive the scene
    # (no LLM, reuses the standing detector) so ③ the compiler (LLM②) plans from
    # perception (far → move first; multiple targets → a loop). Both steps are
    # best-effort: if the parser/detector is unavailable, we fall back to a
    # scene-blind compile (backward compatible).
    _check_cancel(cancel_token)
    try:
        intent = parse_task(
            query,
            api_base=spec.api_base,
            api_key=spec.api_key,
            model_name=spec.model_name,
            temperature=spec.temperature,
            cancel_token=cancel_token,
        )
    except RunCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - parser is best-effort
        logger.warning("[fast] task parse failed (scene-blind compile): %s", exc)
        intent = {"targets": []}
    _check_cancel(cancel_token)
    scene = _perceive_scene(
        session, intent.get("targets") or [], intent.get("references") or [], intent.get("grounding") or {}
    )

    plan_kwargs: dict[str, Any] = {
        "skills_md": skills_md,
        "action_index": action_index,
        # The index, not just its keys: parse_sequence reads each op's ToolMeta off it,
        # and a bare set of names silently no-ops the binding/freshness/state checks.
        "allowed_ops": action_index,
        "special_ops": special_ops,
        "api_base": spec.api_base,
        "api_key": spec.api_key,
        "model_name": spec.model_name,
        "temperature": spec.temperature,
        "api_capabilities": sorted(_effective_capabilities(session.api, session.env)),
        "action_sigs": action_sigs,
        "scene": scene,
        # The task's own spatial qualifiers. parse_sequence rejects a step that could carry
        # one and drops it, so "the apple in the drawer" cannot compile into a call that
        # would grasp whichever apple the detector happens to rank first.
        "grounding": intent.get("grounding") or {},
        # What the look found in the way of what (shut container, crate stacked on top), so a
        # plan that reaches through it is rejected with the barrier named instead of running.
        "blocked_access": _blocked_access(scene, intent.get("grounding") or {}),
        # Makes the compile/re-plan LLM call abandonable. None → unchanged
        # synchronous behaviour for CLI / tests. Kept in plan_kwargs so the initial
        # plan AND every re-plan are cancellable, not just the first one.
        "cancel_token": cancel_token,
        "recall": RecallPolicy(
            enabled=recall_cfg.enabled,
            k=recall_cfg.k,
            min_score=recall_cfg.min_score,
        ),
    }

    def parse_plan(sequence: list, measured: WorldState, inputs: dict[str, Any]) -> list:
        """Reparse against the same observations this particular plan was built with."""
        return parse_sequence(
            sequence,
            allowed_ops=action_index,
            special_ops=special_ops,
            initial_state=measured.tokens or None,
            grounding=inputs["grounding"],
            blocked_access=inputs["blocked_access"],
        )

    _check_cancel(cancel_token)
    world = WorldState.snapshot(session)
    _check_cancel(cancel_token)
    try:
        planned = plan_task(
            query,
            world_block=world.as_prompt_block(),
            world_tokens=sorted(world.tokens) or None,
            **plan_kwargs,
        )
    except RuntimeError as exc:
        _check_cancel(cancel_token)
        logger.error("[fast] planning failed: %s", exc)
        return {"ok": False, "reason": f"compile_failed: {exc}", "query": query}

    _check_cancel(cancel_token)
    raw = planned.sequence
    steps = parse_plan(raw, world, plan_kwargs)
    logger.info("[fast] %s-tier plan → %d steps", planned.tier, len(steps))
    logger.debug("[fast] task=%r", query)

    def replan(measured: WorldState, why: str) -> list | None:
        """Re-plan the remainder from what the world actually is, both tiers again.

        The interruption reason goes into the task text so the planner works around
        what went wrong instead of re-deriving the sequence that just stopped fitting.
        Recall still scores the original ``query``. The note is not part of that text.

        The SCENE is re-perceived here, not reused. ``check_reachable`` answers "from where
        the body is standing NOW", and the commonest trigger for a re-plan is that the body
        moved — so reusing the pre-run annotations would hand the planner reachability
        computed at a base pose that no longer exists, exactly when it has changed. The same
        goes for ``blocked_access``: whether something is still in the way is a fact about
        the present. One extra detection pass is the price; a plan built on a stale scene is
        the alternative.
        """
        _check_cancel(cancel_token)
        fresh_kwargs = dict(plan_kwargs)
        try:
            scene_now = _perceive_scene(
                session,
                intent.get("targets") or [],
                intent.get("references") or [],
                intent.get("grounding") or {},
            )
        except RunCancelled:
            raise
        except Exception as exc:  # a failed look must not sink the re-plan
            logger.warning("[fast] re-perception failed, re-planning on the pre-run scene: %s", exc)
        else:
            fresh_kwargs["scene"] = scene_now
            fresh_kwargs["blocked_access"] = _blocked_access(scene_now, intent.get("grounding") or {})
        _check_cancel(cancel_token)
        again = plan_task(
            f"{query}\n\n（执行中断：{why}。请依据【当前状态】重新规划剩余动作。）",
            world_block=measured.as_prompt_block(),
            world_tokens=sorted(measured.tokens) or None,
            recall_query=query,
            **fresh_kwargs,
        )
        logger.info("[fast] re-planned at %s-tier → %d steps", again.tier, len(again.sequence))
        return parse_plan(again.sequence, measured, fresh_kwargs)

    # The trace filename and frames directory derive from this conversation ID.
    conv_id = conversation_id or f"task-{uuid.uuid4().hex[:8]}"

    # Build the agent (same rails as agent mode) and run the sequence through its
    # ability_manager so every op passes the rail stack — no LLM in the loop.
    agent = _build_fast_agent(session, config)

    # Reuse the loop across callbacks and tools. The sequence itself stays
    # synchronous so adapters can keep using the calling thread.
    with asyncio.Runner() as runner, _finish_with(runner, agent.close):
        runner.run(agent.ensure_initialized())
        task_session = create_agent_session(
            session_id=agent.conversations.session_id(conv_id), card=agent.react_agent.card
        )
        runner.run(task_session.pre_run())
        with _finish_with(runner, task_session.post_run):
            ctx = AgentCallbackContext(
                agent=agent.react_agent,
                session=task_session,
                inputs=InvokeInputs(query=query, conversation_id=conv_id),
            )
            _check_cancel(cancel_token)
            with _finish_with(runner, ctx.fire, AgentCallbackEvent.AFTER_INVOKE):
                runner.run(cancellable_await(lambda: ctx.fire(AgentCallbackEvent.BEFORE_INVOKE), cancel_token))
                executor = build_ability_executor(agent, session=task_session, runner=runner)
                result = run_sequence(
                    session,
                    steps,
                    config=tracking,
                    executor=executor,
                    replan=replan,
                    max_replans=config.execution.fastagent.max_replans,
                    recovery_enabled=config.modules.recovery.enabled,
                )
                if sequence is not None and isinstance(result.get("ok"), bool):
                    sequence.ok = result["ok"]
                ctx.inputs.result = result
    _check_cancel(cancel_token)
    result["sequence"] = raw
    # How the sequence was planned — a successful "action"-tier run is a candidate
    # for distillation into a new skill, and there is no other way to tell.
    result["plan_tier"] = planned.tier
    if planned.skills:
        result["plan_skills"] = list(planned.skills)
    if planned.reason:
        result["plan_reason"] = planned.reason
    return result

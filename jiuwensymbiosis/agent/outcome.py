# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Read immutable task evidence while its original session still owns the device."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass, replace
from threading import Thread
from time import monotonic
from typing import Any, TypeVar, cast

from jiuwensymbiosis.agent.session import CancelToken, RobotSession, RunCancelled
from jiuwensymbiosis.agent.truth_evidence import (
    EntityFact,
    EvidenceUnavailable,
    SceneBinding,
    TruthQuery,
    capture_scene,
    read_entities,
)
from jiuwensymbiosis.api.outcome_result import (
    Check,
    Status,
    TaskOutcome,
    check_center,
    expected_checks,
    finite_number,
    min_height_met,
    nonempty_text,
)
from jiuwensymbiosis.api.outcome_spec import EntitySpec, OutcomeSpec, env_preflight_error
from jiuwensymbiosis.api.state import EXCLUDES, PAYLOAD_TOKENS, ruled_out_by, scoped_payload
from jiuwensymbiosis.contracts import TRUTH_EXPIRED_SNAPSHOT, TRUTH_UNKNOWN_ENTITY
from jiuwensymbiosis.env.final_state import Environment, FinalState, FinalStateProvider, StateSample, TruthReader

DEFAULT_READ_TIMEOUT_S = 2.0
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class RunEvidence:
    run_id: str
    environment: Environment
    scene: SceneBinding | None
    effectors: frozenset[str] | None = None


@dataclass(frozen=True, slots=True)
class FinalEvidence:
    run: RunEvidence
    state: FinalState
    entities: tuple[EntityFact, ...]
    codes: tuple[str, ...] = ()


class _Budget:
    """One deadline across all channels and pages. A timeout never cancels the task."""

    def __init__(self, session: RobotSession, token: CancelToken | None) -> None:
        self.session = session
        self.token = token or session.cancel_token
        self.deadline = monotonic() + DEFAULT_READ_TIMEOUT_S

    def check(self) -> float:
        if self.token is not None:
            self.token.raise_if_set()
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise EvidenceUnavailable("read_timeout")
        return remaining

    def read(self, fn: Callable[[], _T]) -> _T:
        self.check()
        if self.token is not None and self.token.pending_work:
            raise EvidenceUnavailable("pending_work")
        try:
            finish = self.session.register_evidence_read()
        except RuntimeError as exc:
            raise EvidenceUnavailable("pending_work") from exc

        result: Future[_T] = Future()

        def worker() -> None:
            try:
                self.check()
                result.set_result(fn())
            except BaseException as exc:
                result.set_exception(exc)
            finally:
                finish()

        try:
            thread = Thread(target=copy_context().run, args=(worker,), name="evidence-read", daemon=True)
            thread.start()
        except BaseException:
            finish()
            raise
        while thread.is_alive():
            thread.join(min(0.02, self.check()))
        try:
            value = result.result()
        except TimeoutError as exc:
            raise EvidenceUnavailable("read_timeout") from exc
        except (ValueError, RuntimeError) as exc:
            # The simulator transports these two stable protocol codes verbatim.
            if str(exc) in (TRUTH_UNKNOWN_ENTITY, TRUTH_EXPIRED_SNAPSHOT):
                raise EvidenceUnavailable(str(exc)) from exc
            raise EvidenceUnavailable("read_failed") from exc
        except (RunCancelled, EvidenceUnavailable):
            raise
        except Exception as exc:
            raise EvidenceUnavailable("read_failed") from exc
        self.check()
        return value


def _truth_query(session: RobotSession, spec: OutcomeSpec, budget: _Budget) -> TruthQuery:
    env = session.env
    error = env_preflight_error(spec, environment=session.environment, env=env)
    if error:
        raise EvidenceUnavailable(error)
    reader = cast(TruthReader, env)
    return lambda operation, params: budget.read(lambda: reader.query_truth(operation, params))


def bind_scene(session: RobotSession, spec: OutcomeSpec, token: CancelToken | None) -> SceneBinding | None:
    """Check the connected scene before planning. Never carry its snapshot into final reads."""
    budget = _Budget(session, token)
    budget.check()
    try:
        query = _truth_query(session, spec, budget)
        if not spec.entities:
            return None
        scene = capture_scene(query)
    except (RunCancelled, EvidenceUnavailable):
        raise
    except Exception as exc:
        raise EvidenceUnavailable("read_failed") from exc
    budget.check()
    return scene


def _valid(sample: StateSample, tokens: frozenset[str], effector: str | None, sampled_after: float, now: float) -> bool:
    if not isinstance(sample, StateSample) or not isinstance(sample.token, str) or sample.token not in tokens:
        return False
    if sample.source not in ("device_observation", "action_feedback") or not nonempty_text(sample.basis):
        return False
    if sample.effector is not None and not nonempty_text(sample.effector):
        return False
    if sample.value is not None and not isinstance(sample.value, bool):
        return False
    if not all(map(finite_number, (sampled_after, sample.sampled_at, sample.valid_until))):
        return False
    if not sampled_after < sample.sampled_at <= now <= sample.valid_until:
        return False
    if sample.token in PAYLOAD_TOKENS:
        return effector is None or sample.effector == effector
    return sample.effector is None


def _read_state(
    provider: FinalStateProvider, requested: frozenset[str], effector: str | None, deadline: float, sampled_after: float
) -> FinalState:
    """Accept only the requested observations and declared supporting exclusions, at read time."""
    declared = provider.final_state_tokens
    if not requested <= declared:
        return FinalState()
    supporting = (token for token, excluded in EXCLUDES.items() if not excluded.isdisjoint(requested))
    tokens = requested.union(supporting) & declared
    observed = provider.read_final_state(tokens, effector=effector, deadline=deadline, sampled_after=sampled_after)
    now = monotonic()
    if not isinstance(observed, FinalState) or not isinstance(observed.samples, tuple):
        raise EvidenceUnavailable("invalid_state")
    samples = tuple(s for s in observed.samples if _valid(s, tokens, effector, sampled_after, now))
    return FinalState(samples, observed.effectors)


def collect_evidence(
    session: RobotSession, spec: OutcomeSpec, run: RunEvidence, token: CancelToken | None, *, sampled_after: float
) -> FinalEvidence:
    """Called only after successful execution. A failed attempt alone does not establish task failure."""
    budget = _Budget(session, token)
    requested = frozenset((*spec.requires, *spec.forbids))
    facts: list[EntityFact] = []
    codes: list[str] = []
    state = FinalState()
    try:
        budget.check()
        if requested:
            provider = cast(FinalStateProvider, session.env)
            try:
                state = budget.read(
                    lambda: _read_state(provider, requested, spec.effector, budget.deadline, sampled_after)
                )
            except EvidenceUnavailable as exc:
                if exc.code not in ("read_failed", "invalid_state"):
                    raise
                codes.append(exc.code)
        if spec.entities:
            if run.scene is None or run.environment != session.environment:
                raise EvidenceUnavailable("missing_scene_binding")
            facts = read_entities(_truth_query(session, spec, budget), run.scene, spec.entities)
            codes.extend(f.code for f in facts if f.code)
        budget.check()
    except RunCancelled:
        raise
    except Exception as exc:
        code = exc.code if isinstance(exc, EvidenceUnavailable) else "read_failed"
        codes.append(code)
        for index in range(len(facts), len(spec.entities)):
            facts.append(EntityFact(index, spec.entities[index].entity_id, None, None, None, None, None, code))
    # Earlier observations may have expired during pagination. Never stamp them anew.
    now = monotonic()
    valid = tuple(s for s in state.samples if s.sampled_at <= now <= s.valid_until)
    if requested and not valid and not codes:
        codes.append("missing_state")
    if budget.token is not None:
        budget.token.raise_if_set()
    return FinalEvidence(run, FinalState(valid, state.effectors), tuple(facts), tuple(dict.fromkeys(codes)))


@dataclass(frozen=True, slots=True)
class ExecutionFacts:
    execution_ok: bool | None
    sequence_ok: bool | None


def _latest(samples: list[StateSample]) -> StateSample | None:
    """Resolve only comparable measurements of one proposition in one scope."""
    if not samples:
        return None
    newest = max(samples, key=lambda sample: sample.sampled_at)
    simultaneous = [sample for sample in samples if sample.sampled_at == newest.sampled_at]
    values = {s.value for s in simultaneous if s.value is not None}
    if len(values) > 1:
        raise EvidenceUnavailable("conflicting_evidence")
    return next((s for s in simultaneous if s.value is not None), newest)


def _state_sample(
    state: FinalState, token: str, effector: str | None, declared: frozenset[str] | None
) -> StateSample | None:
    """Use only measurements and same-scope exclusions. Absence never implies false."""
    roster = declared
    if token in PAYLOAD_TOKENS and state.effectors is not None:
        names = state.effectors
        if not isinstance(names, tuple) or not all(map(nonempty_text, names)):
            raise EvidenceUnavailable("conflicting_evidence")
        roster = frozenset(names)
        if len(roster) != len(names) or (declared is not None and roster != declared):
            raise EvidenceUnavailable("conflicting_evidence")
    candidates: dict[str | None, list[StateSample]] = {}
    for sample in state.samples:
        scope = sample.effector
        if (effector is not None or token not in PAYLOAD_TOKENS) and scope != effector:
            continue
        if scope is not None and roster is not None and scope not in roster:
            raise EvidenceUnavailable("conflicting_evidence")
        if sample.token != token:
            (target,) = scoped_payload((token,), scope)
            if sample.value is not True or target not in ruled_out_by(scoped_payload((sample.token,), scope)):
                continue
            sample = replace(sample, token=token, value=False)
        candidates.setdefault(scope, []).append(sample)

    direct = _latest(candidates.pop(None, []))
    if effector is not None:
        return _latest(candidates.get(effector, []))
    if token not in PAYLOAD_TOKENS:
        return direct

    hands = {name: _latest(group) for name, group in candidates.items()}
    measured = [s for s in hands.values() if s is not None and s.value is not None]
    complete = roster is not None and len(measured) == len(roster) > 0
    # One held payload establishes global holding and disproves all-clear.
    # Stowage requires a global verdict or agreement across the entire body.
    if token == "payload.held":
        decisive = [s for s in measured if s.value]
        if direct is not None and direct.value is False and not complete:
            direct = None
    elif token == "payload.clear":
        decisive = [s for s in measured if not s.value]
        if direct is not None and direct.value is True and not complete:
            direct = None
    else:
        decisive = []
    if decisive:
        aggregate = max(decisive, key=lambda s: s.sampled_at)
    elif complete and len({s.value for s in measured}) == 1:
        # The oldest constituent limits the freshness of a body-wide conclusion.
        aggregate = replace(min(measured, key=lambda s: s.sampled_at), effector=None)
    else:
        return direct
    if direct is None:
        return aggregate
    if token == "payload.clear" and direct.value is True and decisive:
        # Even a newer unscoped flag cannot certify every hand is empty.
        if direct.sampled_at >= aggregate.sampled_at:
            raise EvidenceUnavailable("conflicting_evidence")
    return _latest([direct, aggregate])


_MISSING_REASONS = {
    "invalid_target": "缺少物体位置验收所需的目标参数",
    "missing_run_result": "缺少本次动作序列的执行结果",
    "missing_state": "缺少有效的终态测量",
    "conflicting_evidence": "终态测量相互矛盾",
    "missing_center": "缺少物体在世界坐标系中的中心位置",
    "ambiguous_entity": "场景中有多个同名物体，无法确认目标",
    "incomplete_pagination": "场景物体列表不完整",
    TRUTH_EXPIRED_SNAPSHOT: "场景快照已过期或场景已重置",
    "snapshot_mismatch": "物体数据来自不同场景快照",
    "stale_snapshot": "终态快照复用了任务前快照或采样时序倒退",
    "scene_changed": "任务期间场景已切换或重置",
    "read_timeout": "读取终态证据超时",
    "pending_work": "设备操作尚未结束，未读取终态",
    "unfinished_change": "状态变更尚未完成，终态未知",
    "not_executed": "执行未确认完成，未读取终态",
}


def _missing(check: Check, code: str) -> None:
    check["code"] = code
    check["reason"] = _MISSING_REASONS.get(code, "无法获取有效的终态证据")


def _verdict(check: Check, actual: object, passed: bool, code: str, reason: str) -> None:
    check["actual"] = actual
    if passed:
        check["status"] = "passed"
        check.pop("code", None)
        check.pop("reason", None)
    else:
        check["status"] = "failed"
        check["code"] = code
        check["reason"] = reason


def _state_check(check: Check, token: str, evidence: FinalEvidence) -> None:
    try:
        sample = _state_sample(evidence.state, token, check.get("effector"), evidence.run.effectors)
    except EvidenceUnavailable as exc:
        _missing(check, exc.code)
        return
    if sample is None or sample.value is None:
        code = next(
            (
                c
                for c in evidence.codes
                if c in ("pending_work", "not_executed", "read_timeout", "read_failed", "unfinished_change")
            ),
            "missing_state",
        )
        _missing(check, code)
        return
    check["source"] = sample.source
    check["sampled_at"] = sample.sampled_at
    if sample.effector is not None:
        check["effector"] = sample.effector
    if check["expected"]:
        reason = {
            "body.home": "结束时机器人未归位",
            "payload.held": "结束时夹爪为空",
            "payload.clear": "结束时执行器未清空",
            "payload.stowed": "结束时物体未处于安全携带姿态",
        }[token]
        _verdict(check, sample.value, sample.value, "condition_unmet", reason)
    else:
        _verdict(check, sample.value, not sample.value, "forbidden_state", f"检测到禁止状态 {token}")


def _entity_check(check: Check, item: EntitySpec, fact: EntityFact | None, evidence: FinalEvidence) -> None:
    if fact is None:
        _missing(check, evidence.codes[0] if evidence.codes else "missing_entity")
        return
    scene = evidence.run.scene
    if scene is not None:
        check["scene_instance_id"] = scene.scene_instance_id
        check["reset_generation"] = scene.reset_generation
    if fact.entity_id is not None:
        check["entity_id"] = fact.entity_id
    if fact.snapshot_id is not None:
        check["snapshot_id"] = fact.snapshot_id
    if fact.step is not None:
        check["step"] = fact.step
    if fact.captured_at is not None:
        check["sampled_at"] = fact.captured_at
    name = item.name or item.entity_id
    if fact.exists is None:
        _missing(check, fact.code or "missing_entity")
    elif check["check"].endswith(".exists"):
        reason = f"未找到{name}" if item.exists else f"{name}仍在场景中"
        _verdict(check, fact.exists, fact.exists is item.exists, "existence_mismatch", reason)
    elif not fact.exists or fact.center_mm is None or not all(map(finite_number, fact.center_mm)):
        _missing(check, fact.code or "missing_center")
    elif check["check"].endswith(".min_height_mm"):
        z, minimum = fact.center_mm[2], item.min_height_mm
        if minimum is None:
            _missing(check, "invalid_target")
            return
        _verdict(
            check,
            z,
            min_height_met(z, minimum),
            "below_min_height",
            f"{name}中心高度 {z:g} mm，目标至少 {minimum:g} mm",
        )
    else:
        if item.center_mm is None or item.tolerance_mm is None:
            _missing(check, "invalid_target")
            return
        passed, distance = check_center(fact.center_mm, item.center_mm, item.tolerance_mm)
        _verdict(
            check,
            list(fact.center_mm),
            passed,
            "outside_tolerance",
            f"{name}中心偏差 {distance:g} mm，允许偏差 {item.tolerance_mm:g} mm",
        )


def evaluate(spec: OutcomeSpec, execution: ExecutionFacts, evidence: FinalEvidence) -> TaskOutcome:
    """Evaluate frozen facts without consulting a clock, model or device."""
    checks = expected_checks(spec)
    entities = {f"entities[{fact.index}]": fact for fact in evidence.entities}
    targets = {f"entities[{i}]": item for i, item in enumerate(spec.entities)}
    for check in checks:
        group, _, token = check["check"].partition(".")
        if group == "sequence_ok":
            if execution.sequence_ok is None:
                _missing(check, "missing_run_result")
            else:
                _verdict(check, execution.sequence_ok, execution.sequence_ok, "sequence_failed", "动作序列未完成")
        elif group in targets:
            _entity_check(check, targets[group], entities.get(group), evidence)
        else:
            _state_check(check, token, evidence)

    status: Status
    if execution.execution_ok is False or any(c["status"] == "failed" for c in checks):
        status = "failed"
    elif (
        execution.execution_ok is not True
        or not (spec.requires or spec.forbids or spec.entities)
        or any(c["status"] != "passed" for c in checks)
    ):
        status = "insufficient_evidence"
    else:
        status = "passed"
    return TaskOutcome(
        run_id=evidence.run.run_id,
        environment=evidence.run.environment,
        execution_ok=execution.execution_ok,
        status=status,
        task_success=status == "passed",
        checks=checks,
    )


_EXECUTION_FIELDS = ("ok", "steps_done", "steps", "result_type", "output", "reason", "error", "error_code")


def attach_outcome(raw: object, task_outcome: TaskOutcome) -> dict[str, Any]:
    """Preserve foreign results verbatim and never trust a caller-supplied outcome."""
    if isinstance(raw, dict) and "outcome" not in raw:
        return {**raw, "outcome": task_outcome}
    result: dict[str, Any] = {"raw_result": raw, "outcome": task_outcome}
    missing = object()
    for field in _EXECUTION_FIELDS:
        value = raw.get(field, missing) if isinstance(raw, Mapping) else getattr(raw, field, missing)
        if value is not missing:
            result[field] = value
    return result

# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Read immutable task evidence while its original session still owns the device."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass, replace
from threading import Thread
from time import monotonic
from typing import Any, TypeGuard, TypeVar, cast

from jiuwensymbiosis.agent.session import CancelToken, RobotSession, RunCancelled
from jiuwensymbiosis.api.outcome_result import Check, Status, TaskOutcome, expected_checks
from jiuwensymbiosis.api.outcome_spec import EntitySpec, OutcomeSpec, env_preflight_error
from jiuwensymbiosis.api.outcome_spec import load_outcome as load_outcome
from jiuwensymbiosis.api.outcome_spec import parse_outcome as parse_outcome
from jiuwensymbiosis.api.receipt_log import Receipt
from jiuwensymbiosis.api.state import EXCLUDES, PAYLOAD_TOKENS, ruled_out_by, scoped_payload
from jiuwensymbiosis.contracts import SimulationSnapshotResult
from jiuwensymbiosis.env.final_state import Environment, FinalState, StateSample, TruthReader
from jiuwensymbiosis.simulators.truth_protocol import (
    TRUTH_EXPIRED_SNAPSHOT,
    TRUTH_LENGTH_UNIT,
    TRUTH_SOURCE,
    TRUTH_UNKNOWN_ENTITY,
    TRUTH_WORLD_FRAME,
)

DEFAULT_READ_TIMEOUT_S = 2.0
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class SceneBinding:
    scene_instance_id: str
    reset_generation: int


@dataclass(frozen=True, slots=True)
class EntityFact:
    index: int
    entity_id: str | None
    exists: bool | None
    center_mm: tuple[float, float, float] | None
    snapshot_id: str | None
    step: int | None
    captured_at: float | None
    code: str | None = None


@dataclass(frozen=True, slots=True)
class RunEvidence:
    run_id: str
    environment: Environment
    scene: SceneBinding | None
    receipts: tuple[Receipt, ...]
    started_at: float
    reusable_samples: tuple[StateSample, ...] = ()


@dataclass(frozen=True, slots=True)
class FinalEvidence:
    run: RunEvidence
    state: FinalState
    entities: tuple[EntityFact, ...]
    codes: tuple[str, ...] = ()


class EvidenceUnavailable(Exception):
    """A stable reason for missing evidence, independent of driver error text."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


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


def _reader(session: RobotSession, spec: OutcomeSpec) -> TruthReader:
    env = session.env
    error = env_preflight_error(spec, environment=session.environment, env=env)
    if error:
        raise EvidenceUnavailable(error)
    return cast(TruthReader, env)


def _finite(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _counter(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _binding(data: SimulationSnapshotResult) -> SceneBinding:
    """A third-party truth reader must still satisfy the snapshot contract at runtime."""
    if data.get("source") != TRUTH_SOURCE or data.get("frame") != TRUTH_WORLD_FRAME:
        raise EvidenceUnavailable("invalid_snapshot")
    units = data.get("units")
    if not isinstance(units, dict) or units.get("length") != TRUTH_LENGTH_UNIT:
        raise EvidenceUnavailable("invalid_snapshot")
    if not _identifier(data.get("scene_instance_id")) or not _identifier(data.get("snapshot_id")):
        raise EvidenceUnavailable("invalid_snapshot")
    if not _counter(data.get("reset_generation")) or not _counter(data.get("step")):
        raise EvidenceUnavailable("invalid_snapshot")
    if not _finite(data.get("captured_at")) or data["captured_at"] < 0:
        raise EvidenceUnavailable("invalid_snapshot")
    return SceneBinding(data["scene_instance_id"], data["reset_generation"])


def bind_scene(session: RobotSession, spec: OutcomeSpec, token: CancelToken | None) -> SceneBinding | None:
    """Check the connected scene before planning. Never carry its snapshot into final reads."""
    budget = _Budget(session, token)
    budget.check()
    try:
        reader = _reader(session, spec)
        if not spec.entities:
            return None
        scene = _binding(budget.read(lambda: reader.query_truth("list_entities", {"limit": 1})))
    except (RunCancelled, EvidenceUnavailable):
        raise
    except Exception as exc:
        raise EvidenceUnavailable("read_failed") from exc
    budget.check()
    return scene


def _center(entity: dict[str, Any]) -> tuple[float, float, float] | None:
    coords = entity.get("center_m")
    if isinstance(coords, (list, tuple)) and len(coords) == 3 and all(map(_finite, coords)):
        x, y, z = (v * 1000.0 for v in coords)
        if all(map(math.isfinite, (x, y, z))):
            return x, y, z
    return None


class _Snapshot:
    """Pin the first successful final query. Never restart pagination on another frame."""

    def __init__(self, reader: TruthReader, scene: SceneBinding, budget: _Budget) -> None:
        self.reader = reader
        self.scene = scene
        self.budget = budget
        self.snapshot_id: str | None = None
        self.step: int | None = None
        self.captured_at: float | None = None
        self.names: dict[str, str] | None = None
        self.details: dict[str, dict[str, Any] | None] = {}

    def query(self, operation: str, **params: Any) -> SimulationSnapshotResult:
        if self.snapshot_id is not None:
            params["snapshot_id"] = self.snapshot_id
        data = self.budget.read(lambda: self.reader.query_truth(operation, params))
        if _binding(data) != self.scene:
            raise EvidenceUnavailable("scene_changed")
        frame = data["snapshot_id"], data["step"], data["captured_at"]
        if self.snapshot_id is not None and frame != (self.snapshot_id, self.step, self.captured_at):
            raise EvidenceUnavailable("snapshot_mismatch")
        self.snapshot_id, self.step, self.captured_at = frame
        return data

    def inventory(self) -> dict[str, str]:
        if self.names is not None:
            return self.names
        names: dict[str, str] = {}
        total = None
        while True:
            page = self.query("list_entities", offset=len(names), limit=50)
            rows, count = page.get("entities"), page.get("total")
            if not _counter(count) or not isinstance(rows, list):
                raise EvidenceUnavailable("incomplete_pagination")
            if total is not None and total != count:
                raise EvidenceUnavailable("incomplete_pagination")
            total = count
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or not _identifier(row.get("entity_id"))
                    or not isinstance(row.get("name"), str)
                ):
                    raise EvidenceUnavailable("incomplete_pagination")
                if row["entity_id"] in names:
                    raise EvidenceUnavailable("incomplete_pagination")
                names[row["entity_id"]] = row["name"]
            offset = page.get("next_offset")
            if offset is None and len(names) == total:
                self.names = names
                return names
            if not rows or not _counter(offset):
                raise EvidenceUnavailable("incomplete_pagination")
            if offset != len(names) or offset >= total:
                raise EvidenceUnavailable("incomplete_pagination")

    def detail(self, key: str) -> dict[str, Any] | None:
        if key not in self.details:
            try:
                entity = self.query("entity_state", entity_id=key, frame=TRUTH_WORLD_FRAME).get("entity")
            except EvidenceUnavailable as exc:
                if exc.code != TRUTH_UNKNOWN_ENTITY:
                    raise
                entity = None
            else:
                if (
                    not isinstance(entity, dict)
                    or entity.get("entity_id") != key
                    or entity.get("frame", TRUTH_WORLD_FRAME) != TRUTH_WORLD_FRAME
                ):
                    raise EvidenceUnavailable("invalid_entity")
            self.details[key] = entity
        return self.details[key]

    def fact(self, index: int, item: EntitySpec, *, summary_only: bool = False) -> EntityFact:
        key = item.entity_id
        geometry = item.min_height_mm is not None or item.center_mm is not None
        code = None
        exists: bool | None = None
        center = None
        if key is None:
            matches = [k for k, name in self.inventory().items() if name == item.name]
            if len(matches) > 1:
                code = "ambiguous_entity"
            elif not matches:
                exists = False
            else:
                key = matches[0]
        if key is not None:
            if self.names is None and self.detail(key) is None:
                self.inventory()  # An unbound unknown_entity_id is never proof of absence.
            exists = self.names is None or key in self.names
            if exists and geometry and not summary_only:
                center = _center(self.detail(key) or {})
                if center is None:
                    code = "missing_center"
        return EntityFact(index, key, exists, center, self.snapshot_id, self.step, self.captured_at, code)


def _sampled_after(run: RunEvidence, effector: str | None) -> float:
    """A measurement must follow the run start and every change affecting its scope."""
    after = run.started_at
    for receipt in run.receipts:
        if not receipt.invalidates_state:
            continue
        scope = receipt.affected_effector
        if scope is not None and effector is not None and scope != effector:
            continue
        end = receipt.completed_at
        if end is None or not _finite(end):
            return math.inf
        after = max(after, end)
    return after


def _valid(sample: StateSample, tokens: frozenset[str], effector: str | None, run: RunEvidence, now: float) -> bool:
    if not isinstance(sample, StateSample) or sample.token not in tokens:
        return False
    if sample.source not in ("device_observation", "action_feedback") or not _identifier(sample.basis):
        return False
    if sample.effector is not None and not _identifier(sample.effector):
        return False
    if sample.value is not None and not isinstance(sample.value, bool):
        return False
    if not all(map(_finite, (run.started_at, sample.sampled_at, sample.valid_until))):
        return False
    if not sample.sampled_at <= now <= sample.valid_until:
        return False
    if sample.token in PAYLOAD_TOKENS:
        if effector is not None and sample.effector != effector:
            return False
    elif sample.effector is not None:
        return False
    return sample.sampled_at > _sampled_after(run, sample.effector)


def _covered(token: str, sample: StateSample, effector: str | None) -> bool:
    """Can this measurement supply evidence without another read of the same state?"""
    if sample.value is None:
        return False
    if effector is None and token in PAYLOAD_TOKENS:
        # Without a complete inventory only a positive hold is conclusive globally.
        return token == sample.token == "payload.held" and sample.value
    return token == sample.token or (sample.value and token in EXCLUDES.get(sample.token, ()))


def _tokens(required: frozenset[str]) -> frozenset[str]:
    return required.union(token for token, excluded in EXCLUDES.items() if not excluded.isdisjoint(required))


def _entities(session: RobotSession, spec: OutcomeSpec, run: RunEvidence, budget: _Budget) -> list[EntityFact]:
    if run.scene is None or run.environment != session.environment:
        raise EvidenceUnavailable("missing_scene_binding")
    snapshot = _Snapshot(_reader(session, spec), run.scene, budget)
    if any(item.name is not None for item in spec.entities):
        snapshot.inventory()
    facts: list[EntityFact] = []
    failure = None
    for index, item in enumerate(spec.entities):
        if failure is None:
            try:
                facts.append(snapshot.fact(index, item))
                continue
            except EvidenceUnavailable as exc:
                failure = exc.code
        # A broken detail stops all new queries. A complete, verified inventory
        # still establishes existence independently of the missing geometry.
        if snapshot.names is not None:
            summary = snapshot.fact(index, item, summary_only=True)
            facts.append(replace(summary, code=summary.code or failure))
        else:
            facts.append(EntityFact(index, item.entity_id, None, None, None, None, None, failure))
    return facts


def collect_evidence(
    session: RobotSession, spec: OutcomeSpec, run: RunEvidence, token: CancelToken | None
) -> FinalEvidence:
    """Called only after successful execution. A failed attempt alone does not establish task failure."""
    budget = _Budget(session, token)
    requested = frozenset((*spec.requires, *spec.forbids))
    tokens = _tokens(requested)
    facts: list[EntityFact] = []
    codes: list[str] = []
    samples: tuple[StateSample, ...] = ()
    state = FinalState()
    try:
        budget.check()
        if any(r.invalidates_state and not _finite(r.completed_at) for r in run.receipts):
            raise EvidenceUnavailable("unfinished_change")
        now = monotonic()
        samples = tuple(s for s in run.reusable_samples if _valid(s, tokens, spec.effector, run, now))
        missing = frozenset(t for t in requested if not any(_covered(t, s, spec.effector) for s in samples))
        if missing:

            def read_state() -> FinalState:
                # Exclusions are optional supporting evidence. A reader only
                # accepts measurements it declared during admission.
                declared = session.env.final_state_tokens
                if not missing <= declared:
                    return FinalState()
                return session.env.read_final_state(
                    _tokens(missing) & declared,
                    effector=spec.effector,
                    deadline=budget.deadline,
                    sampled_after=_sampled_after(run, spec.effector),
                )

            try:
                observed = budget.read(read_state)
                if not isinstance(observed, FinalState) or not isinstance(observed.samples, tuple):
                    raise EvidenceUnavailable("invalid_state")
                state = observed
            except EvidenceUnavailable as exc:
                if exc.code not in ("read_failed", "invalid_state"):
                    raise
                codes.append(exc.code)
        if spec.entities:
            facts = _entities(session, spec, run, budget)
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
    valid = tuple(s for s in (*samples, *state.samples) if _valid(s, tokens, spec.effector, run, now))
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


def _state_sample(state: FinalState, token: str, effector: str | None) -> StateSample | None:
    """Use only measurements and same-scope exclusions. Absence never implies false."""
    candidates: dict[str | None, list[StateSample]] = {}
    for sample in state.samples:
        scope = sample.effector
        if (effector is not None or token not in PAYLOAD_TOKENS) and scope != effector:
            continue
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
    roster = set(state.effectors or ())
    if state.effectors is not None and not hands.keys() <= roster:
        raise EvidenceUnavailable("conflicting_evidence")
    measured = [s for s in hands.values() if s is not None and s.value is not None]
    complete = bool(roster) and len(measured) == len(roster)
    # One held payload establishes global holding and disproves all-clear.
    # Stowage requires a global verdict or agreement across the entire body.
    if token == "payload.held":
        decisive = [s for s in measured if s.value]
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
        sample = _state_sample(evidence.state, token, check.get("effector"))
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
    elif not fact.exists or fact.center_mm is None or not all(map(_finite, fact.center_mm)):
        _missing(check, fact.code or "missing_center")
    elif check["check"].endswith(".min_height_mm"):
        z, minimum = fact.center_mm[2], item.min_height_mm
        if minimum is None:
            _missing(check, "invalid_target")
            return
        _verdict(check, z, z >= minimum, "below_min_height", f"{name}中心高度 {z:g} mm，目标至少 {minimum:g} mm")
    else:
        if item.center_mm is None or item.tolerance_mm is None:
            _missing(check, "invalid_target")
            return
        distance = math.dist(fact.center_mm, item.center_mm)
        _verdict(
            check,
            list(fact.center_mm),
            distance <= item.tolerance_mm,
            "outside_tolerance",
            f"{name}中心偏差 {distance:g} mm，允许偏差 {item.tolerance_mm:g} mm",
        )


class TaskOutcomeEvaluator:
    """Evaluate a frozen set of facts without consulting a clock, model or device."""

    @staticmethod
    def evaluate(spec: OutcomeSpec, execution: ExecutionFacts, evidence: FinalEvidence) -> TaskOutcome:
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

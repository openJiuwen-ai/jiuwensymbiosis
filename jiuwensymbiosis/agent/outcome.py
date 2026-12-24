# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Read immutable task evidence while its original session still owns the device."""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass, replace
from threading import Thread
from time import monotonic
from typing import Any, TypeVar, cast

from jiuwensymbiosis.agent.session import CancelToken, RobotSession, RunCancelled
from jiuwensymbiosis.api.outcome_spec import EntitySpec, OutcomeSpec, preflight_error
from jiuwensymbiosis.api.receipt_log import Receipt
from jiuwensymbiosis.api.state import EXCLUDES, PAYLOAD_TOKENS
from jiuwensymbiosis.env.base import env_capabilities
from jiuwensymbiosis.env.final_state import Environment, FinalState, StateSample, TruthReader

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
            if str(exc) in ("unknown_entity_id", "snapshot_expired_or_scene_reset"):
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
    error = preflight_error(
        spec,
        environment=session.environment,
        capabilities=env_capabilities(env),
        authorized=env.truth_authorized,
        has_reader=callable(getattr(env, "query_truth", None)),
    )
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


def _binding(data: dict[str, Any]) -> SceneBinding:
    scene, generation = data.get("scene_instance_id"), data.get("reset_generation")
    units = data.get("units")
    step = data.get("step")
    if not (
        data.get("source") == "simulation_ground_truth"
        and data.get("frame") == "world"
        and isinstance(units, dict)
        and units.get("length") == "m"
        and isinstance(scene, str)
        and scene.strip()
        and type(generation) is int
        and generation >= 0
        and _identifier(data.get("snapshot_id"))
        and type(step) is int
        and step >= 0
        and _finite(data.get("captured_at"))
        and data["captured_at"] >= 0
    ):
        raise EvidenceUnavailable("invalid_snapshot")
    return SceneBinding(scene, generation)


def bind_scene(session: RobotSession, spec: OutcomeSpec, token: CancelToken | None) -> SceneBinding | None:
    """Check the connected scene before planning. Never carry its snapshot into final reads."""
    if not spec.entities:
        return None
    budget = _Budget(session, token)
    budget.check()
    try:
        reader = _reader(session, spec)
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

    def query(self, operation: str, **params: Any) -> dict[str, Any]:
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
            if (
                type(count) is not int
                or count < 0
                or (total is not None and total != count)
                or not isinstance(rows, list)
            ):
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
            if not rows or type(offset) is not int or offset != len(names) or offset >= total:
                raise EvidenceUnavailable("incomplete_pagination")

    def detail(self, key: str) -> dict[str, Any] | None:
        if key not in self.details:
            try:
                entity = self.query("entity_state", entity_id=key, frame="world").get("entity")
            except EvidenceUnavailable as exc:
                if exc.code != "unknown_entity_id":
                    raise
                entity = None
            else:
                if (
                    not isinstance(entity, dict)
                    or entity.get("entity_id") != key
                    or entity.get("frame", "world") != "world"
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


def _valid(sample: StateSample, tokens: frozenset[str], effector: str | None, run: RunEvidence, now: float) -> bool:
    if not (
        isinstance(sample, StateSample)
        and sample.token in tokens
        and (sample.effector is None or _identifier(sample.effector))
        and sample.source in ("device_observation", "action_feedback")
        and _identifier(sample.basis)
        and (sample.value is None or type(sample.value) is bool)
        and _finite(run.started_at)
        and _finite(sample.sampled_at)
        and _finite(sample.valid_until)
        and run.started_at < sample.sampled_at <= now <= sample.valid_until
    ):
        return False
    if sample.token in PAYLOAD_TOKENS:
        if effector is not None and sample.effector != effector:
            return False
    elif sample.effector is not None:
        return False
    for receipt in run.receipts:
        if not receipt.invalidates_state:
            continue
        scope = receipt.affected_effector
        if scope is not None and sample.effector is not None and scope != sample.effector:
            continue
        end = receipt.completed_at
        if end is None or not _finite(end) or sample.sampled_at <= end:
            return False
    return True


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
        if any(r.invalidates_state and r.completed_at is None for r in run.receipts):
            raise EvidenceUnavailable("unfinished_change")
        now = monotonic()
        samples = tuple(s for s in run.reusable_samples if _valid(s, tokens, spec.effector, run, now))
        missing = frozenset(t for t in requested if not any(_covered(t, s, spec.effector) for s in samples))
        if missing:
            try:
                observed = budget.read(
                    lambda: session.env.read_final_state(
                        _tokens(missing),
                        effector=spec.effector,
                        deadline=budget.deadline,
                    )
                )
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

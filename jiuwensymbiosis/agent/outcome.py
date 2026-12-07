# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Declarative task-success checks, separate from "the sequence finished".

``run_sequence`` reports whether each action returned ``ok``. That is not the
same fact as "the task succeeded": the gripper may be empty, or a simulated
object may still be on the table. A check spec states the world that must hold
afterwards — required and forbidden self-state tokens, an optional run-level
``ok``, and entity pose or existence when the session provides
``simulation.truth``.

Failures are reported on :class:`OutcomeReport`. They are not exceptions.
A malformed spec is a :class:`ValueError` (the spec never ran).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from jiuwensymbiosis.api.state import UnknownStateToken, validate_tokens
from jiuwensymbiosis.api.world_state import current_tokens
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_FAILED = 2

# The inline ``--mock`` scene: a 40 mm cube on the table (Z = 0). Geometric
# center is 20 mm up. Truth coordinates are metres, matching ``simulation.truth``.
_MOCK_BLOCK_NAME = "block"
_MOCK_BLOCK_CENTER_MM = (0.0, 0.0, 20.0)
_MOCK_BLOCK_SIZE_MM = (40.0, 40.0, 40.0)

_SPEC_KEYS = frozenset({"name", "require_tokens", "forbid_tokens", "sequence_ok", "entity", "checks"})
_ENTITY_KEYS = frozenset({"name", "kind", "exists", "z_min_mm", "z_max_mm", "center_mm", "center", "tolerance_mm"})

_MOCK_TRUTH_API: type | None = None


class _UsageError(Exception):
    """CLI arguments are missing or inconsistent. Exit code 1, not a failed judgment."""


class _Parser(argparse.ArgumentParser):
    """Argument errors raise :class:`_UsageError` instead of exiting the process."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        raise _UsageError(message)


@dataclass
class OutcomeReport:
    """Result of one outcome evaluation.

    ``ok`` is true only when ``failed`` is empty. ``passed`` and ``failed`` are
    short, human-readable reasons.
    """

    ok: bool
    failed: list[str]
    passed: list[str]

    def as_dict(self) -> dict[str, Any]:
        """JSON-able view of the report."""
        return {"ok": self.ok, "failed": list(self.failed), "passed": list(self.passed)}


def evaluate_outcome(session: Any, checks: Any, *, run_result: Any = None) -> OutcomeReport:
    """Judge ``session`` (and an optional run result) against ``checks``.

    Args:
        session: object with ``env`` and ``api``. Missing either one fails the report.
        checks: a spec mapping, a list of specs, or a path :func:`load_checks` accepts.
        run_result: optional mapping from ``run_sequence`` (or a JSON object with ``ok``).
            ``sequence_ok`` defaults to true and is applied only when this is provided.
            With no run result, only the current world (tokens and truth) is judged.

    Returns:
        An :class:`OutcomeReport`. Check failures do not raise.

    Raises:
        ValueError: ``checks`` is not a legal spec. This includes unknown state tokens.
        OSError: ``checks`` is a path that cannot be read.
    """
    specs = load_checks(checks)
    problem = _session_problem(session)
    if problem is not None:
        return OutcomeReport(ok=False, failed=[problem], passed=[])

    passed: list[str] = []
    failed: list[str] = []
    for index, spec in enumerate(specs):
        prefix = _prefix(spec, index, len(specs))
        _eval_tokens(session, spec, prefix, passed, failed)
        _eval_sequence(spec, run_result, prefix, passed, failed)
        for entity in spec["entity"]:
            _eval_entity(session, entity, prefix, passed, failed)
    return OutcomeReport(ok=not failed, failed=failed, passed=passed)


def load_checks(source: Any) -> list[dict[str, Any]]:
    """Load and validate a check spec from a path, mapping, or list of mappings.

    YAML and JSON paths are both accepted (``.json`` is parsed as JSON; anything
    else as YAML, which also accepts JSON). Returns a list of canonical specs.
    A single mapping becomes a one-element list. A document may wrap the spec
    under a ``checks`` key.

    Raises:
        ValueError: the document is not a legal spec.
        OSError: ``source`` is a path that cannot be read.
    """
    if isinstance(source, (str, Path)):
        data = _read_structured(Path(source))
    else:
        data = source
    return [_canonical_spec(item, index=index) for index, item in enumerate(_split_specs(data))]


def build_mock_session(*, with_truth: bool = False) -> Any:
    """In-memory ``MockArmEnv`` + ``MockApi`` session for the outcome CLI and eval.

    When ``with_truth`` is set, the env advertises ``simulation.truth`` and the
    api serves one inline block named ``block`` (center 20 mm above the table).
    A :class:`tests.mocks.mock_scene.MockScene` with the same cube is attached
    so observation and truth describe one object.
    """
    from jiuwensymbiosis.agent.session import RobotSession
    from tests.mocks.mock_api import MockApi

    if not with_truth:
        env = MockArmEnv()
        return RobotSession(env=env, api=MockApi(env), name="outcome-mock")

    from tests.mocks.mock_scene import MockObject, MockScene

    scene = MockScene(
        objects=[
            MockObject(
                name=_MOCK_BLOCK_NAME,
                base_xy_mm=(_MOCK_BLOCK_CENTER_MM[0], _MOCK_BLOCK_CENTER_MM[1]),
                size_mm=_MOCK_BLOCK_SIZE_MM,
                color=(200, 80, 40),
            )
        ]
    )
    env = _MockTruthEnv(scene=scene)
    api = _mock_truth_type()(env, [_mock_block_entity()])
    return RobotSession(env=env, api=api, name="outcome-mock")


def outcome_main(argv: list[str] | None = None) -> int:
    """Console-script entry: ``jiuwensymbiosis-outcome``.

    Exit ``0`` when the spec holds, ``2`` when it does not, ``1`` on usage errors.
    ``--mock`` is required: this entry evaluates an in-memory arm, not a live robot.
    """
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not args.mock:
        print("error: pass --mock to evaluate against an in-memory MockArm session", file=sys.stderr)
        return EXIT_USAGE

    from jiuwensymbiosis.cli import _machine_output

    with _machine_output(args.json) as out:
        try:
            specs = load_checks(args.checks)
            run_result = _load_run_result(args.run_result) if args.run_result else None
            session = build_mock_session(with_truth=_needs_truth(specs))
            report = evaluate_outcome(session, specs, run_result=run_result)
        except (OSError, ValueError, json.JSONDecodeError, yaml.YAMLError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        _emit_report(report, as_json=args.json, out=out)
        return EXIT_OK if report.ok else EXIT_FAILED


class _MockTruthEnv(MockArmEnv):
    """Mock arm whose scene is allowed to answer ``simulation.truth`` queries."""

    capabilities = frozenset(set(MockArmEnv.capabilities) | {"simulation.truth"})


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="jiuwensymbiosis-outcome",
        description=(
            "Judge a declarative task-success spec against an in-memory mock world. "
            f"With entity checks, the mock scene contains one object named {_MOCK_BLOCK_NAME!r} "
            f"whose center is {_MOCK_BLOCK_CENTER_MM} mm."
        ),
    )
    parser.add_argument("--checks", required=True, help="YAML or JSON check spec.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Build a MockArmEnv + MockApi session. Required; entity checks attach simulation.truth.",
    )
    parser.add_argument(
        "--run-result",
        help="JSON file with a run result (at least {ok: bool}). Omit to judge only the current world.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the OutcomeReport as JSON.")
    return parser


def _emit_report(report: OutcomeReport, *, as_json: bool, out: Any) -> None:
    if as_json:
        json.dump(report.as_dict(), out, ensure_ascii=False, indent=2)
        out.write("\n")
        return
    print("PASS" if report.ok else "FAIL", file=out)
    for line in report.passed:
        print(f"  + {line}", file=out)
    for line in report.failed:
        print(f"  - {line}", file=out)


def _load_run_result(path: str) -> Any:
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"run result not found: {file}")
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("run result JSON must be an object")
    return data


def _read_structured(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"checks file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid checks JSON: {exc}") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid checks YAML: {exc}") from exc


def _split_specs(data: Any) -> list[Any]:
    if isinstance(data, dict) and "checks" in data and not (_SPEC_KEYS & (set(data) - {"checks", "name"})):
        inner = data["checks"]
        if isinstance(inner, dict) and "name" in data and "name" not in inner:
            inner = {**inner, "name": data["name"]}
        data = inner
    if isinstance(data, dict):
        items: list[Any] = [data]
    elif isinstance(data, list):
        items = list(data)
    else:
        raise ValueError(f"checks must be a mapping or a list, got {type(data).__name__}")
    if not items:
        raise ValueError("checks list is empty")
    return items


def _canonical_spec(item: Any, *, index: int) -> dict[str, Any]:
    where = f"checks[{index}]" if index else "checks"
    if not isinstance(item, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(item).__name__}")
    unknown = sorted(set(item) - _SPEC_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown field(s) {unknown}")
    name = item.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"{where}.name must be a string")
    owner = name or where
    require = _token_list(item.get("require_tokens"), field="require_tokens", owner=owner)
    forbid = _token_list(item.get("forbid_tokens"), field="forbid_tokens", owner=owner)
    overlap = sorted(set(require) & set(forbid))
    if overlap:
        raise ValueError(f"{where} lists {overlap} in both require_tokens and forbid_tokens")
    if "sequence_ok" in item and not isinstance(item.get("sequence_ok"), bool):
        raise ValueError(f"{where}.sequence_ok must be a boolean")
    spec: dict[str, Any] = {
        "require_tokens": require,
        "forbid_tokens": forbid,
        "sequence_ok": True if "sequence_ok" not in item else bool(item["sequence_ok"]),
        "entity": _canonical_entities(item.get("entity"), where=where),
    }
    if isinstance(name, str):
        spec["name"] = name
    return spec


def _token_list(raw: Any, *, field: str, owner: str) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str) or not isinstance(raw, list) or not all(isinstance(token, str) for token in raw):
        raise ValueError(f"{owner}.{field} must be a list of strings")
    try:
        validated = validate_tokens(raw, field=field, owner=owner)
    except UnknownStateToken:
        raise
    seen: list[str] = []
    for token in validated:
        if token not in seen:
            seen.append(token)
    return seen


def _canonical_entities(raw: Any, *, where: str) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        items: Sequence[Any] = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"{where}.entity must be a mapping or a list of mappings")
    return [_canonical_entity(item, where=f"{where}.entity[{index}]") for index, item in enumerate(items)]


def _canonical_entity(item: Any, *, where: str) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise ValueError(f"{where} must be a mapping")
    unknown = sorted(set(item) - _ENTITY_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown field(s) {unknown}")
    name = item.get("name")
    kind = item.get("kind")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"{where}.name must be a string")
    if kind is not None and not isinstance(kind, str):
        raise ValueError(f"{where}.kind must be a string")
    if not name and not kind:
        raise ValueError(f"{where} needs a name or a kind")
    if "exists" in item and not isinstance(item.get("exists"), bool):
        raise ValueError(f"{where}.exists must be a boolean")
    exists = True if "exists" not in item else bool(item["exists"])
    z_min = _optional_float(item.get("z_min_mm"), f"{where}.z_min_mm")
    z_max = _optional_float(item.get("z_max_mm"), f"{where}.z_max_mm")
    if z_min is not None and z_max is not None and z_min > z_max:
        raise ValueError(f"{where} has z_min_mm {z_min} above z_max_mm {z_max}")
    center = _center_mm(item, where)
    tolerance = _optional_float(item.get("tolerance_mm"), f"{where}.tolerance_mm")
    if tolerance is not None and center is None:
        raise ValueError(f"{where}.tolerance_mm requires center_mm")
    if tolerance is not None and tolerance <= 0:
        raise ValueError(f"{where}.tolerance_mm must be positive")
    pose = z_min is not None or z_max is not None or center is not None
    if not exists and pose:
        raise ValueError(f"{where} pose constraints require exists: true")
    return {
        "name": name,
        "kind": kind,
        "exists": exists,
        "z_min_mm": z_min,
        "z_max_mm": z_max,
        "center_mm": center,
        "tolerance_mm": 5.0 if center is not None and tolerance is None else tolerance,
    }


def _center_mm(item: Mapping[str, Any], where: str) -> list[float] | None:
    raw = item.get("center_mm", item.get("center"))
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
        raise ValueError(f"{where}.center_mm must be three numbers [x, y, z] in millimetres")
    try:
        return [float(axis) for axis in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}.center_mm must be three numbers") from exc


def _optional_float(raw: Any, where: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{where} must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{where} must be finite")
    return value


def _needs_truth(specs: Sequence[Mapping[str, Any]]) -> bool:
    return any(spec.get("entity") for spec in specs)


def _prefix(spec: Mapping[str, Any], index: int, count: int) -> str:
    name = spec.get("name")
    if isinstance(name, str) and name:
        return f"{name}: "
    if count > 1:
        return f"checks[{index}]: "
    return ""


def _session_problem(session: Any) -> str | None:
    if session is None:
        return "session is missing"
    missing = [name for name in ("env", "api") if getattr(session, name, None) is None]
    if missing:
        return "session is missing " + " and ".join(missing)
    return None


def _eval_tokens(session: Any, spec: Mapping[str, Any], prefix: str, passed: list[str], failed: list[str]) -> None:
    tokens = current_tokens(session)
    have = sorted(tokens) or ["—"]
    for token in spec["require_tokens"]:
        if token in tokens:
            passed.append(f"{prefix}require token {token}")
        else:
            failed.append(f"{prefix}require token {token} missing; have {have}")
    for token in spec["forbid_tokens"]:
        if token in tokens:
            failed.append(f"{prefix}forbid token {token} is present")
        else:
            passed.append(f"{prefix}forbid token {token} absent")


def _eval_sequence(spec: Mapping[str, Any], run_result: Any, prefix: str, passed: list[str], failed: list[str]) -> None:
    # Default sequence_ok is true, but with no run result there is nothing to judge:
    # the caller asked to score the world alone.
    if not spec["sequence_ok"]:
        passed.append(f"{prefix}sequence_ok disabled")
        return
    if run_result is None:
        passed.append(f"{prefix}sequence_ok skipped; no run result")
        return
    ok = isinstance(run_result, Mapping) and run_result.get("ok") is True
    if ok:
        passed.append(f"{prefix}sequence_ok")
    else:
        failed.append(f"{prefix}sequence_ok: run result ok is not true")


def _eval_entity(session: Any, entity: Mapping[str, Any], prefix: str, passed: list[str], failed: list[str]) -> None:
    label = entity.get("name") or entity.get("kind") or "entity"
    reason = _truth_unavailable(session)
    if reason is not None:
        failed.append(f"{prefix}entity {label}: {reason}")
        return
    try:
        listed = session.api.sim_list_entities(query=entity.get("name") or "", kind=entity.get("kind") or "")
        matches = _match_entities(_entity_rows(listed), entity)
    except Exception as exc:  # noqa: BLE001 - a truth backend error is a failed check, not a crash
        failed.append(f"{prefix}entity {label}: sim_list_entities failed: {type(exc).__name__}: {exc}")
        return
    if not entity["exists"]:
        if matches:
            failed.append(f"{prefix}entity {label}: expected absent, found {len(matches)}")
        else:
            passed.append(f"{prefix}entity {label}: absent")
        return
    if not matches:
        failed.append(f"{prefix}entity {label}: not found")
        return
    if not _wants_pose(entity):
        passed.append(f"{prefix}entity {label}: exists")
        return
    if len(matches) != 1:
        failed.append(f"{prefix}entity {label}: {len(matches)} matches; pose check needs one")
        return
    entity_id = matches[0].get("entity_id")
    if not isinstance(entity_id, str) or not entity_id:
        failed.append(f"{prefix}entity {label}: list result has no entity_id")
        return
    try:
        state = session.api.sim_get_entity_state(entity_id)
    except Exception as exc:  # noqa: BLE001 - same boundary as the list call
        failed.append(f"{prefix}entity {label}: sim_get_entity_state failed: {type(exc).__name__}: {exc}")
        return
    body = state.get("entity") if isinstance(state, Mapping) else None
    if not isinstance(body, Mapping):
        failed.append(f"{prefix}entity {label}: sim_get_entity_state returned no entity")
        return
    center = _read_center_mm(body)
    if center is None:
        failed.append(f"{prefix}entity {label}: entity has no center to check")
        return
    _compare_pose(label, center, entity, prefix, passed, failed)


def _wants_pose(entity: Mapping[str, Any]) -> bool:
    return entity["z_min_mm"] is not None or entity["z_max_mm"] is not None or entity["center_mm"] is not None


def _truth_unavailable(session: Any) -> str | None:
    declared: set[str] = set()
    for side in (getattr(session, "env", None), getattr(session, "api", None)):
        caps, error = _read_capabilities(side)
        if error is not None:
            return f"could not read capabilities: {error}"
        declared |= caps
    if "simulation.truth" not in declared:
        return "requires capability simulation.truth, which this session does not provide"
    list_fn = getattr(session.api, "sim_list_entities", None)
    get_fn = getattr(session.api, "sim_get_entity_state", None)
    if not callable(list_fn) or not callable(get_fn):
        return "simulation.truth is declared but sim_list_entities/sim_get_entity_state is missing"
    return None


def _read_capabilities(obj: Any) -> tuple[set[str], str | None]:
    found: set[str] = set()
    for attr in ("capabilities", "effective_capabilities"):
        try:
            raw = getattr(obj, attr, None)
        except Exception as exc:  # noqa: BLE001 - a broken capability property is a failed check
            return set(), f"{type(exc).__name__}: {exc}"
        if isinstance(raw, (set, frozenset, list, tuple)):
            found.update(str(item) for item in raw)
    return found, None


def _entity_rows(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        rows = payload.get("entities") or []
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _match_entities(rows: Sequence[Mapping[str, Any]], entity: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    name = entity.get("name")
    kind = entity.get("kind")
    matched: list[Mapping[str, Any]] = []
    for row in rows:
        row_name = str(row.get("name") or "")
        row_kind = str(row.get("kind") or "")
        if isinstance(name, str) and row_name.casefold() != name.casefold():
            continue
        if isinstance(kind, str) and row_kind != kind:
            continue
        matched.append(row)
    return matched


def _read_center_mm(body: Mapping[str, Any]) -> list[float] | None:
    """Return the entity center in millimetres.

    Simulator truth stores metres (``center_m`` / ``position_m``). Check specs
    speak millimetres, the same unit as arm poses. A bare ``center_mm`` on a
    fake is used as-is.
    """
    if _is_vec3(body.get("center_mm")):
        return [float(axis) for axis in body["center_mm"]]
    if _is_vec3(body.get("center_m")):
        return [float(axis) * 1000.0 for axis in body["center_m"]]
    if _is_vec3(body.get("position_m")):
        return [float(axis) * 1000.0 for axis in body["position_m"]]
    return None


def _is_vec3(raw: Any) -> bool:
    return not isinstance(raw, (str, bytes)) and isinstance(raw, Sequence) and len(raw) == 3


def _compare_pose(
    label: str,
    center: Sequence[float],
    entity: Mapping[str, Any],
    prefix: str,
    passed: list[str],
    failed: list[str],
) -> None:
    z = float(center[2])
    z_min = entity["z_min_mm"]
    z_max = entity["z_max_mm"]
    z_failed = False
    if z_min is not None and z + 1e-6 < float(z_min):
        failed.append(f"{prefix}entity {label}: z {z:.3f} mm is below z_min_mm {z_min}")
        z_failed = True
    if z_max is not None and z - 1e-6 > float(z_max):
        failed.append(f"{prefix}entity {label}: z {z:.3f} mm is above z_max_mm {z_max}")
        z_failed = True
    if (z_min is not None or z_max is not None) and not z_failed:
        passed.append(f"{prefix}entity {label}: z {z:.3f} mm within bounds")
    expected = entity["center_mm"]
    if expected is None:
        return
    distance = math.dist(center, expected)
    tolerance = float(entity["tolerance_mm"])
    if distance > tolerance:
        failed.append(
            f"{prefix}entity {label}: center is {distance:.3f} mm from {list(expected)} (tolerance {tolerance} mm)"
        )
    else:
        passed.append(f"{prefix}entity {label}: center within {tolerance} mm")


def _mock_block_entity() -> dict[str, Any]:
    cx, cy, cz = (axis / 1000.0 for axis in _MOCK_BLOCK_CENTER_MM)
    sx, sy, sz = (axis / 1000.0 for axis in _MOCK_BLOCK_SIZE_MM)
    return {
        "entity_id": _MOCK_BLOCK_NAME,
        "name": _MOCK_BLOCK_NAME,
        "kind": "object",
        "category": None,
        "dynamic": False,
        "collision": False,
        "position_m": [cx, cy, 0.0],
        "center_m": [cx, cy, cz],
        "bounds_m": [[cx - sx / 2, cy - sy / 2, 0.0], [cx + sx / 2, cy + sy / 2, sz]],
        "frame": "world",
    }


def _mock_truth_type() -> type:
    """MockApi subclass that serves the inline block. Built lazily so imports stay light."""
    global _MOCK_TRUTH_API
    if _MOCK_TRUTH_API is not None:
        return _MOCK_TRUTH_API
    from jiuwensymbiosis.api.actions import SIM_GET_ENTITY_STATE, SIM_LIST_ENTITIES, implements
    from tests.mocks.mock_api import MockApi

    class MockTruthApi(MockApi):
        """MockApi plus ``simulation.truth`` reads over a fixed entity table."""

        def __init__(self, env: MockArmEnv, entities: list[dict[str, Any]]) -> None:
            super().__init__(env)
            self._truth_entities = entities

        @implements(SIM_LIST_ENTITIES)
        def sim_list_entities(
            self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
        ) -> dict[str, Any]:
            return _list_truth(
                self._truth_entities, query=query, kind=kind, limit=limit, offset=offset, snapshot_id=snapshot_id
            )

        @implements(SIM_GET_ENTITY_STATE)
        def sim_get_entity_state(self, entity_id: str, frame: str = "world", snapshot_id: str = "") -> dict[str, Any]:
            return _get_truth(self._truth_entities, entity_id, frame=frame, snapshot_id=snapshot_id)

    _MOCK_TRUTH_API = MockTruthApi
    return _MOCK_TRUTH_API


def _truth_envelope(snapshot_id: str, frame: str = "world") -> dict[str, Any]:
    return {
        "source": "simulation_ground_truth",
        "scene_instance_id": "outcome-mock",
        "reset_generation": 0,
        "snapshot_id": snapshot_id or "outcome-mock",
        "step": 0,
        "sim_time": 0.0,
        "captured_at": 0.0,
        "frame": frame,
        "units": {"length": "m", "angle": "rad", "time": "s"},
    }


def _list_truth(
    entities: Sequence[Mapping[str, Any]],
    *,
    query: str,
    kind: str,
    limit: int,
    offset: int,
    snapshot_id: str,
) -> dict[str, Any]:
    folded = str(query or "").casefold()
    rows = [
        {key: entity.get(key) for key in ("entity_id", "name", "kind", "category", "dynamic", "collision")}
        for entity in entities
        if (not folded or folded in str(entity.get("name") or "").casefold())
        and (not kind or kind == entity.get("kind"))
    ]
    start = offset if isinstance(offset, int) and offset >= 0 else 0
    count = limit if isinstance(limit, int) and limit > 0 else len(rows)
    page = rows[start : start + count]
    return {**_truth_envelope(snapshot_id), "entities": page, "total": len(rows), "next_offset": None}


def _get_truth(
    entities: Sequence[Mapping[str, Any]], entity_id: str, *, frame: str, snapshot_id: str
) -> dict[str, Any]:
    if frame not in {"world", "base"}:
        raise ValueError("frame_must_be_world_or_base")
    for entity in entities:
        if entity.get("entity_id") == entity_id:
            # The inline scene has no mobile base, so the base frame equals world.
            return {**_truth_envelope(snapshot_id, frame), "entity": dict(entity)}
    raise ValueError("unknown_entity_id")


__all__ = [
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "OutcomeReport",
    "build_mock_session",
    "evaluate_outcome",
    "load_checks",
    "outcome_main",
]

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
import contextlib
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import yaml

from jiuwensymbiosis.api.state import EXCLUDES, ruled_out_by, validate_tokens
from jiuwensymbiosis.api.world_state import current_tokens

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_FAILED = 2
EXIT_INTERNAL = 3

# The inline ``--mock`` scene: a 40 mm cube on the table (Z = 0). Geometric
# center is 20 mm up. Truth coordinates are metres, matching ``simulation.truth``.
_MOCK_BLOCK_NAME = "block"
_MOCK_BLOCK_CENTER_MM = (0.0, 0.0, 20.0)
_MOCK_BLOCK_SIZE_MM = (40.0, 40.0, 40.0)

_SPEC_KEYS = frozenset({"name", "require_tokens", "forbid_tokens", "sequence_ok", "entity", "checks"})
_BODY_KEYS = frozenset({"require_tokens", "forbid_tokens", "sequence_ok", "entity"})
_WRAPPER_KEYS = frozenset({"checks", "name"})
_DEFAULT_CENTER_TOLERANCE_MM = 5.0
_ENTITY_KEYS = frozenset({"name", "kind", "exists", "z_min_mm", "z_max_mm", "center_mm", "center", "tolerance_mm"})
_ENTITY_PAGE = 20
_ENTITY_PAGE_CAP = 64


class UsageError(Exception):
    """CLI arguments are missing or inconsistent. Exit code 1, not a failed judgment."""


class UsageParser(argparse.ArgumentParser):
    """Argument errors raise :class:`UsageError` instead of exiting the process."""

    def __init__(self, *args: Any, err_file: TextIO | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._err_file = sys.stderr if err_file is None else err_file

    def error(self, message: str) -> None:
        self.print_usage(self._err_file)
        raise UsageError(message)


@contextlib.contextmanager
def machine_output(as_json: bool) -> Iterator[TextIO]:
    """Keep third-party logs on stderr while ``--json`` writes the payload to stdout.

    Import-time console handlers bind to the current stdout. A real process
    stdout is redirected at the file descriptor so child writes cannot pollute
    the JSON. Captured streams fall back to a Python redirect.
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


@dataclass(frozen=True)
class OutcomeReport:
    """Result of one outcome evaluation.

    ``ok`` is true only when ``failed`` is empty. ``passed`` and ``failed`` are
    short, human-readable reasons. Skipped checks (for example ``sequence_ok``
    with no run result) are listed separately and do not count as passes.
    """

    ok: bool
    failed: tuple[str, ...]
    passed: tuple[str, ...]
    skipped: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """JSON-able view of the report."""
        return {
            "ok": self.ok,
            "failed": list(self.failed),
            "passed": list(self.passed),
            "skipped": list(self.skipped),
        }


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
        return OutcomeReport(ok=False, failed=(problem,), passed=(), skipped=())

    passed: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    for index, spec in enumerate(specs):
        prefix = _prefix(spec, index, len(specs))
        _eval_tokens(session, spec, prefix, passed, failed)
        _eval_sequence(spec, run_result, prefix, passed, failed, skipped)
        for entity in spec["entity"]:
            _eval_entity(session, entity, prefix, passed, failed)
    return OutcomeReport(ok=not failed, failed=tuple(failed), passed=tuple(passed), skipped=tuple(skipped))


def load_checks(source: Any) -> list[dict[str, Any]]:
    """Load and validate a check spec from a path, mapping, or list of mappings.

    YAML and JSON paths are both accepted (``.json`` is parsed as JSON; anything
    else as YAML, which also accepts JSON). Returns a list of canonical specs.
    A single mapping becomes a one-element list.     A document may wrap the spec
    under a ``checks`` key, with an optional ``name`` when the inner value is a
    mapping. Extra keys next to ``checks`` are a ValueError, including typos
    such as ``require_token``. ``name`` wrapping a list is also a ValueError;
    put ``name`` on each spec instead.

    Raises:
        ValueError: the document is not a legal spec.
        OSError: ``source`` is a path that cannot be read.
    """
    if isinstance(source, (str, Path)):
        data = _read_structured(Path(source))
    else:
        data = source
    return [_canonical_spec(item, index=index) for index, item in enumerate(_split_specs(data))]


class MockSessionUnavailable(Exception):
    """The packaged in-memory mock cannot be imported. A usage error, exit 1."""


def _import_mock_builder() -> Any:
    from jiuwensymbiosis.testing.outcome_session import build_outcome_mock_session

    return build_outcome_mock_session


def build_mock_session(*, with_truth: bool = False) -> Any:
    """In-memory ``MockArmEnv`` session for the outcome CLI and eval.

    When ``with_truth`` is set, the env advertises ``simulation.truth`` and the
    api serves one inline block named ``block`` (center 20 mm above the table).
    A scene with the same cube is attached so observation and truth describe
    one object. The builder ships in :mod:`jiuwensymbiosis.testing` and does
    not import the tests tree.

    Raises:
        MockSessionUnavailable: the packaged helper cannot be imported.
    """
    try:
        builder = _import_mock_builder()
        return builder(
            with_truth=with_truth,
            block_name=_MOCK_BLOCK_NAME,
            center_mm=_MOCK_BLOCK_CENTER_MM,
            size_mm=_MOCK_BLOCK_SIZE_MM,
        )
    except ImportError as exc:
        raise MockSessionUnavailable(
            f"in-memory mock session is unavailable in this install ({type(exc).__name__}: {exc})"
        ) from exc


def outcome_main(argv: list[str] | None = None, *, out: TextIO | None = None) -> int:
    """Console-script entry: ``jiuwensymbiosis-outcome``.

    Exit ``0`` when the spec holds, ``2`` when it does not, ``1`` on usage errors,
    ``3`` on an unexpected internal error. ``--mock`` is required: this entry
    evaluates an in-memory arm, not a live robot.
    """
    if out is None:
        out = sys.stderr
    parser = _parser(out)
    try:
        args = parser.parse_args(argv)
    except UsageError as exc:
        out.write(f"error: {exc}\n")
        return EXIT_USAGE
    if args.live:
        out.write("error: live robots are not supported; pass --mock\n")
        return EXIT_USAGE

    with machine_output(args.json) as report_out:
        try:
            specs = load_checks(args.checks)
            run_result = _load_run_result(args.run_result) if args.run_result else None
            session = build_mock_session(with_truth=_needs_truth(specs))
            report = evaluate_outcome(session, specs, run_result=run_result)
        except (MockSessionUnavailable, OSError, ValueError, yaml.YAMLError) as exc:
            out.write(f"error: {exc}\n")
            return EXIT_USAGE
        except Exception as exc:
            out.write(f"error: internal: {type(exc).__name__}: {exc}\n")
            return EXIT_INTERNAL
        _emit_report(report, as_json=args.json, out=report_out)
        return EXIT_OK if report.ok else EXIT_FAILED


def _parser(err_file: TextIO) -> argparse.ArgumentParser:
    parser = UsageParser(
        prog="jiuwensymbiosis-outcome",
        description=(
            "Judge a declarative task-success spec against an in-memory mock world. "
            f"With entity checks, the mock scene contains one object named {_MOCK_BLOCK_NAME!r} "
            f"whose center is {_MOCK_BLOCK_CENTER_MM} mm."
        ),
        err_file=err_file,
    )
    parser.add_argument("--checks", required=True, help="YAML or JSON check spec.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--mock",
        action="store_true",
        help="Build an in-memory MockArm session. Required; entity checks attach simulation.truth.",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Not supported. This command only judges the in-memory mock.",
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
    out.write("PASS\n" if report.ok else "FAIL\n")
    for line in report.passed:
        out.write(f"  + {line}\n")
    for line in report.failed:
        out.write(f"  - {line}\n")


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


def _peel_checks(item: Any, where: str) -> Any:
    """Unwrap a pure ``checks`` wrapper. Reject any extra key.

    A mapping wrapper may be ``{"checks": <spec>, "name": ...}``. The same
    shape inside a list is unwrapped here. ``name`` is forwarded only when the
    inner value is a mapping; a list wrapper must name each spec itself.
    """
    for _ in range(8):
        if not isinstance(item, Mapping) or "checks" not in item:
            return item
        prefix = "" if where == "checks" else f"{where}: "
        extra = sorted(set(item) - _WRAPPER_KEYS)
        if extra:
            combined = [key for key in extra if key in _BODY_KEYS]
            unknown_keys = [key for key in extra if key not in _BODY_KEYS]
            parts: list[str] = []
            if combined:
                listed = ", ".join(combined)
                parts.append(f"checks cannot be combined with {listed}")
            if unknown_keys:
                parts.append(f"unknown field(s) {unknown_keys}")
            raise ValueError(f"{prefix}{'; '.join(parts)}")
        inner = item.get("checks")
        wrapper_name = item.get("name")
        if wrapper_name is not None and isinstance(inner, list):
            raise ValueError(f"{prefix}checks name cannot wrap a list; put name on each spec")
        if isinstance(inner, Mapping) and wrapper_name is not None and "name" not in inner:
            inner = {**inner, "name": wrapper_name}
        item = inner
    raise ValueError(f"{where}: checks wrapper is nested too deeply")


def _split_specs(data: Any) -> list[Any]:
    if isinstance(data, dict) and "checks" in data:
        data = _peel_checks(data, "checks")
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
    item = _peel_checks(item, where)
    if not isinstance(item, Mapping):
        raise ValueError(f"{where}.checks must be a mapping, got {type(item).__name__}")
    unknown = sorted(set(item) - _SPEC_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown field(s) {unknown}")
    if not (_BODY_KEYS & set(item)):
        raise ValueError(f"{where} is empty; set require_tokens, forbid_tokens, sequence_ok, or entity")
    name = item.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"{where}.name must be a string")
    owner = name or where
    require = _token_list(item.get("require_tokens"), field="require_tokens", owner=owner)
    forbid = _token_list(item.get("forbid_tokens"), field="forbid_tokens", owner=owner)
    overlap = sorted(set(require) & set(forbid))
    if overlap:
        raise ValueError(f"{where} lists {overlap} in both require_tokens and forbid_tokens")
    forbidable = _forbidable_tokens()
    unprovable = [token for token in forbid if token not in forbidable]
    if unprovable:
        raise ValueError(
            f"{where} forbid_tokens cannot prove {unprovable} absent; forbid only tokens that another token excludes"
        )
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
    validated = validate_tokens(raw, field=field, owner=owner)
    if len(validated) != len(set(validated)):
        raise ValueError(f"{owner}.{field} lists a token more than once")
    return list(validated)


def _forbidable_tokens() -> frozenset[str]:
    tokens: set[str] = set()
    for excluded in EXCLUDES.values():
        tokens.update(excluded)
    return frozenset(tokens)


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
        "tolerance_mm": _DEFAULT_CENTER_TOLERANCE_MM if center is not None and tolerance is None else tolerance,
    }


def _center_mm(item: Mapping[str, Any], where: str) -> list[float] | None:
    has_mm = "center_mm" in item
    has_alias = "center" in item
    if has_mm and has_alias:
        raise ValueError(f"{where} has both center_mm and center; use one")
    if has_mm:
        raw = item.get("center_mm")
    elif has_alias:
        raw = item.get("center")
    else:
        return None
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
        raise ValueError(f"{where}.center_mm must be three numbers [x, y, z] in millimetres")
    try:
        values = [float(axis) for axis in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}.center_mm must be three numbers") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{where}.center_mm must be finite")
    return values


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
    env = getattr(session, "env", None)
    if getattr(env, "_connected", True) is False:
        return "session is not connected"
    return None


def _eval_tokens(session: Any, spec: Mapping[str, Any], prefix: str, passed: list[str], failed: list[str]) -> None:
    tokens = current_tokens(session)
    have = sorted(tokens) or ["—"]
    for token in spec["require_tokens"]:
        if token in tokens:
            passed.append(f"{prefix}require token {token}")
        else:
            failed.append(f"{prefix}require token {token} missing; have {have}")
    known_absent = ruled_out_by(tokens)
    for token in spec["forbid_tokens"]:
        if token in tokens:
            failed.append(f"{prefix}forbid token {token} is present")
        elif token in known_absent:
            passed.append(f"{prefix}forbid token {token} absent")
        else:
            failed.append(f"{prefix}forbid token {token} unknown; have {have}")


def _eval_sequence(
    spec: Mapping[str, Any],
    run_result: Any,
    prefix: str,
    passed: list[str],
    failed: list[str],
    skipped: list[str],
) -> None:
    # Default sequence_ok is true, but with no run result there is nothing to judge:
    # the caller asked to score the world alone.
    if not spec["sequence_ok"]:
        passed.append(f"{prefix}sequence_ok disabled")
        return
    if run_result is None:
        skipped.append(f"{prefix}sequence_ok skipped; no run result")
        return
    ok = isinstance(run_result, Mapping) and run_result.get("ok") is True
    if ok:
        passed.append(f"{prefix}sequence_ok")
    else:
        failed.append(f"{prefix}sequence_ok: run result ok is not true")


def _eval_entity(session: Any, entity: Mapping[str, Any], prefix: str, passed: list[str], failed: list[str]) -> None:
    label = entity.get("name") or entity.get("kind") or "entity"
    reason = _truth_unavailable(session, entity)
    if reason is not None:
        failed.append(f"{prefix}entity {label}: {reason}")
        return
    try:
        listed = _list_entity_pages(session.api, entity)
        matches = _match_entities(listed.get("rows") or [], entity)
        snapshot_id = listed.get("snapshot_id") or ""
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
        state = session.api.sim_get_entity_state(entity_id, snapshot_id=snapshot_id)
    except Exception as exc:  # noqa: BLE001 - same boundary as the list call
        failed.append(f"{prefix}entity {label}: sim_get_entity_state failed: {type(exc).__name__}: {exc}")
        return
    try:
        body = state.get("entity") if isinstance(state, Mapping) else None
        if not isinstance(body, Mapping):
            failed.append(f"{prefix}entity {label}: sim_get_entity_state returned no entity")
            return
        center = _read_center_mm(body)
        if center is None:
            failed.append(f"{prefix}entity {label}: entity has no center_m to check")
            return
        _compare_pose(label, center, entity, prefix, passed, failed)
    except Exception as exc:  # noqa: BLE001 - bad truth data is a failed check, not usage
        failed.append(f"{prefix}entity {label}: {type(exc).__name__}: {exc}")


def _wants_pose(entity: Mapping[str, Any]) -> bool:
    return entity["z_min_mm"] is not None or entity["z_max_mm"] is not None or entity["center_mm"] is not None


def _truth_unavailable(session: Any, entity: Mapping[str, Any]) -> str | None:
    env_caps, env_error = _read_capabilities(getattr(session, "env", None))
    if env_error is not None:
        return f"could not read capabilities: {env_error}"
    api_caps, api_error = _read_capabilities(getattr(session, "api", None))
    if api_error is not None:
        return f"could not read capabilities: {api_error}"
    declared = env_caps & api_caps
    if "simulation.truth" not in declared:
        return "requires capability simulation.truth, which this session does not provide"
    list_fn = getattr(session.api, "sim_list_entities", None)
    if not callable(list_fn):
        return "simulation.truth is declared but sim_list_entities is missing"
    if not _wants_pose(entity):
        return None
    get_fn = getattr(session.api, "sim_get_entity_state", None)
    if not callable(get_fn):
        return "simulation.truth is declared but sim_get_entity_state is missing"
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


def _list_entity_pages(api: Any, entity: Mapping[str, Any]) -> dict[str, Any]:
    """Walk ``sim_list_entities`` via ``next_offset`` and keep the list snapshot."""
    query = entity.get("name") or ""
    kind = entity.get("kind") or ""
    snapshot_id = ""
    offset = 0
    rows: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    for _ in range(_ENTITY_PAGE_CAP):
        listed = api.sim_list_entities(
            query=query,
            kind=kind,
            limit=_ENTITY_PAGE,
            offset=offset,
            snapshot_id=snapshot_id,
        )
        page_rows = _entity_rows(listed)
        snapshot_id = _same_snapshot(listed, snapshot_id)
        _reject_duplicate_ids(page_rows, seen_ids)
        rows.extend(page_rows)
        nxt = listed.get("next_offset") if isinstance(listed, Mapping) else None
        if nxt is None:
            return {"rows": rows, "snapshot_id": snapshot_id}
        if type(nxt) is not int:
            raise ValueError("sim_list_entities next_offset did not advance")
        if nxt <= offset:
            raise ValueError("sim_list_entities next_offset did not advance")
        expected = offset + len(page_rows)
        if nxt != expected:
            raise ValueError("sim_list_entities next_offset skipped rows")
        offset = nxt
    raise ValueError("sim_list_entities pagination exceeded the page limit")


def _same_snapshot(listed: Any, snapshot_id: str) -> str:
    page_snap = ""
    if isinstance(listed, Mapping):
        raw = listed.get("snapshot_id")
        if isinstance(raw, str):
            page_snap = raw
    if not snapshot_id:
        return page_snap
    if page_snap != snapshot_id:
        raise ValueError("sim_list_entities snapshot_id changed across pages")
    return snapshot_id


def _reject_duplicate_ids(page_rows: Sequence[Mapping[str, Any]], seen_ids: set[str]) -> None:
    for row in page_rows:
        entity_id = row.get("entity_id")
        if not isinstance(entity_id, str) or not entity_id:
            continue
        if entity_id in seen_ids:
            raise ValueError("sim_list_entities repeated entity_id")
        seen_ids.add(entity_id)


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
    """Return the geometric center in millimetres.

    Simulator truth stores metres in ``center_m``. Check specs speak millimetres.
    A bare ``center_mm`` on a fake is used as-is. Authored ``position_m`` is not
    a substitute: missing ``center_m`` means the pose cannot be judged.
    """
    raw = body.get("center_mm")
    scale = 1.0
    if raw is None:
        raw = body.get("center_m")
        scale = 1000.0
    if raw is None:
        return None
    return _finite_vec3_mm(raw, scale)


def _finite_vec3_mm(raw: Any, scale: float) -> list[float]:
    if not _is_vec3(raw):
        raise ValueError("center must be three finite numbers")
    values: list[float] = []
    for axis in raw:
        try:
            value = float(axis) * scale
        except (TypeError, ValueError) as exc:
            raise ValueError("center must be three finite numbers") from exc
        if not math.isfinite(value):
            raise ValueError("center is not finite")
        values.append(value)
    return values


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
    for axis in center:
        try:
            if not math.isfinite(float(axis)):
                failed.append(f"{prefix}entity {label}: center is not finite")
                return
        except (TypeError, ValueError):
            failed.append(f"{prefix}entity {label}: center is not finite")
            return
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
    if not math.isfinite(distance) or distance > tolerance:
        failed.append(
            f"{prefix}entity {label}: center is {distance:.3f} mm from {list(expected)} (tolerance {tolerance} mm)"
        )
    else:
        passed.append(f"{prefix}entity {label}: center within {tolerance} mm")


__all__ = [
    "EXIT_FAILED",
    "EXIT_INTERNAL",
    "EXIT_OK",
    "EXIT_USAGE",
    "MockSessionUnavailable",
    "OutcomeReport",
    "UsageError",
    "UsageParser",
    "build_mock_session",
    "evaluate_outcome",
    "load_checks",
    "machine_output",
    "outcome_main",
]

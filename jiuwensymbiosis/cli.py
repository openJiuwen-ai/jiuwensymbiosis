# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Lightweight CLI entry points registered as ``console_scripts`` in pyproject.toml."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import runpy
import sys
import webbrowser
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

_PILImage: Any = None
try:
    from PIL import Image as _PILImage
except ImportError:
    pass

logger = logging.getLogger(__name__)

_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _run_example(script: str) -> None:
    script_path = _EXAMPLES_DIR / script
    if not script_path.is_file():
        logger.error("Example script not found: %s", script_path)
        raise FileNotFoundError(script_path)
    runpy.run_path(str(script_path), run_name="__main__")


def run_task() -> None:
    """Generic task runner: ``jiuwensymbiosis-run --config <robot>.yaml --query "<task>"``."""
    _run_example("run_task.py")


def piper_pick_demo() -> None:
    """Back-compat alias for ``jiuwensymbiosis-run`` (points at the same generic runner)."""
    _run_example("run_task.py")


# ---------------------------------------------------------------------------
# Replay CLI — renders a recorded execution trace.
# Usage: ``jiuwensymbiosis replay <trace.json>``
#
# By default a self-contained HTML page is written next to the trace JSON and
# its path is printed — every step's frame is inlined as base64 so the image
# and that step's params/error/rail events live in one card.
# ``--text`` falls back to the original plain-text timeline (frames shown as
# paths only, no popup).
# ---------------------------------------------------------------------------
def _fmt_params(params: Any) -> str:
    from jiuwensymbiosis.trace_io import json_ready

    try:
        s = json.dumps(json_ready(params), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        s = repr(params)
    return s if len(s) <= 120 else s[:117] + "..."


def _load_trace(trace_path: str) -> tuple[dict, Path] | None:
    """Load and validate a trace JSON. Returns ``(data, path)`` or None on error.

    Shared by the text and HTML replay paths so both surface the same
    "missing / invalid" diagnostics. Errors are logged via the module logger.
    """
    from jiuwensymbiosis.trace_io import TraceFormatError, load_trace_entries, load_trace_log, read_trace_json

    path = Path(trace_path)
    if not path.is_file():
        logger.error("trace not found: %s", path)
        return None
    try:
        data = read_trace_json(path)
        load_trace_entries(data, source=str(path))
        load_trace_log(data, source=str(path))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        logger.error("invalid trace JSON: %s", exc)
        return None
    except TraceFormatError as exc:
        logger.error("%s", exc)
        return None
    return data, path


def replay(trace_path: str, *, out=sys.stdout) -> int:
    """Print a recorded execution trace as a text timeline.

    Args:
        trace_path: Path to a ``traces/*.json`` written by ``TraceRail``.
        out: Output stream (defaults to stdout).

    Returns:
        Process exit code (0 on success, 1 if the file is missing/invalid).
    """
    loaded = _load_trace(trace_path)
    if loaded is None:
        return 1
    data, path = loaded

    from jiuwensymbiosis.trace_io import load_trace_entries, load_trace_log

    cid = data.get("conversation_id", "?")
    robot = data.get("robot_name", "?")
    query = data.get("query")
    entries = load_trace_entries(data, source=str(path))
    trace_log = load_trace_log(data, source=str(path))

    print(f"=== Execution Trace: {path.name} ===", file=out)
    print(f"robot={robot}  conversation={cid}", file=out)
    if query:
        print(f"query: {query}", file=out)
    print("", file=out)

    if not entries:
        print("(no tool-call steps recorded)", file=out)
    for e in entries:
        step = e.get("step", "?")
        name = e.get("tool_name", "?")
        params = e.get("input_params", {})
        success = e.get("success", True)
        dur = e.get("duration_s", 0.0)
        mark = "✅" if success else "❌"
        print(f"[{step:>3}] {mark} {name}({_fmt_params(params)})", file=out)
        print(f"       dur={dur:.2f}s", file=out)
        if e.get("error"):
            print(f"       error: {e['error']}", file=out)
        obs = e.get("observation")
        if obs and obs.get("pose"):
            print(f"       pose: {obs['pose']}", file=out)
        if e.get("frame_path"):
            fp = e["frame_path"]
            extra = ""
            if _PILImage is not None:
                try:
                    with _PILImage.open(fp) as img:
                        extra = f" ({img.size[0]}x{img.size[1]})"
                except (OSError, ValueError):
                    pass
            print(f"       frame: {fp}{extra}", file=out)
        for ev in e.get("rail_events", []) or []:
            status = "ok" if ev.get("success") else "FAIL"
            print(
                f"       rail: [{status}] {ev.get('rail_name')}/{ev.get('kind')} {ev.get('detail', {})}",
                file=out,
            )
        for ev in e.get("log_events", []) or []:
            print(
                f"       log:  [{ev.get('level')}] {ev.get('logger')}: {ev.get('msg')}",
                file=out,
            )

    if trace_log:
        print("\n--- trace-level logs ---", file=out)
        for ev in trace_log:
            print(
                f"  [{ev.get('level')}] {ev.get('logger')}: {ev.get('msg')}",
                file=out,
            )
    print(f"\n{len(entries)} step(s) recorded.", file=out)
    return 0


def replay_html(trace_path: str, *, out=sys.stdout, open_browser: bool = False) -> int:
    """Render a trace as a self-contained HTML page and print its path.

    The HTML is written next to the trace JSON as ``{json_stem}.html`` with
    every step's frame inlined as base64 — so the page is portable and shows
    each frame beside its params/error/rail events. If the trace directory
    isn't writable, the file falls back to the system temp directory.

    Args:
        trace_path: Path to a ``traces/*.json`` written by ``TraceRail``.
        out: Output stream for the "wrote …" status line.
        open_browser: When True, open the written HTML in the default browser.

    Returns:
        Process exit code (0 on success, 1 if the trace is missing/invalid).
    """
    loaded = _load_trace(trace_path)
    if loaded is None:
        return 1
    data, path = loaded

    from jiuwensymbiosis.agent.trace_html import render_trace_html

    html_str = render_trace_html(data, trace_path=path)
    out_path = path.with_suffix(".html")
    try:
        out_path.write_text(html_str, encoding="utf-8")
    except OSError:
        import tempfile

        out_path = Path(tempfile.gettempdir()) / out_path.name
        try:
            out_path.write_text(html_str, encoding="utf-8")
        except OSError as exc:
            logger.error("could not write HTML: %s", exc)
            return 1

    print(f"wrote {out_path}", file=out)
    if open_browser:
        if not webbrowser.open(out_path.resolve().as_uri()):
            logger.warning("could not open a browser; open the path above manually")
    else:
        print(
            "(open the path above in your browser, or re-run with --open)",
            file=out,
        )
    return 0


def _emit_compare(left: str, right: str, *, as_json: bool, target: TextIO) -> int:
    from jiuwensymbiosis.trace_diff import TraceDiffError, compare_traces, render_text

    try:
        report = compare_traces(left, right)
    except TraceDiffError as exc:
        logger.error("%s", exc)
        return 1
    if as_json:
        target.write(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    else:
        target.write(render_text(report))
    return 0 if report.identical else 2


def _compare_traces_cli(left: str, right: str, *, as_json: bool, out: TextIO | None = None) -> int:
    """Compare two traces. See ``jiuwensymbiosis.trace_diff`` for exit codes.

    CLI owns stdout: ``--json`` goes through ``_machine_output`` only when
    ``out`` is omitted (fd-level when stdout is the real process stream).
    Passing ``out`` writes to that stream and does not redirect fds. The
    compare library does not import ``jiuwensymbiosis.agent``. A single-trace
    replay does not call this function.
    """
    if out is not None:
        return _emit_compare(left, right, as_json=as_json, target=out)
    with _machine_output(as_json) as stream:
        return _emit_compare(left, right, as_json=as_json, target=stream)


def replay_main(argv: list[str] | None = None) -> int:
    """Console-script entry: ``jiuwensymbiosis replay <trace_path>``.

    Returns a process exit code rather than raising ``SystemExit`` — the
    auto-generated console-script wrapper owns ``sys.exit(replay_main())``.
    Any function reachable from library/imports must not trigger process exit.

    A single trace still exits 0 on success and 1 when the file is missing or
    invalid. ``--compare OTHER.json`` exits 0 when the traces agree, 2 when
    they differ, and 1 when a file cannot be read or is not a trace. argparse
    still uses status 2 for a bad flag, including ``--compare`` combined with
    ``--text`` or ``--open``; that overlap is documented on ``trace_diff``.
    """
    parser = argparse.ArgumentParser(
        prog="jiuwensymbiosis-replay",
        description="Replay a recorded jiuwensymbiosis execution trace, or compare two traces.",
    )
    parser.add_argument("trace_path", help="Path to a traces/*.json file")
    parser.add_argument(
        "--text",
        action="store_true",
        help="Print a text timeline instead of generating HTML.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="After generating the HTML, open it in the default browser.",
    )
    parser.add_argument(
        "--compare",
        metavar="OTHER.json",
        help="Compare trace_path with another trace. Cannot be combined with --text or --open.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="With --compare, write the machine-readable report to stdout. Invalid without --compare.",
    )
    args = parser.parse_args(argv)
    if args.compare:
        if args.text or args.open:
            parser.error("--compare cannot be combined with --text or --open")
        return _compare_traces_cli(args.trace_path, args.compare, as_json=args.json)
    if args.json:
        logger.error("--json is only valid together with --compare")
        return 1
    if args.text:
        return replay(args.trace_path)
    return replay_html(args.trace_path, open_browser=args.open)


# ---------------------------------------------------------------------------
# Introspection CLI — what a planner (or a coding agent writing a skill) reads
# instead of the adapter source or the SKILL.md prose.
#
#   jiuwensymbiosis-actions --config <yaml> [--json]
#   jiuwensymbiosis-actions --vocabulary [--json]     (no config: the shared vocabulary)
#   jiuwensymbiosis-skills  [--json]
#   jiuwensymbiosis-skills  --recall TASK [--recall-k N] [--config YAML] [--json]
#   jiuwensymbiosis-state   --config <yaml> [--json]
# ---------------------------------------------------------------------------
def _introspect_parser(prog: str, description: str, *, needs_config: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description)
    if needs_config:
        parser.add_argument("--config", help="Robot config YAML (its adapter: field picks the body).")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of the readable table.")
    return parser


@contextlib.contextmanager
def _machine_output(as_json: bool) -> Iterator[TextIO]:
    """Keep third-party logs on stderr while ``--json`` builds its payload.

    Importing the agent stack writes openjiuwen's console log to whatever
    ``sys.stdout`` is at handler-creation time. Redirecting before those imports
    means a fresh CLI process binds its console sink to stderr; the payload is
    then written to the saved stream, so stdout stays valid JSON (#18).

    This is a process-global, console-script boundary. When stdout is the real
    process stream, the file descriptor itself is redirected so child processes
    and C extensions (for example a local detector sidecar) cannot inherit fd 1
    and pollute the JSON. Captured or wrapped streams fall back to the Python
    object redirect.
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


def actions_main() -> int:
    """Console-script entry: print a body's action contracts, or the shared vocabulary."""
    parser = _introspect_parser(
        "jiuwensymbiosis-actions", "Print every action a body exposes, with its planning contract.", needs_config=True
    )
    parser.add_argument(
        "--vocabulary",
        action="store_true",
        help="Print the framework-wide action vocabulary (no robot needed) instead of one body's subset. "
        "This is what to read when writing a skill that must run on more than one body.",
    )
    args = parser.parse_args()
    with _machine_output(args.json) as out:
        from jiuwensymbiosis import introspect

        if args.vocabulary:
            specs = introspect.action_vocabulary()
            introspect.emit(specs, introspect.render_vocabulary(specs), as_json=args.json, stream=out)
            return 0
        if not args.config:
            logger.error("--config is required (or pass --vocabulary for the body-independent action list)")
            return 1
        try:
            session = introspect.build_session(args.config)
        except Exception as exc:  # noqa: BLE001 - a bad config / missing adapter is a user error, not a crash
            logger.error("could not build a session from %s: %s", args.config, exc)
            return 1
        contracts = introspect.action_contracts(session)
        introspect.emit(contracts, introspect.render_actions(contracts), as_json=args.json, stream=out)
        return 0


def skills_main() -> int:
    """Console-script entry: print the skill library's planning view."""
    parser = _introspect_parser(
        "jiuwensymbiosis-skills", "Print the registered skills and their planning contracts.", needs_config=False
    )
    parser.add_argument(
        "--config",
        help="With --recall, use this robot YAML's execution.fastagent.recall settings and the "
        "planner's capability gate. Ignored without --recall.",
    )
    parser.add_argument(
        "--recall",
        metavar="TASK",
        help="Rank registered skills against this task and print the shortlist with scores. No model call.",
    )
    parser.add_argument(
        "--recall-k",
        type=int,
        default=None,
        help="Maximum skills to print with --recall. Defaults to execution.fastagent.recall.k.",
    )
    args = parser.parse_args()
    if args.recall_k is not None and args.recall_k < 1:
        parser.error("--recall-k must be an integer >= 1")
    with _machine_output(args.json) as out:
        from jiuwensymbiosis import introspect

        if args.recall is not None:
            from jiuwensymbiosis.agent.fast.recall import RecallPolicy

            try:
                if args.config:
                    policy, caps = introspect.recall_context(args.config)
                else:
                    policy, caps = RecallPolicy(), None
                if args.recall_k is not None:
                    policy = RecallPolicy(
                        enabled=policy.enabled,
                        k=args.recall_k,
                        min_score=policy.min_score,
                        ranker=policy.ranker,
                    )
            except Exception as exc:  # noqa: BLE001 - a bad config is a user error, not a crash
                logger.error("could not load recall settings from %s: %s", args.config, exc)
                return 1
            payload = introspect.recall_view(args.recall, policy=policy, api_capabilities=caps)
            introspect.emit(payload, introspect.render_skill_recall(payload), as_json=args.json, stream=out)
            return 0
        skills = introspect.skill_contracts()
        introspect.emit(skills, introspect.render_skills(skills), as_json=args.json, stream=out)
        return 0


def state_main(*, resource_manager=None) -> int:
    """Console-script entry: print the live world state (connects to hardware)."""
    args = _introspect_parser(
        "jiuwensymbiosis-state", "Print the body's current world state (connects to the robot).", needs_config=True
    ).parse_args()
    with _machine_output(args.json) as out:
        from jiuwensymbiosis import introspect
        from jiuwensymbiosis.api.world_state import WorldState
        from jiuwensymbiosis.runtime.admission import admitted_session

        try:
            binding = introspect.prepare_binding(args.config)
        except Exception as exc:  # noqa: BLE001 - a bad config / missing adapter is a user error, not a crash
            logger.error("could not build a session from %s: %s", args.config, exc)
            return 1
        with admitted_session(binding, resource_manager=resource_manager, operation="cli-state") as session:
            state = WorldState.snapshot(session).describe()
        introspect.emit(state, introspect.render_state(state), as_json=args.json, stream=out)
        return 0

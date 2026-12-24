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
import stat
import sys
import webbrowser
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from jiuwensymbiosis.adapters._common.socketcan import CanInterface, RuleEntry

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
    try:
        s = json.dumps(params, ensure_ascii=False)
    except (TypeError, ValueError):
        s = repr(params)
    return s if len(s) <= 120 else s[:117] + "..."


def _load_trace(trace_path: str) -> tuple[dict, Path] | None:
    """Load and validate a trace JSON. Returns ``(data, path)`` or None on error.

    Shared by the text and HTML replay paths so both surface the same
    "missing / invalid" diagnostics. Errors are logged via the module logger.
    """
    path = Path(trace_path)
    if not path.is_file():
        logger.error("trace not found: %s", path)
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("invalid trace JSON: %s", exc)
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

    cid = data.get("conversation_id", "?")
    robot = data.get("robot_name", "?")
    query = data.get("query")
    entries = data.get("entries", [])
    trace_log = data.get("trace_log", [])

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


def replay_main() -> int:
    """Console-script entry: ``jiuwensymbiosis replay <trace_path>``.

    Returns a process exit code (0 success, 1 missing/invalid trace) rather
    than raising ``SystemExit`` — the auto-generated console-script wrapper
    is the main process entry and owns ``sys.exit(replay_main())``. Any
    function reachable from library/imports must not trigger process exit.
    """
    parser = argparse.ArgumentParser(
        prog="jiuwensymbiosis-replay",
        description="Replay a recorded jiuwensymbiosis execution trace.",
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
    args = parser.parse_args()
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
            from jiuwensymbiosis.skills import RecallPolicy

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


# ---------------------------------------------------------------------------
# CAN maintenance CLI. ``scan`` lists the host's CAN links and the Piper status
# heard on each, read-only; ``rules`` prints the udev rule that keeps the links'
# names by USB adapter serial and writes only the --output file. Neither sends a
# frame, changes a link or runs sudo: the install command is printed for the operator.
#
#   jiuwensymbiosis-can scan  [--listen-s S] [--json]
#   jiuwensymbiosis-can rules [--bitrate BPS] [--output FILE [--force]]
# ---------------------------------------------------------------------------
# Links are listened to one after another: a minute bounds a mistyped value and is far
# longer than any Piper frame period.
_CAN_MAX_LISTEN_S = 60.0


def can_main(argv: list[str] | None = None) -> int:
    """Console-script entry: find the Piper arms on this host's CAN links; print the udev naming rule."""
    parser = argparse.ArgumentParser(
        prog="jiuwensymbiosis-can",
        description="List the CAN links on this host and the Piper heard on each, and print the udev rule "
        "that names the links by USB adapter serial. Sends no CAN frame, changes no link, runs no sudo.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    scan_p = sub.add_parser(
        "scan",
        help="List CAN links, their USB adapters and the Piper status heard on each.",
        description=(
            "List CAN links and listen passively with a raw SocketCAN socket. "
            "If listening is denied, check the host or container policy, including CAP_NET_RAW if required. "
            "On the host, authorized users with a system installation can retry with 'sudo jiuwensymbiosis-can scan'. "
            "Links with listen errors are still listed."
        ),
    )
    scan_p.add_argument(
        "--listen-s", type=float, default=0.3, help="Seconds to listen on each link, 0.05 to 60 (default 0.3)."
    )
    scan_p.add_argument("--json", action="store_true", help="Emit JSON instead of the readable listing.")
    rules_p = sub.add_parser(
        "rules", help="Print the udev rule that keeps each hand-named link's name by adapter serial and brings it up."
    )
    rules_p.add_argument(
        "--bitrate", type=int, default=1_000_000, help="Bitrate the rule sets, a standard CAN rate (default 1000000)."
    )
    rules_p.add_argument(
        "--output",
        metavar="FILE",
        help="Write the rule to FILE, in a private directory, and print the sudo install command.",
    )
    rules_p.add_argument(
        "--force",
        action="store_true",
        help="Replace FILE even though this tool did not write it (never a symlink or another user's file).",
    )
    args = parser.parse_args(argv)

    if args.command == "rules":
        from jiuwensymbiosis.adapters._common import socketcan

        if args.bitrate not in socketcan.BITRATES:
            rules_p.error(f"--bitrate must be one of {', '.join(map(str, socketcan.BITRATES))} bit/s")
        return _can_rules(args.bitrate, args.output, force=args.force)
    from dataclasses import asdict

    from jiuwensymbiosis.adapters._common import socketcan
    from jiuwensymbiosis.adapters.piper import can_probe

    # NaN fails both comparisons, infinity the upper one.
    if not can_probe.MIN_LISTEN_S <= args.listen_s <= _CAN_MAX_LISTEN_S:
        scan_p.error(f"--listen-s must be {can_probe.MIN_LISTEN_S} to {_CAN_MAX_LISTEN_S:g} seconds")
    with _machine_output(args.json) as out:
        rows = socketcan.scan(can_probe.report, listen_s=args.listen_s)
        if args.json:
            # Link names and USB strings may hold any byte (undecodable ones arrive as surrogates).
            json.dump([asdict(row) for row in rows], out, indent=2, ensure_ascii=True)
            out.write("\n")
        else:
            print(socketcan.render_scan(rows, can_probe.describe), file=out)
    return 0


def _can_rules(bitrate: int, output: str | None, *, force: bool) -> int:
    from jiuwensymbiosis.adapters._common import socketcan

    # The rule needs no bitrate or controller state, so no ``ip`` query runs.
    links = socketcan.list_can_interfaces(link_details=lambda _name: None)
    entries, left_out = socketcan.rule_links(links, bitrate=bitrate)
    installed, unread = _installed_rules(socketcan.UDEV_RULES_PATH)
    kept, dropped = socketcan.carry_over(installed, links)
    notes = [*_left_out_notes(left_out), *unread, *_carry_over_notes(kept, dropped)]
    if notes:
        print("\n".join(notes))
    if not entries and not kept:
        logger.error("no CAN link can be named in the rule (%d found)", len(links))
        return 1
    try:
        text = socketcan.udev_rules([*entries, *kept])
    except (ValueError, FileNotFoundError) as exc:
        logger.error("cannot build the udev rule: %s", exc)
        return 1
    if output is None:
        print(text, end="")
        return 0
    try:
        written = _write_rules_file(output, text, force=force, header=socketcan.RULES_HEADER)
    except (OSError, ValueError) as exc:
        logger.error("did not write %s: %s", output, exc)
        return 1
    try:
        command = socketcan.install_command(str(written), entries, text=text)
    except FileNotFoundError as exc:
        logger.error("wrote %s but cannot build the install command: %s", written, exc)
        return 1
    print(f"Wrote {socketcan.shown(str(written))}. Look at it, then install it with this command")
    print("(it needs sudo; this tool runs none of it). It replaces the whole installed file.")
    print("Taking a link down interrupts any process driving that arm: stop those first.")
    print(command)
    return 0


def _left_out_notes(left_out: list[tuple[CanInterface, str]]) -> list[str]:
    """Why each plugged-in link has no rule, as udev comments: stdout without --output stays a rules file."""
    from jiuwensymbiosis.adapters._common.socketcan import shown

    return [
        f"# {shown(link.name)} (adapter {shown(link.adapter_serial or '-')}) is left out: {why}"
        for link, why in left_out
    ]


def _carry_over_notes(kept: list[RuleEntry], dropped: list[str]) -> list[str]:
    """Which installed rules stay and why each other installed rule line goes, as udev comments."""
    notes = [
        f"# keeps the installed rule naming {entry.name} (adapter {entry.adapter_serial}, channel {entry.channel}, "
        f"{entry.bitrate} bit/s): no replacement rule for that adapter channel"
        for entry in kept
    ]
    return notes + [f"# drops installed {item}" for item in dropped]


def _installed_rules(path: str) -> tuple[str, list[str]]:
    """The installed rules file ("" when absent) and a note when it exists but cannot be read."""
    text = ""
    notes: list[str] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.debug("no installed udev rules at %s", path)
    except (OSError, UnicodeDecodeError) as exc:
        notes.append(f"# cannot read {path} ({type(exc).__name__}): existing rules are not kept")
    return text, notes


def _only_member(gid: int, uid: int) -> bool:
    """Whether user ``uid`` is the one member of group ``gid``, as primary or supplementary group.

    That is the user private group most distributions give each user, so a directory writable by
    it is writable by that user alone. The same test as Debian's OpenSSH applies to group-writable
    paths (user-group-modes).
    """
    import grp
    import pwd

    try:
        group = grp.getgrgid(gid)
        user = pwd.getpwuid(uid)
    except KeyError as exc:
        logger.debug("group %d or user %d is not in the user database: %s", gid, uid, exc)
        return False
    primary = {entry.pw_uid for entry in pwd.getpwall() if entry.pw_gid == gid}
    supplementary = set(group.gr_mem)
    if not primary <= {uid} or not supplementary <= {user.pw_name}:
        return False
    # A group without members usually belongs to a setgid program, not to a user.
    return bool(primary or supplementary)


def _shared_directory(directory: Path) -> str | None:
    """Why another user could replace a file in ``directory`` or above it; None when only root and this user can.

    Each directory from ``directory`` up to ``/`` must belong to root or this user, and must not be
    writable by other users unless its sticky bit stops them from replacing what they do not own.
    """
    uid = os.geteuid()
    for current in (directory, *directory.parents):
        info = current.stat()
        if info.st_uid not in (0, uid):
            return f"{current} belongs to another user"
        if info.st_mode & stat.S_ISVTX:
            continue
        group_shared = bool(info.st_mode & stat.S_IWGRP) and not _only_member(info.st_gid, uid)
        if info.st_mode & stat.S_IWOTH or group_shared:
            return f"{current} is writable by other users and has no sticky bit"
    return None


def _check_existing(target: Path, *, force: bool, header: str) -> None:
    """Raise ``ValueError`` unless ``target`` is absent or a file ``rules`` may replace."""
    try:
        info = target.lstat()
    except FileNotFoundError:
        logger.debug("%s does not exist yet", target)
        return
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f"{target} is a symlink, which is never followed or replaced")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{target} exists and is not a regular file")
    if info.st_uid != os.geteuid():
        raise ValueError(f"{target} belongs to another user")
    if info.st_nlink > 1:
        raise ValueError(f"{target} has other hard links, which replacing it would leave behind")
    if force:
        return
    expected = header.encode("utf-8") + b"\n"
    # O_NONBLOCK: should the file have become a FIFO since lstat, opening it does not wait for a writer.
    fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY, mode=0o600)
    try:
        with os.fdopen(fd, "rb", closefd=False) as handle:
            first_line = handle.readline(len(expected))
    finally:
        os.close(fd)
    if first_line != expected:
        raise ValueError(f"{target} was not written by jiuwensymbiosis-can; pass --force to replace it")


def _write_rules_file(path: str, text: str, *, force: bool, header: str) -> Path:
    """Write ``text`` to ``path`` by an atomic replace and return the absolute path written.

    Refused (``ValueError``) when another user could replace the file before the operator installs
    it (see :func:`_shared_directory`), and when an existing ``path`` is a symlink, not a regular
    file, another user's, hard-linked, or without this tool's header as its first line (``force``
    waives only the header). The text goes to a new file in the same directory, is synced, and then
    replaces ``path``, so a failed write leaves the old file as it was.
    """
    requested = Path(path)
    directory = requested.parent.resolve(strict=True)
    target = directory / requested.name
    problem = _shared_directory(directory)
    if problem is not None:
        raise ValueError(f"{problem}: another user could swap the file before it is installed; use a private directory")
    _check_existing(target, force=force, header=header)
    temporary = directory / f".{requested.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode=0o644)
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as handle:
                handle.write(text.encode("utf-8"))
                handle.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise
    return target

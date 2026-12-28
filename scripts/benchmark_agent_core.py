# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Compare offline stepagent tasks in fresh Python and Rust Core processes.

    python scripts/benchmark_agent_core.py --output outputs/agent-core/benchmark.json

Cold start is process launch through mock session setup, with normal OS caches.
Each timed run_robot_task builds and closes its agent on the same connected mock
arm. The first task and warmups are excluded from the steady-state percentiles.
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from importlib import metadata
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from statistics import median
from time import perf_counter_ns

_TARGETS = [(200, 0, 100), (200, 0, 200)]


def _validate_task(result, moves, turns):
    answered = (
        result.get("output") == "done"
        and result.get("ok") is not False
        and result.get("result_type", "answer") == "answer"
    )
    if not answered or moves != _TARGETS or turns != len(_TARGETS) + 1:
        raise RuntimeError(f"Invalid benchmark task: {result=}, {moves=}, {turns=}")


def _latencies(elapsed, warmup):
    first_sample = 1 + warmup
    samples = elapsed[first_sample:]
    return {
        "first_task_ms": elapsed[0],
        "warmup_ms": elapsed[1:first_sample],
        "samples_ms": samples,
        "p50_ms": median(samples),
        "p95_ms": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
    }


def _peak_rss_kib():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak


def _version(package):
    import tomllib

    # Editable install metadata can lag the source checkout being measured.
    project = Path(package.__file__).resolve().parents[1] / "pyproject.toml"
    if project.is_file():
        info = tomllib.loads(project.read_text(encoding="utf-8")).get("project", {})
        if info.get("name", "").replace("-", "_") == package.__name__:
            return info.get("version")
    try:
        return metadata.version(package.__name__)
    except metadata.PackageNotFoundError:
        return None  # A copied source tree can lack distribution metadata.


def _measure(args, workspace):
    import jiuwensymbiosis
    from jiuwensymbiosis import RobotSession
    from jiuwensymbiosis.agent import RobotAgentConfig, abstractions, run_robot_task
    from jiuwensymbiosis.agent.abstractions import AssistantMessage, Model, ModelClientConfig, ModelRequestConfig
    from jiuwensymbiosis.agent.mock_model import MockModelClient
    from jiuwensymbiosis.api.actions import GOTO_XYZR, implements
    from jiuwensymbiosis.api.base import BaseRobotApi
    from jiuwensymbiosis.env.mock import MockArmEnv

    backend = abstractions.CORE_BACKEND
    module = abstractions.ReActAgent.__module__
    package = "openjiuwen" if args.backend == "python" else "openjiuwen_py"
    if backend != args.backend or not module.startswith(package + "."):
        raise RuntimeError(f"Requested {args.backend} Core, loaded {backend} ({module})")
    native = getattr(sys.modules.get("openjiuwen_py._rust"), "__file__", None)
    if backend == "rust" and (not native or not native.endswith(tuple(EXTENSION_SUFFIXES))):
        raise RuntimeError("Rust Core did not load a native Python extension")

    moves = []
    turns = 0

    class Arm(BaseRobotApi):
        env: MockArmEnv

        @implements(GOTO_XYZR)
        def goto_xyzr(self, x: float, y: float, z: float, r: float | None = None, orientation_policy: str = "top_down"):
            self.env.move(x, y, z, r)
            moves.append((x, y, z))
            return {"ok": True, "receipt": f"arrived-{len(moves)}"}

    class OfflineClient(MockModelClient):
        __client_name__ = "benchmark"
        __client_type__ = "llm"

        async def invoke(self, messages, **kwargs):
            nonlocal turns
            if turns and f"arrived-{turns}" not in str(getattr(messages[-1], "content", messages[-1])):
                raise RuntimeError(f"Missing tool feedback after move {turns}")
            turns += 1
            if turns > len(_TARGETS):
                return AssistantMessage(content="done")
            x, y, z = _TARGETS[turns - 1]
            call = {
                "id": f"move-{turns}",
                "name": "goto_xyzr",
                "type": "function",
                "arguments": json.dumps({"x": x, "y": y, "z": z}),
            }
            return AssistantMessage(content="", tool_calls=[call])

    model = Model(
        model_client_config=ModelClientConfig(client_provider=OfflineClient.__client_name__),
        model_config=ModelRequestConfig(model_name="mock", temperature=0, max_tokens=64),
    )
    config = RobotAgentConfig(
        model=model,
        workspace=str(workspace),
        execution={"mode": "stepagent", "stepagent": {"mode": "tool"}},
        modules={"visual_feedback": {"enabled": False}, "tracing": {"enabled": False}},
        logging={"level": "WARNING", "openjiuwen_level": "WARNING"},
    )
    arm = MockArmEnv()
    arm.capabilities = frozenset({"motion.cartesian"})
    session = RobotSession(env=arm, api=Arm(arm), name="benchmark")
    config.prepare_session(session)
    elapsed = []
    with session:
        startup_ms = (perf_counter_ns() - args.worker_start_ns) / 1e6
        for _ in range(1 + args.warmup + args.iterations):
            turns = 0
            moves.clear()
            arm.reset()
            start = perf_counter_ns()
            result = run_robot_task(session, "Move to both targets in order.", config)
            duration = (perf_counter_ns() - start) / 1e6
            _validate_task(result, moves, turns)
            elapsed.append(duration)

    return {
        "cold_start_ms": startup_ms,
        **_latencies(elapsed, args.warmup),
        "peak_rss_kib": _peak_rss_kib(),
        "tool_moves_per_task": moves,
        "model_turns_per_task": turns,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "interpreter": sys.executable,
        "python_version": platform.python_version(),
        "symbiosis_path": jiuwensymbiosis.__file__,
        "symbiosis_version": _version(jiuwensymbiosis),
        "core_module": module,
        "core_path": sys.modules[package].__file__,
        "core_version": _version(sys.modules[package]),
        "native_extension": native,
    }


def _run(backend, executable, args):
    script = Path(__file__).resolve()
    # Keep relative import roots valid when isolating each worker's logs and workspace.
    paths = [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    paths.insert(0, str(script.parent.parent))
    env = dict(os.environ, SYMBIOSIS_CORE_BACKEND=backend, PYTHONPATH=os.pathsep.join(paths))
    with tempfile.TemporaryDirectory(prefix="symbiosis-benchmark-") as directory:
        cmd = [
            executable,
            str(script),
            "--backend",
            backend,
            "--warmup",
            str(args.warmup),
            "--iterations",
            str(args.iterations),
            "--worker-start-ns",
            str(perf_counter_ns()),
        ]
        # Core startup may print to stdout. Read only the worker's result file.
        try:
            proc = subprocess.run(cmd, cwd=directory, env=env, stdout=subprocess.DEVNULL, timeout=args.timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{backend} benchmark exceeded {args.timeout} seconds") from exc
        if proc.returncode:
            raise RuntimeError(f"{backend} benchmark failed (exit {proc.returncode})")
        return json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))


def _write_report(report, stream):
    """Emit the same JSON document to the CLI and the optional report file."""
    json.dump(report, stream, indent=2)
    stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["python", "rust", "both"], default="both")
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
    parser.add_argument("--rust-bin", type=Path, default=Path(sys.executable))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=300, help="Time limit in seconds per Core process")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker-start-ns", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations < 1 or args.timeout < 1:
        parser.error("--warmup must be non-negative and --iterations and --timeout must be positive")
    if args.worker_start_ns is not None:
        result = _measure(args, Path.cwd())
        Path("result.json").write_text(json.dumps(result), encoding="utf-8")
        return

    backends = {}
    for name, executable in (("python", args.python_bin), ("rust", args.rust_bin)):
        if args.backend in (name, "both"):
            backends[name] = _run(name, executable.absolute(), args)
    report = {
        "benchmark": "stepagent.two_moves",
        "warmup": args.warmup,
        "iterations": args.iterations,
        "backends": backends,
    }
    if len(backends) == 2:
        try:
            report["rust_over_python"] = {
                key: backends["rust"][key] / backends["python"][key]
                for key in ("cold_start_ms", "first_task_ms", "p50_ms", "p95_ms", "peak_rss_kib")
            }
        except KeyError as exc:
            raise RuntimeError(f"Missing benchmark metric: {exc}") from exc
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            _write_report(report, stream)
    _write_report(report, sys.stdout)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error

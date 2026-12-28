"""Executable import boundaries for Core and single-robot orchestration."""

import ast
import os
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
AGENT = "jiuwensymbiosis.agent"
ENTRIES = {
    "RobotSession",
    "RobotAgentConfig",
    "ModelSpec",
    "build_model",
    "build_robot_agent",
    "build_robot_agent_config",
    "run_robot_task",
    "run_fast_task",
}
EXTENSIONS = {
    "tools": {"Tool", "ToolCard", "LocalFunction", "ToolOutput"},
    "rails": {"AgentRail", "AbortError", "UserMessage"},
    "runtime": {"AgentRail", "model_response_text"},
    "simulators": {"LocalFunction", "ToolCard", "AgentRail", "AssistantMessage", "UserMessage"},
    # The workbench conversation's rail reads the rail context and checks the agent it built.
    "cli": {
        "force_finish_requested",
        "is_streaming_invocation",
        "model_response_text",
        "write_stream_chunk",
        "tool_calls_run_one_at_a_time",
    },
}
DEVICE = {"session", "cancel", "lifecycle"}
PUBLIC = {
    "cli": {"agent", "config", "session", "lifecycle", "trace_html", "abstractions", "live"},
    "runtime": {"agent", "cancel", "lifecycle", "session", "observation", "abstractions"},
    "tools": {"abstractions"},
    "rails": {"abstractions", "trace", "observation"},
    "adapters": DEVICE,
    "perception": DEVICE,
    "ros2": DEVICE,
    "voice": DEVICE,
    "simulators": {"agent", "config", "session", "abstractions"},
    "introspect": {"config"},
    "utils": {"config"},
    "__init__": {"agent", "session"},
    "_openjiuwen_logging": {"logging_bridge"},
}


def imports(tree, package):
    """Resolve from-imports, literal dynamic imports, aliases and lazy export tables."""
    dynamic = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, ""
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                if module == "importlib" and alias.name == "import_module":
                    dynamic.add(alias.asname or alias.name)
                yield node.lineno, module, alias.name
        elif isinstance(node, ast.Call) and node.args:
            method = getattr(node.func, "id", getattr(node.func, "attr", None))
            if method in dynamic and isinstance(node.args[0], ast.Constant):
                name = node.args[0].value
                if isinstance(name, str):
                    base = package
                    if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                        base = node.args[1].value or package
                    for keyword in node.keywords:
                        if keyword.arg == "package" and isinstance(keyword.value, ast.Constant):
                            base = keyword.value.value or package
                    yield node.lineno, resolve_name(name, base), ""
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
            getattr(target, "id", "") in {"_LAZY_ATTRIBUTES", "_LAZY_EXPORTS", "_EXPORTS"}
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        ):
            if isinstance(node.value, ast.Dict):
                for entry in node.value.values:
                    if (
                        isinstance(entry, ast.Tuple)
                        and len(entry.elts) == 2
                        and all(isinstance(x, ast.Constant) for x in entry.elts)
                    ):
                        yield entry.lineno, entry.elts[0].value, entry.elts[1].value
                    elif isinstance(entry, ast.Constant) and isinstance(entry.value, str):
                        yield entry.lineno, entry.value, ""


def violations(path, source):
    path = path.with_suffix("")
    owner = "cli" if path.parts[0] in {"jiuwensymbiosis_gui", "examples"} else path.parts[1]
    for line, module, name in imports(ast.parse(source), ".".join(path.parts[:-1])):
        target = f"{module}.{name}" if name else module
        msg = f"{path}.py:{line} imports {target}"
        if target.split(".")[0] in {"openjiuwen", "openjiuwen_py"}:
            if target.startswith("openjiuwen.harness"):
                yield "R1 " + msg
            elif path.as_posix() != "jiuwensymbiosis/agent/abstractions":
                yield "R2 " + msg
            continue
        if owner == "agent" or not (target == AGENT or target.startswith(AGENT + ".")):
            continue
        if path.as_posix() == "jiuwensymbiosis/rails/recovery" and module == AGENT + ".cancel":
            if name in {"bind_cancel_token", "current_cancel_token"}:
                continue  # PR3 binds the session token when invoking driver recovery hooks.
        if module == AGENT and name in ENTRIES:
            sub = "agent"
        elif (
            module == AGENT
            and owner == "__init__"
            and name in {"AgentRail", "LocalFunction", "Tool", "ToolCard", "ToolOutput"}
        ):
            sub = "agent"
        else:
            sub = target.removeprefix(AGENT).strip(".").split(".")[0] or "agent"
        if sub in {"harness", "builder", "run", "fast", "mock_model", "execution_config"}:
            yield "R4 " + msg
        elif sub not in PUBLIC.get(owner, set()):
            yield "R3 " + msg
        elif sub == "abstractions" and (module != AGENT + ".abstractions" or name not in EXTENSIONS[owner]):
            yield "R3 " + msg


def test_production_imports():
    errors = [
        error
        for root in ("jiuwensymbiosis", "jiuwensymbiosis_gui")
        for path in (ROOT / root).rglob("*.py")
        for error in violations(path.relative_to(ROOT), path.read_text(encoding="utf-8"))
    ]
    cli = Path("examples/run_task.py")
    errors.extend(violations(cli, (ROOT / cli).read_text(encoding="utf-8")))
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(
    ("path", "source", "rule"),
    [
        ("agent/run.py", "from openjiuwen import harness", "R1"),
        ("agent/config.py", "importlib.import_module('.harness', package='openjiuwen')", "R1"),
        ("agent/config.py", "_LAZY_EXPORTS: dict = {'Model': 'openjiuwen.core.model'}", "R2"),
        ("tools/builder.py", "from openjiuwen_py.tool import Tool", "R2"),
        ("runtime/worker.py", "from ..agent.abstractions import ReActAgent", "R3"),
        ("rails/x.py", "from ..agent.abstractions import LocalFunction", "R3"),
        ("tools/builder.py", "from jiuwensymbiosis.agent import builder", "R4"),
        ("cli.py", "from importlib import import_module as load\nload('.agent.fast', 'jiuwensymbiosis')", "R4"),
        ("__init__.py", "_LAZY_ATTRIBUTES = {'run': ('jiuwensymbiosis.agent.run', 'run_robot_task')}", "R4"),
    ],
)
def test_boundary_scanner(path, source, rule):
    (error,) = violations(Path("jiuwensymbiosis") / path, source)
    assert error.startswith(rule)


def test_public_facades():
    from jiuwensymbiosis import agent
    from jiuwensymbiosis.agent import abstractions

    assert set(agent.__all__) == ENTRIES
    assert set(abstractions.__all__) == set.union(*EXTENSIONS.values()) | {
        "AgentCard",
        "Model",
        "ModelClientConfig",
        "ModelRequestConfig",
    }
    for name in (*agent.__all__, "SkillUseRail", "SubAgentConfig", "ToolOutput", "create_deep_agent"):
        assert getattr(agent, name) is not None


def test_core_provenance():
    from jiuwensymbiosis.agent.abstractions import CORE_BACKEND, LogManager, Model, ReActAgent

    expected = {"python": "openjiuwen", "rust": "openjiuwen_py"}[CORE_BACKEND]
    for symbol in (Model, ReActAgent, LogManager):
        assert symbol.__module__.split(".")[0] == expected


@pytest.mark.parametrize("value", ["", "   ", "unsupported"])
def test_explicit_invalid_backend_does_not_fall_back(value):
    child = subprocess.run(
        [sys.executable, "-c", "import jiuwensymbiosis.agent.abstractions"],
        cwd=ROOT,
        env={**os.environ, "SYMBIOSIS_CORE_BACKEND": value},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode != 0
    assert "ValueError: Unsupported SYMBIOSIS_CORE_BACKEND=" in child.stderr


def test_rust_without_bindings_does_not_fall_back():
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['openjiuwen_py'] = None; import jiuwensymbiosis.agent.abstractions",
        ],
        cwd=ROOT,
        env={**os.environ, "SYMBIOSIS_CORE_BACKEND": " RuSt "},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode != 0
    assert "requires compatible openjiuwen-py bindings" in child.stderr


def test_contracts_without_external_harness():
    script = """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.startswith('openjiuwen.harness') or fullname == other:
            raise ModuleNotFoundError(fullname)
import os
other = 'openjiuwen' if os.environ.get('SYMBIOSIS_CORE_BACKEND', 'python').strip().lower() == 'rust' else 'openjiuwen_py'
sys.meta_path.insert(0,Block())
import jiuwensymbiosis.agent as agent
assert 'jiuwensymbiosis.agent.builder' not in sys.modules
assert 'jiuwensymbiosis.agent.abstractions' not in sys.modules
from jiuwensymbiosis.agent.config import RobotAgentConfig
import jiuwensymbiosis.skills as skills
assert set(skills.__all__).issubset(dir(skills))
assert "jiuwensymbiosis.skills.registry" not in sys.modules
import pytest
status = pytest.main(['-q','--tb=short','--show-capture=no','tests/unit_tests/agent/test_core_behavior_contracts.py'])
assert not any(m.startswith('openjiuwen.harness') for m in sys.modules)
sys.exit(status)
"""
    child = subprocess.run([sys.executable, "-c", script], cwd=ROOT, text=True, capture_output=True, timeout=120)
    assert child.returncode == 0, (child.stdout + child.stderr)[-5000:]

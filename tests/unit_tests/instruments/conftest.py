"""Collect independent instrument checks even on a robot-only installation."""

from importlib.util import find_spec

collect_ignore = []
if find_spec("jsonschema") is None:
    collect_ignore.extend(["direct", "execution", "mcp", "test_config.py"])
elif any(find_spec(name) is None for name in ("mcp", "httpx", "starlette", "anyio", "uvicorn")):
    collect_ignore.extend(["mcp", "execution/test_instrument_history.py"])
if find_spec("pip") is None:
    collect_ignore.append("direct/test_installation.py")

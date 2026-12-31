# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under Apache-2.0.

"""Check the instruments extra even when optional dependencies are absent."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def test_instruments_extra_declares_direct_and_mcp_dependencies():
    repo = Path(__file__).resolve().parents[3]
    project = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = {
        canonicalize_name(req.name): req
        for req in map(Requirement, project["optional-dependencies"]["instruments"])
        if req.marker is None or req.marker.evaluate({"extra": "instruments"})
    }
    assert {"jsonschema", "pyserial", "httpx", "anyio", "starlette", "mcp", "pydantic"} <= requirements.keys()
    pydantic = requirements["pydantic"].specifier
    assert "2.9" not in pydantic
    assert "2.10" in pydantic
    assert "3.0" not in pydantic

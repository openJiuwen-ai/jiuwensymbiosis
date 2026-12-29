"""Offline selection of exactly one instrument access implementation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from jiuwensymbiosis.adapters._common.config import parse_config


def _access(data: dict[str, Any]) -> str:
    if "adapter" in data or "adapters" in data:
        raise ValueError(
            "robot adapter selectors and multiple adapters are not supported by the standalone instrument CLI"
        )
    if any(key in data for key in ("instruments", "instrument_permissions", "instrument_mcp")):
        raise ValueError("legacy instrument fields must be migrated to instrument.access")
    values = data.get("instrument")
    if not isinstance(values, dict):
        raise ValueError("instrument must be a mapping")
    access = values.get("access")
    if not isinstance(access, str) or access not in {"direct", "mcp"}:
        raise ValueError("instrument.access must explicitly select direct or mcp")
    if access == "direct":
        if set(values) - {"access", "installation", "permissions"} or "installation" not in values:
            raise ValueError("direct access requires installation and accepts only direct fields")
    elif any(key in values for key in ("installation", "permissions")):
        raise ValueError("mcp access does not accept direct installation or permissions")
    if access == "mcp" and "physical_device_id" in data:
        raise ValueError("remote physical_device_id belongs under instrument, not the local root")
    return access


def _factory(access: str) -> Any:
    # Only the selected branch participates in parsing and construction.
    if access == "direct":
        from jiuwensymbiosis.instruments.direct.adapter_config import DirectConfig

        return DirectConfig
    from jiuwensymbiosis.instruments.mcp.config import InstrumentMCPConfig

    return InstrumentMCPConfig


@dataclass(frozen=True)
class InstrumentConfig:
    access: str
    selected: Any

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstrumentConfig:
        access = _access(data)
        return cls(access, _factory(access).from_dict(data))

    @classmethod
    def from_yaml(cls, path: str | Path) -> InstrumentConfig:
        source = Path(path).expanduser().resolve()
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected an instrument configuration mapping")
        access = _access(data)
        factory = _factory(access)
        if access == "mcp":
            return cls(access, factory.from_dict(factory.normalize_source(data, source.parent)))
        return cls(access, parse_config(factory, data, source_dir=source.parent)[1])

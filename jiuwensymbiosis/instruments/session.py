"""Single offline instrument builder; InstrumentExecutor owns admission and execution."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

from jiuwensymbiosis.instruments.config import InstrumentConfig


def resource_keys(cfg: InstrumentConfig) -> tuple[str, ...]:
    if cfg.access == "direct":
        from jiuwensymbiosis.instruments.direct.providers import device_resources

        keys = set()
        for profile in cfg.selected.installation["devices"]:
            physical, endpoint = device_resources(profile)
            if endpoint.startswith("serial:") and endpoint in keys:
                raise ValueError("multiple devices cannot own the same serial port")
            keys.update((physical, endpoint))
        return tuple(sorted(keys))
    from jiuwensymbiosis.instruments.mcp.config import resource_keys as remote_resources

    return remote_resources(cfg.selected)


def build_instrument_session(cfg: InstrumentConfig) -> Any:
    if cfg.access == "direct":
        from jiuwensymbiosis.instruments.direct.session import InstrumentSession

        return InstrumentSession(
            cfg.selected.installation, permissions=cfg.selected.permissions, name=cfg.selected.name
        )
    from jiuwensymbiosis.instruments.mcp.session import InstrumentMCPSession

    return InstrumentMCPSession(cfg.selected)


@dataclass(frozen=True)
class InstrumentBinding:
    binding_id: str
    resources: tuple[str, ...]
    _effective_config: InstrumentConfig
    _serial_identities: dict
    _actions: dict[str, tuple[str, tuple[str, ...]]]

    def for_steps(self, steps, principal):
        """Resolve the entire direct plan offline, before reserving any hardware."""
        names = {step["op"] for step in steps}
        if self._effective_config.access == "mcp":
            from .common.naming import tool_name

            cfg = self._effective_config.selected
            allowed = {tool_name(cfg.physical_device_id, t.name) for t in cfg.tools if principal in t.principals}
            if not names.issubset(allowed):
                raise PermissionError("unknown or unauthorized remote instrument action")
            return self
        allowed = self._effective_config.selected.permissions.get(principal, ())
        if not names.issubset(allowed) or not names.issubset(self._actions):
            raise PermissionError("unknown or unauthorized instrument action")
        selected = {self._actions[name][0] for name in names}
        keys = {key for name in names for key in self._actions[name][1]}
        cfg = deepcopy(self._effective_config)
        installation = cfg.selected.installation
        installation["devices"] = [p for p in installation["devices"] if p["physical_device_id"] in selected]
        return replace(self, resources=tuple(sorted(keys)), _effective_config=cfg)

    def build_session(self):
        session = build_instrument_session(deepcopy(self._effective_config))
        if self._effective_config.access == "direct":
            session.serial_identities = self._serial_identities.copy()
        return session


def prepare_binding(path):
    cfg = InstrumentConfig.from_yaml(path)
    identities = {}
    actions = {}
    resources = resource_keys(cfg)
    if cfg.access == "direct":
        from .direct.mapped import serial_identity

        # Freeze device ownership once. An unused port may disappear later.
        for action in build_instrument_session(cfg).action_bindings():
            if not set(action.resource_keys).issubset(resources):
                raise ValueError("instrument endpoint changed during deployment")
            actions[action.contract.name] = (action.device_id, action.resource_keys)

        for profile in cfg.selected.installation["devices"]:
            port = profile["connection"].get("port")
            if port:
                identities[profile["device_id"]] = serial_identity(port)
    return InstrumentBinding(
        hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True, allow_nan=False).encode()).hexdigest(),
        resources,
        cfg,
        identities,
        actions,
    )

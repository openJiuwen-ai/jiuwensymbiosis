"""Single-robot orchestration. Load independently of the result contract."""

from importlib import import_module

_EXPORTS = {
    "RobotReActAgent": "robot_agent",
    "create_agent": "robot_agent",
    "SkillUseRail": "skill_rail",
    "SubAgentConfig": "subagent",
}


__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)

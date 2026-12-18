# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Task and builder entry points, with lazy compatibility exports."""

from importlib import import_module

__all__ = [
    "RobotSession",
    "RobotAgentConfig",
    "ModelSpec",
    "build_model",
    "build_robot_agent",
    "build_robot_agent_config",
    "run_robot_task",
    "run_fast_task",
]

_EXPORTS = {
    "AgentCard": "jiuwensymbiosis.agent.abstractions",
    "AgentRail": "jiuwensymbiosis.agent.abstractions",
    "LocalFunction": "jiuwensymbiosis.agent.abstractions",
    "Model": "jiuwensymbiosis.agent.abstractions",
    "ModelClientConfig": "jiuwensymbiosis.agent.abstractions",
    "ModelRequestConfig": "jiuwensymbiosis.agent.abstractions",
    "SkillUseRail": "jiuwensymbiosis.agent.harness",
    "SubAgentConfig": "jiuwensymbiosis.agent.harness",
    "Tool": "jiuwensymbiosis.agent.abstractions",
    "ToolCard": "jiuwensymbiosis.agent.abstractions",
    "ToolOutput": "jiuwensymbiosis.agent.abstractions",
    "create_deep_agent": "jiuwensymbiosis.agent.harness",
    "build_robot_agent": "jiuwensymbiosis.agent.builder",
    "build_robot_agent_config": "jiuwensymbiosis.agent.builder",
    "ROBOT_PROMPT_TEMPLATE": "jiuwensymbiosis.agent.config",
    "DiagnosisConfig": "jiuwensymbiosis.agent.config",
    "ExecutionConfig": "jiuwensymbiosis.agent.config",
    "FastAgentConfig": "jiuwensymbiosis.agent.config",
    "LoggingConfig": "jiuwensymbiosis.agent.config",
    "ModelSpec": "jiuwensymbiosis.agent.config",
    "ModulesConfig": "jiuwensymbiosis.agent.config",
    "RobotAgentConfig": "jiuwensymbiosis.agent.config",
    "SkillRecallConfig": "jiuwensymbiosis.agent.config",
    "StepAgentConfig": "jiuwensymbiosis.agent.config",
    "SwitchConfig": "jiuwensymbiosis.agent.config",
    "TracingConfig": "jiuwensymbiosis.agent.config",
    "TrackingConfig": "jiuwensymbiosis.agent.config",
    "build_model": "jiuwensymbiosis.agent.config",
    "run_fast_task": "jiuwensymbiosis.agent.run",
    "run_robot_task": "jiuwensymbiosis.agent.run",
    "RobotSession": "jiuwensymbiosis.agent.session",
    "ExecutionTrace": "jiuwensymbiosis.agent.trace",
    "StepAwareTraceEventSink": "jiuwensymbiosis.agent.trace",
    "TraceEntry": "jiuwensymbiosis.agent.trace",
    "TraceEventSink": "jiuwensymbiosis.agent.trace",
    "TraceRail": "jiuwensymbiosis.agent.trace",
    "clear_proxy_env": "jiuwensymbiosis.utils.proxy",
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), "create_agent" if name == "create_deep_agent" else name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())

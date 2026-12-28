"""Simulator policy tools outside the shared action vocabulary."""

from __future__ import annotations

import asyncio

from jiuwensymbiosis.agent.abstractions import LocalFunction, ToolCard
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.api.state import apply_effects

from ..jumper.api import JumperApi
from .env import SimulationEnv


def simulation_tools(api: BaseRobotApi) -> list[LocalFunction]:
    """Use the existing Agent extension point for simulator-only operations."""
    from ...common.policy_actions import ACTIONS as POLICY_ACTIONS
    from ...common.policy_actions import validate_action

    env = api.env
    if not isinstance(env, SimulationEnv) or not env.low_level.actions_enabled:
        return []
    driver = env.low_level

    def tool(name: str) -> LocalFunction:
        action = POLICY_ACTIONS[name]

        async def invoke(**params) -> dict:
            values = validate_action(name, params)
            if name == "jump" and isinstance(api, JumperApi):
                return await asyncio.to_thread(api.jump)
            driver.require_motion()
            api.memory.invalidate_locations("simulation policy action may move the body or camera")
            api.memory.self_state = apply_effects(api.memory.self_state, invalidates=("body.home",))
            api.invalidate_sensing_cache()
            return await asyncio.to_thread(driver.policy_action, name, **values)

        description = f"{action.label}。执行当前仿真机器人的官方策略，等待动作结果。"
        if name == "jump":
            description = (
                "仅在 Jumper 仿真中执行一次官方固定轨迹跳跃，等待实测离地、落地和停稳。"
                "先看头部相机、停车并显式张开当前夹爪；不接受高度或距离参数。"
                "取消会等待当前腾空落地，不启动下一次跳跃。结果包含 ok、settled、airborne 和 reason。"
            )
        elif name == "ref_free_jump":
            description = "运行 Jumper 独立发布的无参考跳跃策略。仅在实测离地、落地和停稳后确认成功。"
        elif name == "sprint_2m":
            description = (
                "普通脚 Microduck 使用官方短跑策略沿起始朝向前进。先用头部相机确认前方有足够空间。"
                "停稳后返回实测前向位移 forward_displacement_m（米），达到至少 2 米才返回 ok=true。"
                "需要跑更远时按用户要求分段调用，每段停稳后重新取图确认前方。"
                "若返回 sprint_short，请报告实际位移和未跑够两米，结束本次短跑。"
            )
        elif name in {"kick_left", "kick_right"}:
            description += (
                "先用头部相机确认场景里的球，再根据视野移动或转向，让球进入相应脚的踢球范围。"
                "该动作在当前位置起脚，只有实际碰到球且球明显移动才算成功。"
                "若返回 kick_unconfirmed，停车后重新取图，根据球的位置调整摆位。"
            )
        return LocalFunction(
            card=ToolCard(
                name=name,
                description=description,
                input_params=action.parameters.model_json_schema(),
            ),
            func=invoke,
        )

    # Shared open_gripper / close_gripper already own their ActionSpec and payload effects.
    return [tool(name) for name in driver.policy_actions if name in POLICY_ACTIONS and name != "set_gripper"]

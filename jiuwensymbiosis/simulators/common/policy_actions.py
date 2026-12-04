"""Input contracts for simulation-only controls, shared by the worker, tools and workbench."""

from __future__ import annotations

from dataclasses import dataclass
from math import radians
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class NoParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Claw(NoParameters):
    side: Literal["left", "right"] = "left"


class Gripper(Claw):
    closed: bool = False


class ClawAperture(Claw):
    opening: float = Field(default=1, ge=0, le=1, description="夹爪开度，0 闭合，1 完全张开")


class ArmPose(Claw):
    pose: Literal["rest", "thumb_up", "thumb_down", "web_up"] = "rest"


class FiveFootStep(Claw):
    direction: Literal[
        "forward",
        "backward",
        "left",
        "right",
        "turn_left",
        "turn_right",
        "pitch_down",
        "pitch_up",
        "roll_left",
        "roll_right",
        "twist_left",
        "twist_right",
    ]
    duration_s: float = Field(default=1, gt=0, le=3)


class JumperPosture(NoParameters):
    pitch: float = Field(default=0, ge=-radians(20), le=radians(20), description="俯仰 rad，正值低头")
    roll: float = Field(default=0, ge=-radians(15), le=radians(15), description="横滚 rad")
    twist: float = Field(default=0, ge=-radians(30), le=radians(30), description="躯干扭转 rad")
    height: float = Field(default=0.10647, ge=0.07, le=0.15, description="机身高度 m")


class DuckHead(NoParameters):
    neck_pitch: float = Field(default=0, ge=-1.1, le=1.1, description="颈部俯仰 rad")
    head_pitch: float = Field(default=0, ge=-1.1, le=1.1, description="头部俯仰 rad")
    head_yaw: float = Field(default=0, ge=-1.4, le=1.4, description="头部偏航 rad")
    head_roll: float = Field(default=0, ge=-0.31, le=0.31, description="头部横滚 rad")


class DuckBody(NoParameters):
    x: float = Field(default=0, ge=-0.02, le=0.02, description="前后偏移 m")
    y: float = Field(default=0, ge=-0.02, le=0.02, description="横向偏移 m")
    z: float = Field(default=0, ge=-0.03, le=0.03, description="高度偏移 m")
    roll: float = Field(default=0, ge=-radians(30), le=radians(30), description="横滚 rad")
    pitch: float = Field(default=0, ge=-radians(30), le=radians(30), description="俯仰 rad")
    yaw: float = Field(default=0, ge=-radians(30), le=radians(30), description="偏航 rad")


class Skate(NoParameters):
    forward: float = Field(default=0.6, ge=-0.5, le=0.6, description="前进速度 m/s，负值制动")
    heading: float = Field(default=0, ge=-1, le=1, description="航向偏差 rad")
    duration_s: float = Field(default=1, gt=0, le=5)


class Mouth(NoParameters):
    opening: float = Field(default=0, ge=0, le=1, description="喙部开度，0 闭合，1 完全张开")


class Rolls(NoParameters):
    repetitions: int = Field(default=1, ge=1, le=10, description="连续前滚翻次数")


@dataclass(frozen=True)
class PolicyAction:
    label: str
    parameters: type[NoParameters] = NoParameters
    wait_s: float = 100.0


ACTIONS = {
    "dance_crab": PolicyAction("螃蟹舞", wait_s=600.0),
    "dance_brazilian": PolicyAction("巴西舞", wait_s=600.0),
    "dance_maze": PolicyAction("迷宫舞", wait_s=600.0),
    "dance_dream_wings": PolicyAction("梦的翅膀", wait_s=600.0),
    "dance_waist": PolicyAction("扭腰舞", wait_s=600.0),
    "gesture_hello": PolicyAction("挥手问好", wait_s=600.0),
    "gesture_bow": PolicyAction("鞠躬", wait_s=600.0),
    "gesture_paw": PolicyAction("伸爪", wait_s=600.0),
    "gesture_salute": PolicyAction("敬礼", wait_s=600.0),
    "jump": PolicyAction("固定轨迹跳跃"),
    "ref_free_jump": PolicyAction("无参考跳跃"),
    "set_gripper": PolicyAction("开合夹爪", Gripper),
    "claw_aperture": PolicyAction("指定夹爪开度", ClawAperture),
    "claw_pose": PolicyAction("五足支撑·前臂姿态", ArmPose),
    "claw_step": PolicyAction("五足支撑·移动或倾身", FiveFootStep),
    "stow_claw": PolicyAction("收回已张开的夹爪"),
    "jumper_posture": PolicyAction("调整躯干姿态", JumperPosture),
    "mouth": PolicyAction("开合鸟喙", Mouth),
    "sprint_2m": PolicyAction("向前跑两米"),
    "hill_climb_1m5": PolicyAction("爬坡步态"),
    "sock_heist_6m": PolicyAction("走停挑战步态"),
    "roller_sprint_2m": PolicyAction("轮滑短跑步态"),
    "roller_gait": PolicyAction("使用标准轮滑步态"),
    "got_a_talent": PolicyAction("才艺秀·官方二十秒坐立编舞"),
    "head_pose": PolicyAction("转动颈部和头部", DuckHead),
    "body_pose": PolicyAction("调整身体姿态", DuckBody),
    "sit": PolicyAction("坐下"),
    "stand": PolicyAction("站起"),
    "recover_stance": PolicyAction("跌倒后起身"),
    "ground_pick": PolicyAction("低头啄取地面并站起"),
    "kick_left": PolicyAction("左脚踢球"),
    "kick_right": PolicyAction("右脚踢球"),
    "roulade": PolicyAction("前滚翻", Rolls),
    "velstand_gait": PolicyAction("使用 velstand 行走和站立"),
    "classic_gait": PolicyAction("使用经典行走和站立策略"),
    "roller_crouch": PolicyAction("轮滑俯身滑行"),
    "roller_skate": PolicyAction("轮滑前进、转向或制动", Skate),
}


def validate_action(kind: str, values: dict) -> dict:
    if not isinstance(kind, str) or kind not in ACTIONS:
        raise ValueError("Unsupported simulation policy action")
    return ACTIONS[kind].parameters.model_validate(values).model_dump()


def action_controls(names) -> list[dict]:
    return [
        {"name": name, "label": ACTIONS[name].label, "parameters": ACTIONS[name].parameters.model_json_schema()}
        for name in names
    ]


def action_wait_s(kind: str) -> float:
    # The longest published recording is 235.68 s. Allow real-time playback and slower rendering.
    return ACTIONS[kind].wait_s if kind in ACTIONS else 100.0


def action_description(name: str) -> str:
    action = ACTIONS[name]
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
    return description

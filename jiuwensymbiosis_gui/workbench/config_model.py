# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""任务配置的单一真源:dict ↔ YAML 文本 ↔ 分组表单 的双向绑定。

设计原则(见实现计划"任务配置页"):不是每个命令行参数都做成一行控件。常用
设置按类别分组放进统一表单;其余字段用"原始 YAML"编辑器兜底。dict 是单一真
源,YAML 编辑器是它的序列化视图,表单控件按 ``FieldSpec.path`` 绑定到 dict 的
点分路径。

本模块纯逻辑(不依赖 Qt),便于单元测试往返一致性与校验。
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import yaml

from jiuwensymbiosis.limits import DEFAULT_MAX_STEP_MM

__all__ = [
    "FieldSpec",
    "FIELD_GROUPS",
    "ROBOT_PARAM_FIELDS",
    "DETECTOR_FIELDS",
    "field_groups_for_body",
    "field_groups_for_config",
    "hardware_settings",
    "camera_settings",
    "GROUP_ORDER",
    "ConfigModel",
    "CHAT_MIN_STEP_MM",
    "chat_step_limit",
]

# Smallest ``gui.chat_max_step_mm`` the form and the check below accept; unset, the rail's own default
# (``DEFAULT_MAX_STEP_MM``, from a module that loads no rail) applies.
CHAT_MIN_STEP_MM = 1.0

FieldKind = Literal["text", "str", "int", "float", "bool", "choice"]

# 分组顺序(表单左侧小导航按此顺序展示)。
GROUP_ORDER: tuple[str, ...] = ("基础", "执行方式", "安全与反馈", "机器人参数", "视觉服务", "模型")


def hardware_settings(data: dict[str, Any]) -> dict[str, Any]:
    """Return the mapping the adapter will read, without creating a new layer that hides flat settings."""
    env = data.get("env")
    cfg = env.get("cfg") if isinstance(env, dict) else None
    nested = cfg.get("low_level") if isinstance(cfg, dict) else None
    return nested if isinstance(nested, dict) and nested else data


def _hardware_fields(hardware: dict[str, Any], adapter: str | None, key: str) -> tuple[tuple[dict[str, Any], str], ...]:
    """Resolve the same hardware keys for form edits and tool preflight."""
    camera = hardware.get("camera")
    if adapter == "so101" and isinstance(camera, dict):
        from jiuwensymbiosis.adapters.so101.config import CAMERA_FIELD_ALIASES

        alias = CAMERA_FIELD_ALIASES.get(key)
        if alias and alias in camera:
            grouped = (camera, alias)
            return ((hardware, key), grouped) if key in hardware else (grouped,)
    return ((hardware, key),)


def camera_settings(hardware: dict[str, Any], adapter: str) -> tuple[str | None, str | None]:
    """Serial and calibration path for the tool pages, before a session is built."""
    serial_node, serial_key = _hardware_fields(hardware, adapter, "camera_serial")[0]
    calib_node, calib_key = _hardware_fields(hardware, adapter, "calib_path")[0]
    serial = serial_node.get(serial_key)
    if adapter == "piper":
        from jiuwensymbiosis.adapters.piper.config import PiperConfig

        serial = PiperConfig.resolve_camera_serial(hardware)
    return serial, calib_node.get(calib_key)


@dataclass(frozen=True)
class FieldSpec:
    """一个可编辑配置项的声明。

    Attributes:
        path: 在配置 dict 中的点分路径,例如 ``env.cfg.prompt``。
        label: 中文标签。
        kind: 控件类型(决定 GUI 用哪种输入控件)。
        group: 所属分组(见 ``GROUP_ORDER``)。
        choices: ``kind="choice"`` 时的 ``(底层值, 显示短语)`` 对;界面显示短语,
            存回 dict 的是底层值。
        help: 一句话说明(悬停提示)。
        default: 字段缺省值(路径不存在时表单显示它;应与框架真实默认一致)。
        min_value / max_value: 数字类字段(int/float)的上下限,喂给 ``ui.number`` 的
            ``min`` / ``max`` —— 上下箭头步进不会越界(如温度限 [0, 2])。
        step: 数字类字段每次步进的增量(缺省走控件默认 1;如温度用 0.1)。
        on_value / off_value: ``kind="bool"`` 时若给出,复选框存的不是 True/False
            而是这两个值(如 execution.mode 的 ``"fastagent"`` / ``"stepagent"``)。
    """

    path: str
    label: str
    kind: FieldKind
    group: str
    choices: tuple[tuple[str, str], ...] = ()
    help: str = ""
    default: Any = None
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    on_value: Any = None
    off_value: Any = None


# 常用设置的分组表单。刻意只挑"用户常改、能看懂"的字段;其余走原始 YAML。
# 各字段 default 与框架真实默认一致,使界面显示 = 实际运行行为。
FIELD_GROUPS: tuple[FieldSpec, ...] = (
    # -- 基础 --
    FieldSpec("env.cfg.prompt", "任务指令", "text", "基础", help="留空则用内置默认指令。"),
    # -- 执行方式 --
    FieldSpec(
        "agent.execution.stepagent.mode",
        "智能体模式",
        "choice",
        "执行方式",
        choices=(
            ("hybrid", "自动选择"),
            ("tool", "自主调用工具完成任务"),
            ("code", "自主构建 python 程序完成任务"),
        ),
        default="hybrid",
    ),
    FieldSpec(
        "agent.execution.stepagent.max_iterations",
        "最大步数",
        "int",
        "执行方式",
        help="智能体循环的上限步数。",
        default=15,
        min_value=1,
    ),
    FieldSpec(
        "agent.modules.skills.enabled",
        "启用技能工作流",
        "bool",
        "执行方式",
        help="开启后由 skill 文档驱动任务流程。",
        default=False,
    ),
    FieldSpec(
        "agent.execution.mode",
        "快速模式(fastagent)",
        "bool",
        "执行方式",
        help=("开启快速模式后，会在开始时用一次 LLM 规划出整条动作序列并直接执行。"),
        default="fastagent",
        on_value="fastagent",
        off_value="stepagent",
    ),
    # -- 安全与反馈 --
    FieldSpec(
        "agent.modules.safety.enabled",
        "运动前边界检查",
        "bool",
        "安全与反馈",
        help="移动前校验 Z 下限与 XY 工作空间。",
        default=True,
    ),
    FieldSpec(
        "agent.modules.recovery.enabled",
        "失败自动回零",
        "bool",
        "安全与反馈",
        help="动作失败时自动回到安全位姿并松开末端。",
        default=True,
    ),
    FieldSpec(
        "agent.modules.visual_feedback.enabled",
        "每步拍照校验",
        "bool",
        "安全与反馈",
        help="每次动作后拍一帧供模型核验。",
        default=True,
    ),
    FieldSpec(
        "agent.modules.tracing.enabled",
        "记录执行轨迹",
        "bool",
        "安全与反馈",
        help="记录每步用于「历史」页回放。",
        default=False,
    ),
    FieldSpec(
        "gui.chat_max_step_mm",
        "对话单次运动上限(mm)",
        "float",
        "安全与反馈",
        help=(
            "「对话」页单次运动调用(goto_xyzr/goto_pose/move_direction)最多让末端移动多远,超出即拒绝;"
            "被拒绝后这一句话里的运动一律拒绝,等操作员确认、说下一句话。关节运动不受距离上限约束。"
        ),
        default=DEFAULT_MAX_STEP_MM,
        min_value=CHAT_MIN_STEP_MM,
        step=10.0,
    ),
    # -- 机器人参数(共享:所有本体通用的部署开关) --
    FieldSpec(
        "gui.disable_vision",
        "禁用视觉服务",
        "bool",
        "机器人参数",
        help="运行和对话时禁用检测器。Piper 和 SO-101 同时关闭相机，Cruzr 连接时仍会预热相机。",
        default=False,
    ),
    # -- 模型 --
    FieldSpec("model.model_name", "模型名称", "str", "模型"),
    FieldSpec("model.api_base", "服务端点", "str", "模型", help="不要包含 /chat/completions。"),
    FieldSpec("model.api_key", "API Key", "str", "模型", help="留空表示端点无需鉴权。"),
    FieldSpec("model.temperature", "采样温度", "float", "模型", min_value=0.0, max_value=2.0, step=0.1),
)


# 「机器人参数」组按本体切换 —— 不同本体的可编辑旋钮不同(piper 有 move_speed/工具偏置;
# so101 有串口/安全门禁/相机标定)。共享组(基础/执行方式/安全与反馈/模型)对所有本体一致,
# 只挑"用户常改、能看懂"的字段;进阶字段(如速度/到位策略)一律走「原始 YAML」兜底。default
# 与各适配器 Config 真实默认一致,使界面显示 = 实际运行。

ROBOT_PARAM_FIELDS: dict[str, tuple[FieldSpec, ...]] = {
    "piper": (
        FieldSpec(
            "env.cfg.low_level.move_speed", "运动速度", "int", "机器人参数", help="真机上建议从小值起步。", default=50
        ),
        # 夹爪四项的上下限与驱动连接前的校验一致(adapters/piper/lowlevel.py),越界的值连接时会被拒绝。
        FieldSpec(
            "env.cfg.low_level.gripper_open_mm",
            "夹爪开度(mm)",
            "float",
            "机器人参数",
            help="须大于 0 且不超过夹爪实际行程,否则张开永远报不到位。",
            default=70.0,
            min_value=0.001,  # 驱动要求 > 0;控件精度 0.001
        ),
        FieldSpec(
            "env.cfg.low_level.gripper_effort",
            "夹爪力度",
            "int",
            "机器人参数",
            help="0.001 N·m,1 到 5000;读数约在 2000 封顶,更大的力度不会夹得更紧。",
            default=1000,
            min_value=1,
            max_value=5000,
        ),
        FieldSpec(
            "env.cfg.low_level.gripper_close_speed_mm_s",
            "夹爪合拢速度(mm/s)",
            "float",
            "机器人参数",
            help="合爪时命令按此速度匀速降到 0。",
            default=40.0,
            min_value=10.0,
            max_value=100.0,
        ),
        FieldSpec(
            "env.cfg.low_level.gripper_settle_s",
            "夹爪到位等待(s)",
            "float",
            "机器人参数",
            help="宽度命令到位、合爪后等手指静止读数的最长等待;不低于 0.3。",
            default=0.8,
            min_value=0.3,
        ),
        FieldSpec(
            "env.cfg.low_level.tool_offset_mm",
            "工具偏置(mm)",
            "float",
            "机器人参数",
            help="末端工具相对法兰的长度。",
            default=135.8,
        ),
        FieldSpec(
            "env.cfg.low_level.camera_serial",
            "相机序列号",
            "str",
            "机器人参数",
            help="腕部 RealSense 序列号。环境变量 CAMERA_SERIAL 优先，原始 YAML 中的显式 null 会禁用相机。",
        ),
    ),
    "so101": (
        FieldSpec(
            "env.cfg.low_level.port", "串口设备", "str", "机器人参数", help="LeRobot SOFollower 串口,如 /dev/ttyUSB0。"
        ),
        FieldSpec(
            "env.cfg.low_level.safety_validated",
            "已通过真机安全验收",
            "bool",
            "机器人参数",
            help="仅在示教安全 home、收紧软限位并低速验收后才勾选;否则真机连接会 fail-closed 拒绝。",
            default=False,
        ),
        FieldSpec(
            "env.cfg.low_level.home_use_init_pose",
            "启动位姿作 home",
            "bool",
            "机器人参数",
            help="勾选后 connect 时把当前关节角记作 home(免手填 home_joints_deg,并豁免安全门禁)。",
            default=True,
        ),
        FieldSpec(
            "env.cfg.low_level.z_min_safe_mm",
            "Z 安全下限(mm)",
            "float",
            "机器人参数",
            help="控制帧 Z 向硬下限,低于它的运动会被拦截。",
            default=30.0,
        ),
        FieldSpec(
            "env.cfg.low_level.camera_serial",
            "相机序列号",
            "str",
            "机器人参数",
            help="桌面 eye-to-hand RealSense 序列号，留空则不启用相机。",
        ),
        FieldSpec(
            "env.cfg.low_level.calib_path",
            "手眼标定文件",
            "str",
            "机器人参数",
            help="eye-to-hand 手眼标定 JSON(含 T_base_cam)路径,相对本配置文件目录或绝对路径。",
        ),
        FieldSpec(
            "env.cfg.low_level.grasp_top_surface_enabled",
            "顶面抓取点(实验)",
            "bool",
            "机器人参数",
            help=(
                "开启后抓取点取自掩码点云的顶面(base +Z)外接盒中心,而非 mask 2D 质心那一个像素;"
                "斜视相机不再把物体正面中央当抓取点。"
            ),
            default=False,
        ),
        FieldSpec(
            "env.cfg.low_level.grasp_top_band_mm",
            "顶面带厚度(mm)",
            "float",
            "机器人参数",
            help="顶面下多少 mm 内算「可夹顶面」;仅在「顶面抓取点」开启时生效。",
            default=15.0,
            min_value=0.0,
        ),
    ),
}


# 检测器(GroundingDINO+SAM2)模型项。本体无关(piper/so101 共用同一检测器),仅当配置的
# api_servers 里确有检测器项时才追加(见 field_groups_for_config)。路径用虚拟前缀 detector.*,
# 由 ConfigModel.get/set 路由到 api_servers 检测器项(列表内嵌,普通点分路径进不去)。default
# 与 DetectorServerConfig 默认一致。
DETECTOR_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        "detector.gdino_model_id",
        "GroundingDINO 模型",
        "str",
        "视觉服务",
        help=("填写 HuggingFace repo id 或本地目录，填写 repo id 时自动加载本地快照"),
        default="IDEA-Research/grounding-dino-base",
    ),
    FieldSpec(
        "detector.sam2_model_id",
        "SAM2 模型",
        "str",
        "视觉服务",
        help=("填写 HuggingFace repo id 或本地目录，填写 repo id 时自动加载本地快照"),
        default="facebook/sam2.1-hiera-large",
    ),
)

DETECTOR_MODE_FIELD = FieldSpec(
    "detector.mode",
    "视觉服务模式",
    "choice",
    "视觉服务",
    choices=(("disabled", "关闭"), ("remote", "远程 HTTP"), ("local", "本地模型（可选）")),
    default="disabled",
)
REMOTE_DETECTOR_FIELDS = (
    FieldSpec("detector.endpoint.url", "服务地址", "str", "视觉服务", default="http://127.0.0.1:8114"),
    FieldSpec(
        "detector.endpoint.request_timeout_s", "请求总超时（秒）", "float", "视觉服务", default=30.0, min_value=0.1
    ),
)
LOCAL_DETECTOR_FIELDS = DETECTOR_FIELDS + (
    FieldSpec("detector.device", "推理设备", "str", "视觉服务", default="cuda"),
    FieldSpec("detector.port", "本地服务端口", "int", "视觉服务", default=8114, min_value=1, max_value=65535),
    FieldSpec("detector.startup_timeout_s", "模型启动超时（秒）", "float", "视觉服务", default=300.0, min_value=0.1),
)


def chat_step_limit(config_data: dict[str, Any]) -> float:
    """StepReachRail's cap from ``gui.chat_max_step_mm`` (mm), or its default; a bad value is an error.

    The value is a number of at least :data:`CHAT_MIN_STEP_MM`, the same range the form offers.
    """
    cap = _explicit_chat_step(config_data)
    return DEFAULT_MAX_STEP_MM if cap is None else cap


def _explicit_chat_step(config_data: dict[str, Any]) -> float | None:
    """The configured cap, checked; ``None`` when the YAML sets none.

    A ``gui`` block that is not a mapping is an error rather than "unset": silently falling back
    to the default would widen a safety cap the operator meant to narrow.
    """
    gui = config_data.get("gui")
    if gui is None:
        return None
    if not isinstance(gui, dict):
        raise ValueError(f"gui 必须是映射（键值对），当前为 {type(gui).__name__}")
    value = gui.get("chat_max_step_mm")
    if value is None:
        return None
    message = f"gui.chat_max_step_mm 必须是不小于 {CHAT_MIN_STEP_MM:.0f} 的毫米数，当前为 {value!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(message)
    try:
        cap = float(value)
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(cap) or cap < CHAT_MIN_STEP_MM:
        raise ValueError(message)
    return cap


def field_groups_for_body(body_key: str) -> tuple[FieldSpec, ...]:
    """返回某本体配置页的完整字段:共享组 + 该本体的「机器人参数」组(未知本体则只有共享组)。"""
    return FIELD_GROUPS + ROBOT_PARAM_FIELDS.get(body_key, ())


def _fast_agent_field_visible(spec: FieldSpec, model: ConfigModel) -> bool:
    """fastagent 模式下隐藏 stepagent 专属字段;visual_feedback 仅在显式开启时保留。"""
    if spec.path.startswith("agent.execution.stepagent."):
        return False
    if spec.path == "agent.modules.visual_feedback.enabled":
        return model.get(spec.path) is True
    return True


def field_groups_for_config(body_key: str, model: ConfigModel) -> tuple[FieldSpec, ...]:
    """本体字段组;仅当配置含检测器项时追加「视觉服务」组(纯运动任务不显示模型项)。"""
    fields = field_groups_for_body(body_key) + (DETECTOR_MODE_FIELD,)
    if model.detector_mode() == "remote":
        fields += REMOTE_DETECTOR_FIELDS
    elif model.detector_mode() == "local":
        fields += (
            tuple(
                replace(spec, path=spec.path.replace("detector.", "detector.local.")) for spec in LOCAL_DETECTOR_FIELDS
            )
            if "detector" in model.data
            else LOCAL_DETECTOR_FIELDS
        )
    if model.get("agent.execution.mode", "fastagent") == "fastagent":
        fields = tuple(spec for spec in fields if _fast_agent_field_visible(spec, model))
    return fields


_MISSING = object()
_DETECTOR_PREFIX = "detector."
_HARDWARE_PREFIX = "env.cfg.low_level."


class ConfigModel:
    """一份任务配置的可编辑封装;dict 为单一真源。

    表单按 ``FieldSpec.path`` 读写这里的点分路径;"原始 YAML"标签页则整体
    ``to_yaml()`` / ``replace_from_yaml()``。两者共享同一个 ``data``。
    """

    def __init__(self, data: dict[str, Any] | None = None, *, agent_defaults: dict[str, Any] | None = None) -> None:
        """初始化配置;提供任务默认值时,先合并再校验 Agent 设置。"""
        self.fallback_adapter: str | None = None
        self.data: dict[str, Any] = dict(data) if isinstance(data, dict) else {}
        if agent_defaults is not None:
            self.apply_agent_defaults(agent_defaults)
        elif "agent" in self.data:
            from jiuwensymbiosis.agent.config import RobotAgentConfig

            RobotAgentConfig.from_dict(self.data["agent"])

    # ------------------------------------------------------------- 构造
    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, agent_defaults: dict[str, Any] | None = None) -> ConfigModel:
        """从内存 dict 构造。"""
        return cls(data, agent_defaults=agent_defaults)

    @classmethod
    def from_yaml_text(cls, text: str, *, agent_defaults: dict[str, Any] | None = None) -> ConfigModel:
        """从 YAML 构造并合并任务默认值;格式或 Agent 配置无效时抛 ``ValueError``。"""
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"YAML 解析失败:{exc}") from exc
        if parsed is None:
            parsed = {}
        if not isinstance(parsed, dict):
            raise ValueError("配置顶层必须是一个映射(键值对),而不是列表或标量。")
        try:
            return cls(parsed, agent_defaults=agent_defaults)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Agent 配置无效：{exc}") from exc

    # ------------------------------------------------------------- 点分路径读写
    def _field_targets(self, path: str) -> tuple[tuple[dict[str, Any], str], ...]:
        """Keep form IDs stable while editing the layer the adapter actually reads."""
        if not path.startswith(_HARDWARE_PREFIX) or not self.data:
            return ((self.data, path),)
        hardware = hardware_settings(self.data)
        key = path.removeprefix(_HARDWARE_PREFIX)
        return _hardware_fields(hardware, self.data.get("adapter", self.fallback_adapter), key)

    def get(self, path: str, default: Any = None) -> Any:
        """按点分路径读取;任一层缺失则返回 ``default``。

        ``detector.<字段>`` 是虚拟路径,路由到 ``api_servers`` 里的检测器项(按 ``_target_``
        识别),让表单能读列表内嵌的检测器字段而不暴露列表下标。
        """
        if path == "detector.mode":
            return self.detector_mode()
        if path.startswith(_DETECTOR_PREFIX) and "detector" not in self.data:
            entry = self._detector_entry()
            if entry is None:
                return default
            if path == "detector.endpoint.url":
                return entry.get("url") or f"http://{entry.get('host', '127.0.0.1')}:{entry.get('port', 8114)}"
            return entry.get(path.removeprefix(_DETECTOR_PREFIX), default)
        node: Any
        node, path = self._field_targets(path)[0]
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def set(self, path: str, value: Any) -> None:
        """按点分路径写入,自动创建中间字典。

        ``detector.<字段>`` 虚拟路径写进 ``api_servers`` 检测器项(复用 ``patch_detector``);
        检测器项不存在时为无操作(表单仅在存在时才渲染这些字段)。
        """
        if path == "detector.mode":
            self._set_detector_mode(value)
            return
        if path.startswith("detector.endpoint.") and "detector" not in self.data:
            self._set_detector_mode("remote")
        if path.startswith(_DETECTOR_PREFIX) and "detector" not in self.data:
            self.patch_detector(**{path.removeprefix(_DETECTOR_PREFIX): value})
            return
        targets = self._field_targets(path)
        node, path = targets[0]
        if len(targets) == 2:
            # So101Config accepts duplicate spellings only while their values agree.
            camera, alias = targets[1]
            if node[path] != camera[alias]:
                raise ValueError(f"{path} 与 camera.{alias} 取值冲突，请在原始 YAML 中保留一项。")
            camera[alias] = value
        keys = path.split(".")
        for key in keys[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                child = {}
                node[key] = child
            node = child
        node[keys[-1]] = value

    def apply_agent_defaults(self, defaults: dict[str, Any]) -> None:
        """Fill missing leaves, validate the combined settings, then publish them.

        Each source may provide only part of a module dependency. Keep explicit
        values (including null) and leave the original untouched on failure.
        """
        from jiuwensymbiosis.agent.config import RobotAgentConfig

        if not isinstance(defaults, dict):
            raise TypeError("agent_defaults must be a mapping")
        candidate = copy.deepcopy(self.data)

        def fill(target: dict[str, Any], fallback: dict[str, Any]) -> None:
            for key, value in fallback.items():
                if key not in target:
                    target[key] = copy.deepcopy(value)
                elif isinstance(target[key], dict) and isinstance(value, dict):
                    fill(target[key], value)

        if defaults:
            fill(candidate, {"agent": defaults})
        RobotAgentConfig.from_dict(candidate.get("agent"))
        self.data = candidate

    def patch_detector(self, **fields: Any) -> bool:
        """把检测器字段(如 ``gdino_model_id`` / ``hf_endpoint``)写进 ``api_servers`` 里的检测器项。

        供运行页的一键修复把改动**沉淀进配置**(便于导出 / 另存为新任务);运行期本身另由
        环境变量立即生效。检测器项按 ``_target_`` 含 ``gdino`` 识别。返回是否写入成功。
        """
        canonical = self.data.get("detector")
        if isinstance(canonical, dict):
            if canonical.get("mode") != "local":
                return False
            canonical.setdefault("local", {}).update(
                {key: value for key, value in fields.items() if key != "hf_endpoint"}
            )
            return True
        entry = self._detector_entry()
        if entry is None:
            return False
        entry.update(fields)
        return True

    def _detector_entry(self) -> dict[str, Any] | None:
        """定位 ``api_servers`` 里的检测器项(按 ``_target_`` 含 grounding_dino/gdino 识别)。"""
        return next((entry for _, entry in self._detector_entries()), None)

    def _detector_entries(self) -> list[tuple[list[Any], dict[str, Any]]]:
        """Locate legacy detectors together with their owning service lists."""
        env = self.data.get("env")
        cfg = env.get("cfg") if isinstance(env, dict) else None
        nested_servers = cfg.get("api_servers") if isinstance(cfg, dict) else None
        found = []
        for servers in (self.data.get("api_servers"), nested_servers):
            if not isinstance(servers, list):
                continue
            for entry in servers:
                target = str(entry.get("_target_", "")).lower() if isinstance(entry, dict) else ""
                if "grounding_dino" in target or "gdino" in target:
                    found.append((servers, entry))
        return found

    def has_detector(self) -> bool:
        """配置是否含检测器项(决定配置页是否显示「视觉服务」组)。"""
        return self.detector_mode() != "disabled"

    def detector_mode(self) -> str:
        """Read deployment intent without constructing clients or probing models."""
        canonical = self.data.get("detector")
        if isinstance(canonical, dict):
            return str(canonical.get("mode", "disabled"))
        legacy = self._detector_entry()
        if legacy is None:
            return "disabled"
        return "local" if legacy.get("spawn", True) else "remote"

    def local_detector(self) -> dict[str, Any] | None:
        """Mutable local model settings; remote configurations never expose these."""
        if self.detector_mode() != "local":
            return None
        canonical = self.data.get("detector")
        if isinstance(canonical, dict):
            local = canonical.setdefault("local", {})
            return local if isinstance(local, dict) else None
        return self._detector_entry()

    def _set_detector_mode(self, mode: str) -> None:
        if mode not in {"disabled", "remote", "local"}:
            raise ValueError("视觉服务模式必须为 disabled、remote 或 local")
        canonical = self.data.get("detector")
        if not isinstance(canonical, dict):
            from jiuwensymbiosis.perception.config import parse_detector_config

            canonical = asdict(parse_detector_config(self.data))
            for servers, legacy in self._detector_entries():
                servers.remove(legacy)
        new: dict[str, Any] = {"mode": mode}
        if "max_frame_age_s" in canonical:
            new["max_frame_age_s"] = canonical["max_frame_age_s"]
        if mode == "remote":
            new["endpoint"] = canonical.get("endpoint") or {
                "url": "http://127.0.0.1:8114",
            }
        elif mode == "local":
            new["local"] = canonical.get("local") or {}
        self.data["detector"] = new

    # ------------------------------------------------------------- YAML 视图
    def to_yaml(self) -> str:
        """序列化为 YAML 文本(保留中文,不排序键)。"""
        return str(yaml.safe_dump(self.data, allow_unicode=True, sort_keys=False, default_flow_style=False))

    def replace_from_yaml(self, text: str) -> None:
        """用 YAML 文本整体替换 ``data``;非法时抛 ``ValueError`` 且不改动原数据。"""
        other = ConfigModel.from_yaml_text(text)
        self.data = other.data

    # ------------------------------------------------------------- 表单绑定
    def field_value(self, spec: FieldSpec) -> Any:
        """取某个表单字段当前值,缺失时回落到 ``spec.default``。"""
        val = self.get(spec.path, _MISSING)
        if val is _MISSING:
            if spec.path.startswith("agent."):
                from jiuwensymbiosis.agent.config import RobotAgentConfig

                try:
                    effective = RobotAgentConfig.from_dict(self.data.get("agent")).to_dict()
                    node = effective
                    for key in spec.path.removeprefix("agent.").split("."):
                        node = node[key]
                    return node
                except (KeyError, TypeError, ValueError):
                    return spec.default
            return spec.default
        return val

    # ------------------------------------------------------------- 校验
    def validate_agent(self) -> None:
        """Reject invalid agent settings before any execution or connection."""
        from jiuwensymbiosis.agent.config import RobotAgentConfig
        from jiuwensymbiosis.runtime import runtime_agent_block

        RobotAgentConfig.from_dict(runtime_agent_block(self.data)).validate(for_execution=True)

    def validate(self) -> list[str]:
        """返回一组人类可读的告警(不阻断运行,供界面提示)。"""
        warnings: list[str] = []
        try:
            self.validate_agent()
        except (TypeError, ValueError) as exc:
            warnings.append(f"Agent 配置无效：{exc}")
        if "detector" in self.data or self._detector_entry() is not None:
            from jiuwensymbiosis.perception.config import parse_detector_config

            try:
                parse_detector_config(self.data)
            except (TypeError, ValueError) as exc:
                warnings.append(f"视觉服务配置无效：{exc}")
        try:
            _explicit_chat_step(self.data)
        except ValueError as exc:
            warnings.append(f"对话配置无效：{exc}")
        speed = self.get("env.cfg.low_level.move_speed")
        if isinstance(speed, int | float) and not (0 < speed <= 100):
            warnings.append(f"运动速度 {speed} 超出常规范围 (0, 100]。")
        temp = self.get("model.temperature")
        if isinstance(temp, int | float) and not (0.0 <= temp <= 2.0):
            warnings.append(f"采样温度 {temp} 超出常规范围 [0, 2]。")
        return warnings

# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Generic task runner (jiuwensymbiosis) — one entry for every robot + task.

Pick the robot with ``--config`` (the YAML's ``adapter:`` field selects the
adapter from the registry; ``--robot`` overrides). Give the task at run time
with ``--query "..."`` or ``--voice`` — the **task is not in the config**.
Nothing here is task- or robot-specific, so a new task is a new ``--query`` and
a new robot is a new ``--config`` — no new Python file.

Default execution is ``fastagent`` (declared in the shipped configs): one LLM
call compiles the task (+ the capability-generic SKILL.md files) into an action
sequence, then it runs with no per-step LLM. Pass ``--stepagent`` for the
per-step LLM path (single-step debugging / verification); ``--mock`` implies it.

Usage::

    jiuwensymbiosis-run --config configs/cruzr/cruzr.yaml --query "把箱子搬到桌上"
    jiuwensymbiosis-run --config configs/piper/piper.yaml   --query "把瓶子放到左边"

For a dry run without hardware or a real LLM (piper only), pass ``--mock``.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import uuid
from contextlib import AbstractContextManager
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import yaml

from jiuwensymbiosis.utils.proxy import clear_proxy_env  # noqa: E402 - call it before the package imports below

clear_proxy_env()

from jiuwensymbiosis import RobotSession, run_robot_task  # noqa: E402 - after clear_proxy_env() (proxy hygiene)
from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig  # noqa: E402 - after clear_proxy_env() (proxy hygiene)
from jiuwensymbiosis.agent.session import RunCancelled  # noqa: E402
from jiuwensymbiosis.api.outcome_result import outcome_failure_reason, preflight_failure  # noqa: E402
from jiuwensymbiosis.api.outcome_spec import OutcomeSpec, env_preflight_error, load_outcome, outcome_data  # noqa: E402
from jiuwensymbiosis.contracts import MotionResult  # noqa: E402 - after proxy cleanup
from jiuwensymbiosis.env.final_state import Environment  # noqa: E402
from jiuwensymbiosis.utils.logging import get_logger  # noqa: E402 - after proxy cleanup

logger = get_logger("jiuwensymbiosis.cli.run_task")


def _load_yaml(path: Path) -> dict[str, Any]:
    """加载 YAML 配置文件并返回字典。"""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _robot_session_builders() -> dict[str, Any]:
    """适配器注册表：机器人名 → 会话构建器（暴露 ``.from_yaml(path)``）。

    支持多机器人的关键：新增一款机器人只需在此注册一条。机器人由 config 的 ``adapter:``
    字段选中（``--robot`` 覆盖），其余代码无需改动。
    """
    from jiuwensymbiosis.adapters.cruzr import build_cruzr_session
    from jiuwensymbiosis.adapters.piper import build_piper_session
    from jiuwensymbiosis.adapters.so101 import build_so101_session

    return {"piper": build_piper_session, "cruzr": build_cruzr_session, "so101": build_so101_session}


def _resolve_robot(args: argparse.Namespace, raw: dict[str, Any]) -> str:
    """机器人身份：``--robot`` > config 顶层 ``adapter:`` > piper（向后兼容）。"""
    robot = args.robot or raw.get("adapter") or "piper"
    if args.mock and robot != "piper":
        raise ValueError(f"--mock 仅支持 Piper，当前选择了 {robot!r}。未连接设备。")
    return robot


def _build_session(args: argparse.Namespace, raw: dict[str, Any]) -> RobotSession:
    """构建 RobotSession：piper 的 --mock 用 MockArmEnv 干跑，否则按机器人从注册表加载。"""
    robot = _resolve_robot(args, raw)
    if args.mock:
        from jiuwensymbiosis.api.actions import (
            CLOSE_GRIPPER,
            GET_GRASP_INFO_SIMPLE,
            GET_HOME_POSE,
            GET_POSE,
            GOTO_XYZR,
            HOME,
            OPEN_GRIPPER,
            PIXEL_TO_BASE_XYZ,
            implements,
        )
        from jiuwensymbiosis.api.base import BaseRobotApi
        from jiuwensymbiosis.api.defaults import motion_result
        from jiuwensymbiosis.env.mock import MockArmEnv

        class _MockPiperApi(BaseRobotApi):
            """无硬件环境下的 Piper 机械臂模拟 API。

            每个方法都绑定共享动作词表里的一条契约，和真实适配器同形——mock 换掉的
            只是「怎么做」，不是「做什么」。运动回执来自模拟环境的执行后状态。
            """

            # Narrow the base ``env`` (BaseRobotEnv) to the mock subtype so the
            # selftest tools can see ``move`` / ``set_suction`` / ``home_pose``.
            env: MockArmEnv

            # 模拟本体没有反馈通道：声明「指令成功即证据」。真实本体请实现
            # is_grasp_confirmed 或在结果里返回 grasp_confirmed/contact 字段，
            # 见 adapter-reference 的抓取证据小节。
            trust_command_grasp = True

            @implements(GET_POSE)
            def get_pose(self) -> dict:
                """获取当前位姿。"""
                return self.env.get_observation().pose or {}

            @implements(GET_HOME_POSE)
            def get_home_pose(self) -> dict:
                """获取初始位姿。"""
                return self.env.home_pose

            def _motion_result(self, target: dict[str, float]) -> MotionResult:
                # MockArmEnv applies the exact target synchronously and TIP == flange.
                # Read back state without invoking a second model-visible tool.
                try:
                    pose = self.env.get_flange_pose()
                    actual = {"x": pose.x, "y": pose.y, "z": pose.z, "r": pose.r}
                    if not all(math.isfinite(value) for value in actual.values()):
                        raise ValueError("non-finite mock pose")
                except RunCancelled:
                    raise
                except Exception:
                    return motion_result(goal_reached=None, evidence="unknown", dispatched=True)
                reached = all(actual.get(key) == value for key, value in target.items())
                return motion_result(
                    goal_reached=reached,
                    evidence="simulated",
                    actual_pose=actual,
                    dispatched=None if reached else True,
                )

            @implements(HOME)
            def home(self) -> MotionResult:
                """回到初始位并核对模拟位姿。"""
                self.env.home()
                return self._motion_result(self.env.home_pose)

            @implements(GOTO_XYZR)
            def goto_xyzr(
                self, x: float, y: float, z: float, r: float | None = None, orientation_policy: str = "top_down"
            ) -> MotionResult:
                """移动到指定坐标 (x, y, z, r)。"""
                self.env.move(x, y, z, r)
                target = {"x": x, "y": y, "z": z}
                if r is not None:
                    target["r"] = r
                return self._motion_result(target)

            @implements(CLOSE_GRIPPER)
            def close_gripper(self, force_n: float | None = None) -> dict:
                """关闭夹爪（模拟吸合）。"""
                self.env.set_suction(True)
                return {"ok": True, "state": "closed"}

            @implements(OPEN_GRIPPER)
            def open_gripper(self, width_mm: float = 70.0) -> dict:
                """打开夹爪（模拟释放）。"""
                self.env.set_suction(False)
                return {"ok": True, "state": "open"}

            @implements(GET_GRASP_INFO_SIMPLE)
            def get_grasp_info_simple(self, object_name: str) -> dict:
                """获取抓取目标的位姿信息（返回模拟值）。"""
                hp = self.env.home_pose
                return {
                    "ok": True,
                    "position": [hp["x"] + 30, hp["y"], hp["z"] - 200],
                    "score": 0.9,
                    "pixel_uv": [320, 240],
                    "depth_m": 0.20,
                }

            @implements(PIXEL_TO_BASE_XYZ)
            def pixel_to_base_xyz(self, u: float, v: float, depth_m: float) -> dict:
                """将像素坐标 + 深度转换为基坐标系下的三维坐标（返回模拟值）。"""
                hp = self.env.home_pose
                return {"x": hp["x"] + 30, "y": hp["y"], "z": hp["z"] - 200}

        env = MockArmEnv()
        api = _MockPiperApi(env)
        return RobotSession(env=env, api=api, name="piper_mock", environment="mock")

    builders = _robot_session_builders()
    build = builders.get(robot)
    if build is None:
        raise ValueError(f"unknown robot {robot!r}; registered: {sorted(builders)}")
    return cast(RobotSession, build.from_yaml(args.config))


def _build_model_spec(raw: dict[str, Any], args: argparse.Namespace) -> ModelSpec:
    """从 YAML 配置和 CLI 参数构建 ModelSpec，CLI 参数优先级高于配置文件。"""
    spec_data = raw.get("model") or {}
    spec = ModelSpec(**spec_data) if spec_data else ModelSpec()
    if args.server_url:
        spec.api_base = args.server_url.rstrip("/").removesuffix("/chat/completions")
    if args.model:
        spec.model_name = args.model
    # Key priority: --api-key > $OPENJIUWEN_API_KEY > YAML model.api_key.
    if args.api_key:
        spec.api_key = args.api_key
    elif os.environ.get("OPENJIUWEN_API_KEY"):
        spec.api_key = os.environ["OPENJIUWEN_API_KEY"]
    return spec


def _resolve_query(raw: dict[str, Any], args: argparse.Namespace) -> str:
    """解析用户任务：优先 --query，其次 YAML 里可选的 prompt（一般不存在）；都没有返回空串。

    config 不再内置任务——任务由 --query 或 --voice 在运行时给出。返回空串时由调用方
    （main）要求用户提供，不再默默跑一个默认任务。
    """
    if args.query:
        return cast(str, args.query)
    body = (raw.get("env", {}).get("cfg", {}) or {}).get("prompt")
    if body:
        return cast(str, body)
    return ""


def _voice_enabled(args: argparse.Namespace) -> bool:
    """是否进入语音模式（显式 --voice，或给了一次性文本/音频输入）。"""
    return bool(args.voice or args.voice_text or args.voice_audio_file)


def _log_failure_summary(result: Any) -> None:
    """Keep structured task/step failures visible without dumping their payloads."""
    if not isinstance(result, dict) or result.get("ok") is not False:
        return
    steps = result.get("steps")
    failed_steps = (
        [step for step in steps if isinstance(step, dict) and step.get("ok") is False]
        if isinstance(steps, list)
        else []
    )
    for step in failed_steps:
        logger.error(
            "Agent failed at step %s (%s): %s",
            step.get("i", "?"),
            step.get("op", "unknown"),
            step.get("reason") or step.get("error_code") or "reason unavailable",
        )
    reason = result.get("reason") or result.get("error_code")
    if reason or not failed_steps:
        logger.error("Agent failed: %s", reason or "reason unavailable")


def _result_answer(result: Any) -> str | None:
    """Return a task answer or a compact successful fastagent summary."""
    if isinstance(result, str):
        return result or None
    if not isinstance(result, dict):
        return None
    for key in ("output", "content"):
        answer = result.get(key)
        if isinstance(answer, str) and answer:
            return answer
    steps_done = result.get("steps_done")
    if result.get("ok") is True and type(steps_done) is int and steps_done >= 0:
        return f"任务完成，共执行 {steps_done} 步"
    return None


def _run_voice(
    session: RobotSession,
    agent_cfg: RobotAgentConfig,
    conv_id: str,
    raw: dict[str, Any],
    args: argparse.Namespace,
) -> dict:
    """语音模式：把 VoiceLoop 的 on_command 回调接到 run_robot_task。

    语音层是机器人无关的；这里是它与框架的唯一接缝（文本进、反馈出）。换 N2 时只换
    session，本函数不变。详见 design/remote-vision-and-speech.md#voice-flow。
    """
    import numpy as np

    from jiuwensymbiosis.voice import (
        FileAudioSource,
        FixedASRBackend,
        VoiceConfig,
        VoiceLoop,
        result_to_speech,
    )

    voice_cfg = VoiceConfig.from_dict(raw.get("voice"))
    if args.tts:
        voice_cfg.tts_backend = args.tts
    if args.asr_device:
        if voice_cfg.asr_backend != "funasr":
            raise ValueError("--asr-device only applies to an explicitly selected local FunASR backend")
        voice_cfg.asr_device = args.asr_device
    if voice_cfg.tts_module_path:
        module_path = Path(voice_cfg.tts_module_path).expanduser()
        if not module_path.is_absolute():
            voice_cfg.tts_module_path = str((Path(args.config).resolve().parent / module_path).resolve())
    if args.no_wake:
        voice_cfg.wake_enabled = False
    logger.info(
        "  voice : wake=%s(%s) asr=%s@%s tts=%s",
        voice_cfg.wake_word,
        "on" if voice_cfg.wake_enabled else "off",
        voice_cfg.asr_backend,
        voice_cfg.asr_device,
        voice_cfg.tts_backend,
    )

    def on_command(text: str) -> str:
        logger.info("[voice] 已收到指令，开始执行")
        logger.debug("[voice] 指令 → agent: %s", text)
        result = run_robot_task(session, text, agent_cfg, conversation_id=conv_id)
        _log_failure_summary(result)
        logger.debug("[voice] Agent result details: %s", result)
        reply = result_to_speech(result)
        if not (isinstance(result, dict) and result.get("ok") is False):
            reply = _result_answer(result) or reply
        logger.debug("[voice] agent → 反馈: %s", reply)
        if reply:
            print(reply, flush=True)
        return reply

    # 一次性文本/音频用 mock/file 注入；否则用配置里的实时麦克风后端。
    asr = audio = None
    one_shot = False
    if args.voice_text is not None:
        asr = FixedASRBackend([args.voice_text])
        audio = FileAudioSource([np.ones(480, dtype=np.int16)])  # 占位音频；FixedASR 忽略内容
        one_shot = True
    elif args.voice_audio_file is not None:
        audio = FileAudioSource([args.voice_audio_file], max_audio_duration_s=voice_cfg.max_audio_duration_s)
        one_shot = True

    with VoiceLoop(voice_cfg, on_command, asr=asr, audio=audio) as loop:
        if one_shot or args.voice_once:
            cmd = loop.run_once()
            if cmd:
                loop.handle_command(cmd)
            else:
                logger.info("[voice] 未得到有效指令（--voice-text 需含唤醒词，或加 --no-wake）")
            loop.wait()
            return {"ok": True, "mode": "voice", "one_shot": True}
        loop.run_forever()
    return {"ok": True, "mode": "voice"}


class _PreflightRefused(Exception):
    """Leave the admission context before reporting rejection, so blocked cleanup wins."""

    def __init__(self, result: dict[str, object]) -> None:
        super().__init__(result["reason"])
        self.result = result


def _load_target(path: Path) -> OutcomeSpec:
    if path.suffix.lower() not in (".json", ".yaml", ".yml"):
        raise ValueError("--outcome 仅接受 .json、.yaml 或 .yml 文件")
    return load_outcome(
        path.read_text(encoding="utf-8"), file_format="json" if path.suffix.lower() == ".json" else "yaml"
    )


def main(argv: list[str] | None = None, *, resource_manager=None) -> int:
    """通用任务入口：按 config 的 adapter 建会话，用 --query 给任务，执行并输出结果。"""
    p = argparse.ArgumentParser(description="Generic task runner (jiuwensymbiosis).")
    p.add_argument("--config", required=True, help="Path to a robot config YAML (its adapter: field picks the robot).")
    p.add_argument("--query", help='User task, e.g. --query "把箱子搬到桌上". The task is not in the config.')
    p.add_argument(
        "--outcome",
        type=Path,
        metavar="PATH",
        help="单次文本任务的验收条件（JSON 或 YAML）。环境不支持请求的终态测量或仿真真值时，执行前拒绝。",
    )
    p.add_argument(
        "--server-url",
        default=None,
        help="Override the LLM endpoint base URL from the YAML (without /chat/completions).",
    )
    p.add_argument("--model", default=None, help="Override the model name from the YAML.")
    p.add_argument(
        "--api-key",
        default=None,
        help=("Override the LLM API key (overrides YAML model.api_key)."),
    )
    p.add_argument(
        "--mock",
        action="store_true",
        help="Use MockArmEnv and an offline model for Piper (implies --stepagent). Other adapters exit before binding.",
    )
    p.add_argument(
        "--robot",
        default=None,
        help="Override the config's adapter: field (registry key: piper / so101 / cruzr).",
    )
    p.add_argument(
        "--stepagent",
        action="store_true",
        help="Force execution.mode=stepagent (per-step LLM) for debugging. "
        "Default: execution.mode from config (fastagent when omitted).",
    )
    p.add_argument(
        "--no-skill",
        action="store_true",
        help="Disable skill knowledge; fastagent composes actions directly.",
    )
    p.add_argument(
        "--mode",
        choices=["tool", "code", "hybrid"],
        default=None,
        help="Agent mode: tool-calling, code-as-action, or both.",
    )
    p.add_argument("--no-visual-feedback", action="store_true", help="Override config: disable VisualFeedbackRail.")
    # --- fastagent tuning (real-time servo tracking at track_detect steps) ---
    p.add_argument(
        "--control-hz",
        type=float,
        default=None,
        help="fastagent: servo control-loop rate (Hz). Start low on the Piper (firmware EndPoseCtrl).",
    )
    p.add_argument(
        "--servo-step-mm",
        type=float,
        default=None,
        help="fastagent: max linear move per servo tick (mm, slew limit).",
    )
    p.add_argument("--max-iter", type=int, default=None)
    p.add_argument(
        "--workspace",
        default=None,
        help=(
            "Agent workspace directory (default: ~/.jiuwensymbiosis/{session_name}_workspace/). "
            "Priority: --workspace > $JIUWENSYMBIOSIS_WORKSPACE > settings.json > default."
        ),
    )
    p.add_argument("--debug", action="store_true")
    # --- voice mode (语音前端；详见 design/remote-vision-and-speech.md#voice-flow) ---
    p.add_argument(
        "--voice",
        action="store_true",
        help="语音模式：麦克风→唤醒词「九问九问」→ASR→agent→TTS，持续监听(Ctrl-C 退出)。"
        "需显式配置 voice.asr.backend；远程语音安装 .[remote,voice-io]，本地 FunASR 另装 .[voice-local]。",
    )
    p.add_argument(
        "--voice-text",
        default=None,
        help="语音模式一次性：直接注入这段转写文本(不需麦克风/funasr)，走完整唤醒→派发流程。",
    )
    p.add_argument(
        "--voice-audio-file",
        default=None,
        help="语音模式一次性：对单声道 WAV 使用配置的远程或本地 ASR，跑一次。",
    )
    p.add_argument("--voice-once", action="store_true", help="语音模式只监听一次麦克风指令后退出。")
    p.add_argument("--no-wake", action="store_true", help="语音模式关闭唤醒词，整句当指令。")
    p.add_argument(
        "--tts", choices=["null", "chattts", "remote"], default=None, help="语音模式覆盖 TTS 后端；参数由配置提供。"
    )
    p.add_argument("--asr-device", default=None, help="语音模式覆盖 ASR 设备(cuda:0/cpu)。")
    args = p.parse_args(argv)

    if args.outcome is None:
        return _run_cli(args, resource_manager, None)
    if any((args.voice, args.voice_text is not None, args.voice_audio_file is not None, args.voice_once)):
        print("--outcome 仅用于单次文本任务，不能与语音模式同时使用。", file=sys.stderr)
        return 2
    try:
        return _run_cli(args, resource_manager, _load_target(args.outcome))
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2


def _run_cli(args: argparse.Namespace, resource_manager: Any, target: OutcomeSpec | None) -> int:
    cfg_path = Path(args.config).resolve()
    raw = _load_yaml(cfg_path)
    try:
        robot = _resolve_robot(args, raw)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    overrides: dict[str, Any] = {"execution": {}, "modules": {}, "logging": {}}
    if args.mock or args.stepagent:
        overrides["execution"]["mode"] = "stepagent"
    step = {}
    for name, value in (("mode", args.mode), ("max_iterations", args.max_iter)):
        if value is not None:
            step[name] = value
    if step:
        overrides["execution"]["stepagent"] = step
    if args.workspace is not None:
        overrides["workspace"] = args.workspace
    if args.no_skill:
        overrides["modules"]["skills"] = {"enabled": False}
    if args.no_visual_feedback:
        overrides["modules"]["visual_feedback"] = {"enabled": False}
    if args.debug:
        overrides["logging"]["level"] = "DEBUG"
    servo = {}
    if args.control_hz is not None:
        servo["control_hz"] = args.control_hz
    if args.servo_step_mm is not None:
        servo["max_lin_step_mm"] = args.servo_step_mm
    if servo:
        overrides["execution"]["fastagent"] = {"tracking": {"servo": servo}}
    agent_cfg = RobotAgentConfig.from_dict(raw.get("agent"), overrides=overrides)
    agent_cfg.validate(for_execution=True)

    # 任务不在 config 里：非语音模式必须由 --query 给出；语音模式由说话给出。
    query = _resolve_query(raw, args)
    if not _voice_enabled(args) and not query.strip():
        print(
            '未提供任务：config 不内置任务。请用 --query "..." 给出要执行的任务，'
            "或用 --voice / --voice-text / --voice-audio-file 由语音给出。",
            file=sys.stderr,
        )
        return 2

    agent_cfg.logging.configure()
    binding = None
    try:
        if args.mock:
            # This path uses MockArmEnv and does not touch physical resources.
            session = _build_session(args, raw)
        else:
            from jiuwensymbiosis.runtime.bindings import prepare_binding

            effective_config = {**raw, "adapter": robot}
            binding = prepare_binding(cfg_path, config_snapshot=effective_config, workspace=args.workspace)
    except ImportError as exc:
        logger.error("failed to import the %r adapter (%s).", robot, exc)
        return 2
    spec = _build_model_spec(raw, args)

    agent_cfg.model_spec = spec
    if args.mock:
        from jiuwensymbiosis.agent.config import build_mock_model

        agent_cfg.model = build_mock_model()
    exec_mode = agent_cfg.execution.mode

    logger.info("=== jiuwensymbiosis task runner ===")
    logger.info("  robot : %s", robot)
    logger.info("  config: %s", cfg_path)
    logger.info(
        "  exec  : %s",
        "fastagent (compile-once, no per-step LLM)" if exec_mode == "fastagent" else "stepagent (per-step LLM)",
    )
    logger.info("  model : %s @ %s", spec.model_name, spec.api_base)
    logger.debug("  query : %s", query)
    logger.info("")

    def configure(active: RobotSession) -> None:
        agent_cfg.prepare_session(active)
        if target is not None:
            environment: Environment = getattr(active, "environment", "unknown")
            code = env_preflight_error(target, environment=environment, env=getattr(active, "env", None))
            if code:
                raise _PreflightRefused(
                    preflight_failure(target, run_id=uuid.uuid4().hex, environment=environment, code=code)
                )

    session_scope: AbstractContextManager[RobotSession]
    mock_session = None
    execution_error = None
    try:
        if binding is None:
            configure(session)
            session_scope = session
            mock_session = session
        else:
            from jiuwensymbiosis.runtime.admission import admitted_session

            session_scope = admitted_session(
                binding,
                resource_manager=resource_manager,
                operation="cli-task",
                configure_session=configure,
                # CLI and environment model settings aren't in the binding's configuration.
                redact_config={"model": asdict(spec)},
            )
        with session_scope as session:
            conv_id = f"task-{uuid.uuid4().hex[:8]}"
            if _voice_enabled(args):
                result = _run_voice(session, agent_cfg, conv_id, raw, args)
            else:
                options = {"outcome": outcome_data(target)} if target is not None else {}
                result = run_robot_task(session, query, agent_cfg, conversation_id=conv_id, **options)
    except _PreflightRefused as exc:
        result = exc.result
    except (KeyboardInterrupt, RunCancelled, asyncio.CancelledError):
        if target is None:
            raise
        result = {"result_type": "stopped"}
    except Exception as exc:
        if target is None:
            raise
        # Admission may have superseded the task result with a cleanup failure.
        execution_error = type(exc).__name__
        result = None

    from jiuwensymbiosis.runtime.results import normalize_result, wrap_task_result

    wrapped_result = wrap_task_result(result, outcome_requested=target is not None)
    if execution_error:
        wrapped_result.update({"ok": False, "error": execution_error})

    if target is not None and mock_session is not None:
        # Hardware admission checks release even on cancellation. Mock has no lease.
        try:
            released = mock_session.cleanup_report().released
        except Exception:
            released = False
        if not released:
            wrapped_result.update({"ok": False, "error": "模拟会话尚未确认释放"})
    phase = normalize_result(wrapped_result, spec=target)
    logger.info("=== Agent result: %s ===", phase)
    if target is not None and phase != "succeeded":
        if phase == "cancelled":
            print("任务已取消。", file=sys.stderr)
            return 130
        payload = result if isinstance(result, dict) else {}
        reason = outcome_failure_reason(payload.get("outcome"))
        if phase == "failed":
            reason = f"任务执行或资源清理失败（{wrapped_result['error']}）"
        elif not reason:
            _log_failure_summary(payload)
            reason = payload.get("reason") or payload.get("error") or "验收结果缺失或无效"
        print(reason, file=sys.stderr)
        return 1
    _log_failure_summary(result)
    logger.debug("Agent result details: %s", result)
    # The final answer is CLI output, not an execution-context log dump.
    if not _voice_enabled(args):
        answer = _result_answer(result)
        if answer:
            print(answer)
        elif target is not None:
            print("任务验收通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cruzr config and session tests."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from openjiuwen.core.runner.callback.errors import AbortError

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv
from jiuwensymbiosis.adapters.cruzr.geometry import LIFTER_LIMITS
from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrLowLevel, CruzrNav
from jiuwensymbiosis.adapters.cruzr.session import build_cruzr_session
from jiuwensymbiosis.rails.safety import SafetyRail
from jiuwensymbiosis.runtime import prepare_binding
from jiuwensymbiosis.tools.builder import list_tool_meta
from tests.helpers import FakeCtx
from tests.unit_tests.adapters.cruzr import description


class TestCruzrConfig:
    def test_defaults(self):
        cfg = CruzrConfig()
        assert cfg.command_topic == "/mc/sdk/robot_command"
        assert cfg.state_topic == "/mc/sdk/robot_state"
        assert cfg.joint_name_for_arm("left") == "L_shoulder_pitch_joint"
        assert cfg.raise_position_for_arm("left") == 1.0
        assert cfg.raise_position_for_arm("right") == -1.0

    def test_from_dict_flat(self):
        cfg = CruzrConfig.from_dict({"default_arm": "right", "raise_position_rad": 0.8})
        assert cfg.default_arm == "right"
        assert cfg.raise_position_rad == 0.8

    def test_from_dict_nested(self):
        cfg = CruzrConfig.from_dict(
            {
                "env": {
                    "cfg": {
                        "low_level": {
                            "command_topic": "/custom/command",
                            "left_shoulder_pitch_joint": "left_joint",
                        },
                        "prompt": "raise arm",
                    },
                },
            }
        )
        assert cfg.command_topic == "/custom/command"
        assert cfg.left_shoulder_pitch_joint == "left_joint"
        assert cfg.task_prompt == "raise arm"

    def test_from_yaml(self, tmp_path):
        path = tmp_path / "cruzr.yaml"
        path.write_text(yaml.dump({"step_rad": 0.01}), encoding="utf-8")
        cfg = CruzrConfig.from_yaml(path)
        assert cfg.step_rad == 0.01

    def test_invalid_arm(self):
        cfg = CruzrConfig()
        try:
            cfg.joint_name_for_arm("middle")
        except ValueError as exc:
            assert "unknown arm" in str(exc)
        else:
            raise AssertionError("expected ValueError")


def test_camera_defaults():
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig()
    assert cfg.waist_color_topic == "/sensor/camera/waist_front_rgbd/color/raw"
    assert cfg.waist_depth_topic == "/sensor/camera/waist_front_rgbd/depth/raw"
    assert cfg.waist_camera_info_topic == "/sensor/camera/waist_front_rgbd/color/info"
    assert cfg.color_msg_type == "shm_msgs/msg/Image1m"
    assert cfg.depth_scale == 0.001
    assert cfg.detector.url is None
    assert cfg.detector.mode == "disabled"


def test_detector_parsed_from_api_servers():
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig.from_dict(
        {
            "name": "cruzr_vis",
            "api_servers": [
                {
                    "_target_": "jiuwensymbiosis.serving.grounding_dino_sam2_server",
                    "host": "127.0.0.1",
                    "port": 9000,
                    "use_sam2": False,
                },
            ],
        }
    )
    assert cfg.detector.host == "127.0.0.1"
    assert cfg.detector.port == 9000
    assert cfg.detector.url == "http://127.0.0.1:9000"
    assert cfg.detector.use_sam2 is False


def test_camera_calib_path_from_low_level():
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig.from_dict({"camera_calib_path": "/tmp/c.json"})
    assert cfg.camera_calib_path == "/tmp/c.json"


def test_cruzr_yaml_loads():
    from pathlib import Path

    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    root = Path(__file__).resolve().parents[4]
    cfg = CruzrConfig.from_yaml(root / "configs" / "cruzr" / "cruzr.yaml")
    assert cfg.camera_calib_path == str(root / "configs" / "cruzr" / "cruzr_camera_calib.json")
    assert cfg.urdf_path.endswith("cruzr_s2_v1.urdf")
    assert cfg.left_arm_leaf == "L_sixforce_link"
    assert cfg.right_arm_leaf == "R_sixforce_link"
    assert cfg.contact_force_threshold_n == 2.5
    assert cfg.grasp_inset_mm == 5.0
    assert cfg.detector.url.startswith("http://")


def test_search_nav_defaults():
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig()
    # head stereo (bearing search)
    assert cfg.head_left_topic == "/sensor/camera/stereo_left/image/raw"
    assert cfg.head_color_msg_type == "shm_msgs/msg/Image2m"
    assert cfg.head_yaw_joint == "head_yaw_joint"
    assert cfg.head_pitch_joint == "head_pitch_joint"
    assert cfg.head_hfov_rad > 0
    assert tuple(cfg.head_search_yaw_positions_rad)[0] == 0.0
    # base differential-drive (wheel velocity + odom closed loop; nav2 dropped)
    assert cfg.nav_python == "/usr/bin/python3"
    assert cfg.left_wheel_joint == "driving_wheel_left_joint"
    assert cfg.right_wheel_joint == "driving_wheel_right_joint"
    assert cfg.odom_topic == "/mc/odom"
    assert cfg.base_k_rot > 0 and cfg.base_k_fwd > 0
    # forward-drive deceleration (approach the box without overshooting into it)
    assert 0 < cfg.base_k_fwd_min <= cfg.base_k_fwd
    assert cfg.base_k_fwd_slow_m > 0
    assert cfg.base_safe_dist_m > cfg.base_lidar_self_floor_m > 0
    assert cfg.base_move_timeout_s > 0
    # approach loop
    assert 0.0 < cfg.center_tol_frac < 1.0
    assert cfg.approach_step_m > 0
    assert cfg.approach_max_iterations >= 1
    assert cfg.grasp_forward_min_m < cfg.grasp_forward_max_m
    # 停车距离设定点必须落在双臂可抓取带内
    assert cfg.grasp_forward_min_m <= cfg.grasp_target_forward_m <= cfg.grasp_forward_max_m
    # square-up yaw-consistency gate: a positive tolerance below 90° (a 90° gap is a long/short swap)
    assert 0.0 < cfg.grasp_yaw_consistency_tol_rad < 1.5708


def test_search_nav_fields_from_dict():
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig.from_dict({"approach_step_m": 0.25, "head_hfov_rad": 1.4})
    assert cfg.approach_step_m == 0.25
    assert cfg.head_hfov_rad == 1.4


def test_grasp_target_forward_from_dict():
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig.from_dict({"grasp_target_forward_m": 0.42})
    assert cfg.grasp_target_forward_m == 0.42


def test_waist_fields_defaults():
    """turn_waist config: waist joint name."""
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

    cfg = CruzrConfig()
    assert cfg.waist_yaw_joint == "waist_yaw_joint"


@pytest.mark.parametrize("field", ["ros_python", "nav_python"])
@pytest.mark.parametrize(
    "value", ["~/.local/bin/cruzr_ros_python", "$CRUZR_TEST_BIN/python", "/usr/bin/python3", "python3"]
)
def test_worker_interpreter_paths_expand_at_config_boundary(field, value, monkeypatch, tmp_path):
    monkeypatch.setenv("CRUZR_TEST_BIN", str(tmp_path))
    cfg = CruzrConfig.from_dict({"env": {"cfg": {"low_level": {field: value}}}})
    expected = {
        "~/.local/bin/cruzr_ros_python": str(Path.home() / ".local/bin/cruzr_ros_python"),
        "$CRUZR_TEST_BIN/python": str(tmp_path / "python"),
    }.get(value, value)
    assert getattr(cfg, field) == expected


class _FakeLowLevel:
    def __init__(self):
        self.calls = []
        self.joints = {"L_shoulder_pitch_joint": 0.0}

    def raise_arm_blocking(self, **kwargs):
        self.calls.append(("raise_arm_blocking", kwargs))
        return {"ok": True, **kwargs}

    def home(self, **kwargs):
        self.calls.append(("home", kwargs))
        return {"ok": True, **kwargs}

    def move_joints_blocking(self, *args, **kwargs):
        self.calls.append(("move_joints_blocking", args, kwargs))
        return {"ok": True}

    def get_joint_positions(self):
        return dict(self.joints)

    def close(self):
        self.calls.append(("close",))


def _connected_env() -> CruzrEnv:
    env = CruzrEnv(CruzrConfig())
    env._inner = _FakeLowLevel()
    env._connected = True
    return env


class TestCruzrEnv:
    def test_capabilities(self):
        env = CruzrEnv(CruzrConfig())
        assert "motion.joint" in env.capabilities
        assert "motion.cartesian" not in env.capabilities

    def test_observation_uses_joint_state(self):
        env = _connected_env()
        obs = env.get_observation()
        assert obs.extra["joint_positions"]["L_shoulder_pitch_joint"] == 0.0

    def test_home_refuses_instead_of_calling_the_bring_up_primitive(self):
        # driver.home(arm=...) moves ONE shoulder-pitch joint — answering the safe-posture
        # contract with it would sweep the arms across a leaned-forward torso.
        env = _connected_env()
        with pytest.raises(NotImplementedError, match="CruzrApi.home"):
            env.home()
        assert env.low_level.calls == []


class TestCruzrApi:
    def test_tool_methods_are_exposed(self):
        api = CruzrApi(_connected_env())
        names = {m["name"] for m in list_tool_meta(api)}
        # move_joint 现在按「关节名 -> 位置」寻址，省略的关节保持不动——这对一台
        # 双臂 + 腰 + 升降、没有规范下标序的本体是有意义的，所以它也实现这条共享动作。
        # 词表不再为了迁就本体而分叉成两个名字（见 tests/unit_tests/api/test_actions.py）。
        assert "move_joint" in names
        assert "move_named_joint" in names

    def test_raising_an_arm_is_move_named_joint_not_a_cruzr_only_tool(self):
        """ "抬左臂"就是把一个具名关节开到某个角度——共享词表已经能说这件事，
        本体专有工具说的是同一件事，却只在这台机器人上成立。"""
        names = {m["name"] for m in list_tool_meta(CruzrApi(_connected_env()))}
        assert not {"raise_left_arm", "raise_right_arm", "lower_left_arm", "lower_right_arm", "raise_arm"} & names

    def test_move_named_joint_dispatches(self):
        """Through ``move_joints_blocking``: it is the encoding this body speaks, and the only
        one that can carry ``ramp_duration_s``. The old union-typed ``move_joint_blocking``
        silently mapped a bare 1-element list onto the default arm's shoulder — exactly the
        drift the shared vocabulary exists to prevent — and is gone."""
        env = _connected_env()
        api = CruzrApi(env)
        api.move_named_joint("L_shoulder_pitch_joint", 0.5)
        assert env.low_level.calls[0][0] == "move_joints_blocking"
        assert env.low_level.calls[0][1][0] == {"L_shoulder_pitch_joint": 0.5}


class TestCruzrSession:
    def test_builder_from_dict(self):
        session = build_cruzr_session.from_dict({"name": "cruzr_test"})
        assert session.name == "cruzr_test"
        assert isinstance(session.env, CruzrEnv)
        assert isinstance(session.api, CruzrApi)
        assert session.extra_globals["cruzr_cfg"].name == "cruzr_test"


class TestCruzrVisionWiring:
    def test_vision_capabilities(self):
        env = CruzrEnv(CruzrConfig())
        assert "vision.detection" in env.capabilities
        assert "vision.camera" in env.capabilities
        assert "vision.depth" in env.capabilities

    def test_vision_actions_exposed_via_session(self):
        session = build_cruzr_session.from_dict({"name": "cruzr_vis"})
        names = {m["name"] for m in list_tool_meta(session.api)}
        assert "locate_for_grasp" in names

    def test_api_gets_calib_path_from_cfg(self):
        session = build_cruzr_session.from_dict({"camera_calib_path": "/tmp/c.json"})
        assert session.api._camera_calib_path == "/tmp/c.json"


_NEW = ("motion.base", "motion.lift", "motion.waist", "motion.goal", "motion.dual_arm", "grasp.paddle")


def test_env_declares_mobility_capabilities():
    from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv

    for cap in _NEW:
        assert cap in CruzrEnv.capabilities


def test_api_capabilities_include_new():
    from jiuwensymbiosis.adapters.cruzr.api import CruzrApi

    # ``capabilities`` reads only ``type(self).__mro__``, so no hardware is needed —
    # and going through the real property is what makes this test track the framework's
    # derivation (implemented actions + marker attrs) instead of a copy of it.
    api = object.__new__(CruzrApi)
    for cap in _NEW:
        assert cap in api.capabilities, f"{cap} not contributed by any action CruzrApi implements"


@pytest.fixture
def ros(monkeypatch):
    node, executor = Mock(), Mock()
    ros = SimpleNamespace(
        ok=Mock(return_value=False),
        init=Mock(),
        create_node=Mock(return_value=node),
        shutdown=Mock(),
        get_default_context=Mock(return_value=SimpleNamespace(get_domain_id=lambda: 42)),
    )
    modules = {
        "rclpy": ros,
        "rclpy.executors": SimpleNamespace(SingleThreadedExecutor=lambda: executor),
        "rclpy.qos": SimpleNamespace(
            QoSProfile=lambda **kw: SimpleNamespace(),
            ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1),
            DurabilityPolicy=SimpleNamespace(VOLATILE=1),
            HistoryPolicy=SimpleNamespace(KEEP_LAST=1),
        ),
        "mc_state_msgs.msg": SimpleNamespace(RobotState=object),
        "mc_task_msgs.msg": SimpleNamespace(JointCmd=object, RobotCommand=object),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(CruzrLowLevel, "_spin", lambda _: None)
    monkeypatch.setattr(CruzrLowLevel, "_await_first_state", lambda *_: None)
    return ros


def test_binding_domain_is_used_by_driver_after_environment_changes(tmp_path, monkeypatch, ros):
    source = tmp_path / "robot.yaml"
    source.write_text("adapter: cruzr\ncommand_topic: /robot/command\n", encoding="utf-8")
    monkeypatch.setenv("ROS_DOMAIN_ID", "027")
    binding = prepare_binding(source, include_sidecars=False)
    monkeypatch.setenv("ROS_DOMAIN_ID", "42")
    assert binding.resources == ("ros:27:/robot/command",)
    driver = CruzrLowLevel(binding.build_session().env.cfg)
    try:
        ros.init.assert_called_once_with(args=None, domain_id=27)
    finally:
        driver.close()


def test_existing_context_with_different_domain_is_rejected_before_publishing(ros):
    ros.ok.return_value = True
    with pytest.raises(ValueError, match="context domain"):
        CruzrLowLevel(CruzrConfig(ros_domain_id=27))
    ros.create_node.assert_not_called()
    ros.shutdown.assert_not_called()


@pytest.mark.parametrize("operation", ["move", "arc", "spin", "drive", "resident"])
def test_command_workers_use_configured_domain(monkeypatch, operation):
    from jiuwensymbiosis.adapters.cruzr import lowlevel

    cfg = CruzrConfig(ros_domain_id=27, resident_workers=operation == "resident")
    nav = CruzrNav(cfg)
    monkeypatch.setenv("ROS_DOMAIN_ID", "42")
    spawn = Mock(return_value=Mock())
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr=""))
    monkeypatch.setattr(lowlevel.subprocess, "Popen", spawn)
    monkeypatch.setattr(lowlevel.subprocess, "run", run)
    if operation == "move":
        nav.navigate_relative(0.1)
    elif operation == "arc":
        nav.navigate_arc(1.0, 0.1)
    elif operation == "spin":
        nav.start_spin()
    elif operation == "drive":
        nav.start_drive()
    else:
        monkeypatch.setattr(lowlevel.ros2_worker, "read_line", lambda *a: '{"ok":true}')
        nav.navigate_relative(0.1)
    call = run.call_args if operation in {"move", "arc"} else spawn.call_args
    assert call.kwargs["env"]["ROS_DOMAIN_ID"] == "27"


class _Session:
    def __init__(self, env):
        self.env = env
        self.api = None


@pytest.fixture
def rail():
    return SafetyRail(_Session(CruzrEnv(CruzrConfig())))


def test_config_enables_the_rail():
    root = Path(__file__).resolve().parents[4]
    cfg = yaml.safe_load((root / "configs" / "cruzr" / "cruzr.yaml").read_text(encoding="utf-8"))
    assert cfg["agent"]["modules"]["safety"]["enabled"] is True


def test_capability_gate_lets_the_rail_attach():
    from jiuwensymbiosis.agent.builder import _resolve_rails
    from jiuwensymbiosis.agent.config import ModulesConfig, SwitchConfig

    rails = _resolve_rails(_Session(CruzrEnv(CruzrConfig())), ModulesConfig(recovery=SwitchConfig(False)), None)
    assert [type(r).__name__ for r in rails] == ["SafetyRail"]


def test_watches_every_verb_cruzr_can_move_with(rail):
    assert {
        "move_joint",
        "navigate_relative",
        "rotate_base",
        "drive_arc",
        "set_lift_pose",
        "turn_waist",
    } <= rail.watch_tools


def test_lift_limits_are_the_urdf_range():
    assert CruzrEnv(CruzrConfig()).lift_limits == LIFTER_LIMITS


class TestLiftPolicy:
    """The lifter is the one envelope Cruzr can state exactly: the grasp/place planner
    already filters its own candidates against ``LIFTER_LIMITS``, so the rail rejects
    only targets that planner would never emit."""

    async def test_planner_reachable_target_passes(self, rail):
        q = {name: 0.5 * lo + 0.5 * hi for name, (lo, hi) in LIFTER_LIMITS.items()}
        await rail.before_tool_call(FakeCtx(tool_name="set_lift_pose", tool_args={"q_lifter": q}))

    async def test_out_of_urdf_range_is_rejected(self, rail):
        joint, (_, hi) = next(iter(LIFTER_LIMITS.items()))
        ctx = FakeCtx(tool_name="set_lift_pose", tool_args={"q_lifter": {joint: hi + 1.0}})
        with pytest.raises(AbortError, match="out of limits"):
            await rail.before_tool_call(ctx)


class TestNamedJointRangeIsEnforced:
    """``move_named_joint`` is how a plan says "raise the arm", so it is the one joint verb
    Cruzr actually exposes — and it is only guarded if the body states a range. A bug that
    left ``joint_limits`` unset disabled this check silently, which is what these tests
    exist to catch.

    The range is injected rather than read off the URDF: what is under test here is the RAIL
    WIRING, which must be verifiable on a machine that has no Cruzr description checked out.
    That the URDF itself yields limits is ``test_urdf_limits_are_read`` below, and that
    ``Chain.limits()`` returns a mapping at all is covered deterministically in
    ``tests/unit_tests/kinematics/test_urdf_chain.py``.
    """

    @pytest.fixture
    def rail_with_range(self):
        env = CruzrEnv(CruzrConfig())
        env.joint_limits = {"waist_yaw_joint": (-1.5, 1.5)}
        return SafetyRail(_Session(env))

    async def test_in_range_target_passes(self, rail_with_range):
        args = {"joint_name": "waist_yaw_joint", "position_rad": 0.0}
        await rail_with_range.before_tool_call(FakeCtx(tool_name="move_named_joint", tool_args=args))

    async def test_out_of_range_is_rejected(self, rail_with_range):
        args = {"joint_name": "waist_yaw_joint", "position_rad": 2.5}
        with pytest.raises(AbortError, match="out of limits"):
            await rail_with_range.before_tool_call(FakeCtx(tool_name="move_named_joint", tool_args=args))

    async def test_joint_the_body_states_no_limit_for_passes(self, rail_with_range):
        """Same "no range stated → no range check" rule the rest of the rail follows."""
        args = {"joint_name": "not_a_cruzr_joint", "position_rad": 99.0}
        await rail_with_range.before_tool_call(FakeCtx(tool_name="move_named_joint", tool_args=args))

    @description.requires_description
    def test_urdf_limits_are_read(self):
        """Cruzr's own description really does state the ranges the rail above enforces.

        Needs the description checked out, so it skips elsewhere — the config no longer
        carries a default path, because a wrong one fails more quietly than none.
        """
        limits = CruzrEnv(CruzrConfig(urdf_path=description.URDF)).joint_limits
        assert limits, "no joint_limits → move_named_joint would dispatch unchecked"
        assert "waist_yaw_joint" in limits


class TestUnconstrainedVerbsStillDispatch:
    """Cruzr declares no base / waist envelope. Absent limits mean "no range check" — the
    rail must not turn that into a refusal, or enabling it would break real-hardware
    behaviour. (``move_joint`` is not on this list: Cruzr both states joint limits and never
    implements that action — a bare list has no meaning across two arms plus a waist and a
    lifter, which is why the body exposes ``move_named_joint`` instead.)"""

    @pytest.mark.parametrize(
        ("tool_name", "tool_args"),
        [
            ("navigate_relative", {"dx_m": 1.5, "dy_m": 0.0, "dyaw_rad": 0.3}),
            ("rotate_base", {"dyaw_rad": 3.0}),
            ("drive_arc", {"radius_m": 0.8, "dyaw_rad": 1.1}),
            ("turn_waist", {"delta_rad": -1.2}),
            ("dual_arm_grasp", {}),
        ],
    )
    async def test_passes(self, rail, tool_name, tool_args):
        await rail.before_tool_call(FakeCtx(tool_name=tool_name, tool_args=tool_args))

# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Distill a validated sequence into a SKILL.md — no LLM, no hardware."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from jiuwensymbiosis.agent.fast.canary import run_canary
from jiuwensymbiosis.agent.fast.distill import (
    BUILTIN_SKILL_NAMES,
    DistilledSkill,
    DistillError,
    distill_sequence,
    main,
    slugify_skill_name,
    write_skill,
)
from jiuwensymbiosis.agent.fast.registry import DEFAULT_REGISTRY, SkillRegistry, register_skill_dir
from jiuwensymbiosis.skills import SKILLS_DIR

_PICK = [
    {"op": "home"},
    {"op": "open_gripper"},
    {"op": "get_grasp_info_simple", "params": {"object_name": "red cup"}, "bind": "obj"},
    {"op": "goto_xyzr", "params": {"x": "obj.x", "y": "obj.y", "z": "obj.grasp_z"}},
    {"op": "close_gripper"},
]


def test_fake_sequence_derives_the_planning_contract():
    skill = distill_sequence("pick the red cup", _PICK)
    assert skill.name == "pick_the_red_cup"
    assert skill.description == "pick the red cup"
    assert skill.requires == ()
    assert "payload.held" in skill.provides
    assert "body.home" in skill.invalidates
    assert skill.invalidates_locations is True
    # Fixed sequence: every capability is required. ``capabilities`` stays empty
    # so the hand-written requires-any gate is not what this skill publishes.
    assert skill.capabilities == ()
    assert skill.requires_capabilities == ("grasp.parallel", "vision.detection", "motion.cartesian")
    text = skill.markdown()
    assert text.startswith("---")
    meta = yaml.safe_load(text.split("---", 2)[1])
    assert meta["name"] == skill.name
    assert meta["provides"] == list(skill.provides)
    assert meta["invalidates_locations"] is True
    assert "capabilities" not in meta
    assert meta["requires_capabilities"] == list(skill.requires_capabilities)


def test_unmet_precondition_becomes_skill_requires():
    skill = distill_sequence("grip", [{"op": "close_gripper"}])
    assert skill.requires == ("payload.clear",)
    assert skill.provides == ("payload.held",)
    assert "payload.clear" in skill.invalidates
    assert skill.invalidates_locations is False
    assert skill.capabilities == ()
    assert skill.requires_capabilities == ("grasp.parallel",)


def test_empty_sequence_is_rejected():
    with pytest.raises(DistillError, match="non-empty"):
        distill_sequence("pick", [])


def test_non_list_sequence_is_rejected():
    with pytest.raises(DistillError, match="list"):
        distill_sequence("pick", {"op": "home"})


def test_track_detect_contributes_special_op_capabilities():
    skill = distill_sequence(
        "keep the cup in view",
        [{"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"}],
    )
    assert skill.capabilities == ()
    assert skill.requires_capabilities == ("motion.servo", "vision.detection")
    assert skill.excludes_capabilities == ("vision.eye_to_hand",)
    assert "vision.eye_in_hand" not in skill.requires_capabilities
    meta = _frontmatter(skill)
    assert "capabilities" not in meta
    assert meta["excludes_capabilities"] == ["vision.eye_to_hand"]


def test_track_grasp_contributes_special_op_capabilities():
    skill = distill_sequence(
        "track and grasp the cup",
        [{"op": "track_grasp", "params": {"object_name": "cup", "approach_mm": 50}, "bind": "obj"}],
    )
    from jiuwensymbiosis.agent.fast import TRACK_GRASP_ANY_CAPABILITIES

    # Grasp is OR (parallel or suction), so it lives on requires-any ``capabilities``.
    assert skill.capabilities == TRACK_GRASP_ANY_CAPABILITIES
    assert skill.requires_capabilities == ("motion.servo", "vision.detection", "vision.eye_to_hand")
    assert skill.excludes_capabilities == ()
    meta = _frontmatter(skill)
    assert meta["capabilities"] == list(TRACK_GRASP_ANY_CAPABILITIES)
    assert "excludes_capabilities" not in meta


def test_distill_rejects_sequence_that_both_requires_and_excludes_eye_to_hand():
    sequence = [
        {"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"},
        {"op": "track_grasp", "params": {"object_name": "cup", "approach_mm": 50}, "bind": "obj"},
    ]
    with pytest.raises(DistillError, match="both list"):
        distill_sequence("see the cup and then grasp it", sequence)


def test_registry_rejects_requires_and_excludes_overlap(tmp_path):
    skill_dir = tmp_path / "overlap"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: overlap\n"
        "description: x\n"
        "requires_capabilities: [vision.eye_to_hand]\n"
        "excludes_capabilities: [vision.eye_to_hand]\n"
        "---\n\n# overlap\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="both list"):
        SkillRegistry().register_dir(tmp_path)


def test_distilled_skill_rejects_requires_and_excludes_overlap():
    with pytest.raises(DistillError, match="both list"):
        DistilledSkill(
            name="overlap",
            description="x",
            sequence=[{"op": "home"}],
            requires_capabilities=("vision.eye_to_hand",),
            excludes_capabilities=("vision.eye_to_hand",),
        )


def test_write_skill_rejects_requires_and_excludes_overlap(tmp_path):
    skill = DistilledSkill(name="overlap", description="x", sequence=[{"op": "home"}])
    object.__setattr__(skill, "requires_capabilities", ("vision.eye_to_hand",))
    object.__setattr__(skill, "excludes_capabilities", ("vision.eye_to_hand",))
    with pytest.raises(DistillError, match="both list"):
        write_skill(skill, tmp_path)
    assert list(tmp_path.rglob("SKILL.md")) == []


def test_track_grasp_keeps_action_capabilities():
    skill = distill_sequence(
        "track grasp then close",
        [
            {"op": "track_grasp", "params": {"object_name": "cup", "approach_mm": 50}, "bind": "obj"},
            {"op": "close_gripper"},
        ],
    )
    from jiuwensymbiosis.agent.fast import TRACK_GRASP_ANY_CAPABILITIES

    assert skill.capabilities == TRACK_GRASP_ANY_CAPABILITIES
    assert skill.requires_capabilities == (
        "motion.servo",
        "vision.detection",
        "vision.eye_to_hand",
        "grasp.parallel",
    )


def test_special_op_capabilities_stay_inside_the_known_vocabulary():
    from jiuwensymbiosis.agent.fast.sequence import (
        KNOWN_SPECIAL_OPS,
        SPECIAL_OP_CAPABILITIES,
        SPECIAL_OP_CAPS,
        TRACK_GRASP,
        TRACK_GRASP_ANY_CAPABILITIES,
    )
    from jiuwensymbiosis.env.base import KNOWN_CAPABILITIES

    assert set(SPECIAL_OP_CAPABILITIES) == set(KNOWN_SPECIAL_OPS)
    for op, caps in SPECIAL_OP_CAPABILITIES.items():
        assert set(caps) <= KNOWN_CAPABILITIES
        assert caps == tuple(sorted(SPECIAL_OP_CAPS[op].all_of))
    assert TRACK_GRASP_ANY_CAPABILITIES == tuple(sorted(SPECIAL_OP_CAPS[TRACK_GRASP].any_of))
    assert set(TRACK_GRASP_ANY_CAPABILITIES) <= KNOWN_CAPABILITIES
    assert "vision.eye_in_hand" not in SPECIAL_OP_CAPABILITIES["track_detect"]
    assert "grasp.parallel" not in SPECIAL_OP_CAPABILITIES["track_grasp"]
    assert "grasp.suction" not in SPECIAL_OP_CAPABILITIES["track_grasp"]


def test_each_special_op_publishes_the_runner_gate(tmp_path):
    """Published requires and excludes match SPECIAL_OP_CAPS, value for value."""
    from jiuwensymbiosis.agent.fast.planner import _format_skills_md
    from jiuwensymbiosis.agent.fast.sequence import SPECIAL_OP_CAPS

    samples = {
        "track_detect": [{"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"}],
        "track_grasp": [{"op": "track_grasp", "params": {"object_name": "cup", "approach_mm": 40}, "bind": "obj"}],
    }
    assert set(samples) == set(SPECIAL_OP_CAPS)
    for op, rule in SPECIAL_OP_CAPS.items():
        skill = distill_sequence(f"run {op}", samples[op], name=f"distilled_{op}")
        assert skill.requires_capabilities == tuple(sorted(rule.all_of))
        assert skill.excludes_capabilities == tuple(sorted(rule.none_of))
        assert "grasp.parallel" not in skill.requires_capabilities
        assert "grasp.suction" not in skill.requires_capabilities
        assert "vision.eye_in_hand" not in skill.requires_capabilities
        meta = _frontmatter(skill)
        if rule.none_of:
            assert meta["excludes_capabilities"] == list(skill.excludes_capabilities)
        else:
            assert "excludes_capabilities" not in meta
        write_skill(skill, tmp_path / op)
        catalogue = SkillRegistry()
        assert catalogue.register_dir(tmp_path / op) == 1
        spec = catalogue.get(skill.name)
        assert spec is not None
        assert spec.requires_capabilities == frozenset(rule.all_of)
        assert spec.excludes_capabilities == frozenset(rule.none_of)
        entry = catalogue.catalogue()[0]
        markdown_entry = catalogue.skills_markdown()[0]
        if rule.none_of:
            assert entry["excludes_capabilities"] == sorted(rule.none_of)
            assert markdown_entry["excludes_capabilities"] == sorted(rule.none_of)
            head = _format_skills_md([markdown_entry]).split("\n#", 1)[0]
            for cap in rule.none_of:
                assert cap in head
        else:
            assert "excludes_capabilities" not in entry
            assert "excludes_capabilities" not in markdown_entry


def _skill_md(skill):
    entry = {
        "name": skill.name,
        "capabilities": list(skill.capabilities),
        "requires_capabilities": list(skill.requires_capabilities),
        "markdown": skill.markdown(),
    }
    if skill.excludes_capabilities:
        entry["excludes_capabilities"] = list(skill.excludes_capabilities)
    return entry


def _kept_names(skills, caps):
    from jiuwensymbiosis.agent.fast.planner import _filter_skills_md_by_capability

    return [item["name"] for item in _filter_skills_md_by_capability(skills, caps)]


def test_distilled_special_ops_follow_piper_and_so101_capability_gates():
    """track_detect stays on piper and drops on so101; track_grasp is the reverse.

    The sets are the live api capability lists (what the planner filters on), not a
    hardware session. so101 has eye_to_hand and no eye_in_hand; piper is the opposite.
    so101 drops track_detect because excludes_capabilities lists vision.eye_to_hand.
    piper drops track_grasp because requires_capabilities still lists that mount.
    """
    from jiuwensymbiosis.adapters.piper.api import PiperApi
    from jiuwensymbiosis.adapters.piper.config import PiperConfig
    from jiuwensymbiosis.adapters.piper.env import PiperEnv
    from jiuwensymbiosis.adapters.so101.api import So101Api
    from jiuwensymbiosis.adapters.so101.config import So101Config
    from jiuwensymbiosis.adapters.so101.env import So101Env

    piper_env = PiperEnv(PiperConfig())
    piper = sorted(PiperApi(piper_env).capabilities)
    so101_env = So101Env(
        So101Config(
            port="/dev/fake",
            home_joints_deg=[0.0, 0.0, 0.0, 0.0, 0.0],
            joint_limits={
                "shoulder_pan": (-90.0, 90.0),
                "shoulder_lift": (-90.0, 90.0),
                "elbow_flex": (-90.0, 90.0),
                "wrist_flex": (-90.0, 90.0),
                "wrist_roll": (-180.0, 180.0),
            },
            safety_validated=True,
            camera_serial="test-camera",
        )
    )
    so101 = sorted(So101Api(so101_env).capabilities)

    assert "vision.eye_in_hand" in piper_env.capabilities
    assert "vision.eye_in_hand" in piper
    assert "vision.eye_to_hand" not in piper
    assert "vision.eye_in_hand" not in so101_env.capabilities
    assert "vision.eye_in_hand" not in so101
    assert "vision.eye_to_hand" in so101
    assert "grasp.parallel" in so101

    detect = _skill_md(
        distill_sequence(
            "keep the cup in view",
            [{"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"}],
        )
    )
    grasp = _skill_md(
        distill_sequence(
            "track and grasp the cup",
            [{"op": "track_grasp", "params": {"object_name": "cup", "approach_mm": 50}, "bind": "obj"}],
        )
    )

    assert detect["excludes_capabilities"] == ["vision.eye_to_hand"]
    assert "vision.eye_in_hand" not in detect["requires_capabilities"]
    assert "vision.eye_to_hand" not in detect["requires_capabilities"]
    assert _kept_names([detect], piper) == [detect["name"]]
    assert _kept_names([detect], so101) == []
    assert "excludes_capabilities" not in grasp
    assert "vision.eye_to_hand" in grasp["requires_capabilities"]
    assert "vision.eye_to_hand" not in piper
    assert _kept_names([grasp], so101) == [grasp["name"]]
    assert _kept_names([grasp], piper) == []

    # The grasp gate is OR: suction alone still admits track_grasp; neither grasp does not.
    eye_to_hand = ["motion.servo", "vision.detection", "vision.eye_to_hand"]
    assert _kept_names([grasp], [*eye_to_hand, "grasp.suction"]) == [grasp["name"]]
    assert _kept_names([grasp], eye_to_hand) == []


def test_eye_in_hand_fixture_keeps_its_own_distilled_track_detect():
    """A track_detect sequence on the wrist-camera fixture survives its own capability gate.

    Caps come from EyeInHandMockArmEnv and EyeInHandMockApi, not a handwritten
    set. The fixture still declares ``vision.eye_in_hand``. That marker is not
    what keeps the skill: the published gate is servo plus detection, and this
    body does not declare ``vision.eye_to_hand``.
    """
    from jiuwensymbiosis.agent.fast.sequence import TRACK_DETECT, parse_sequence
    from jiuwensymbiosis.agent.run import _resolve_fast_special_ops
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    special = _resolve_fast_special_ops(env.capabilities, api, env)
    assert TRACK_DETECT in special

    raw = [{"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"}]
    index = _build_action_index(api, env, planner_only=True)
    parse_sequence(raw, allowed_ops=index, special_ops=special)
    skill = distill_sequence("keep the cup in view", raw, allowed_ops=index, special_ops=special)
    assert "vision.eye_in_hand" not in skill.requires_capabilities
    assert skill.requires_capabilities == ("motion.servo", "vision.detection")
    assert skill.excludes_capabilities == ("vision.eye_to_hand",)

    api_caps = sorted(api.capabilities)
    assert "vision.eye_in_hand" in api_caps
    assert "vision.eye_in_hand" in env.capabilities
    assert _kept_names([_skill_md(skill)], api_caps) == [skill.name]
    both = sorted(set(api.capabilities) & set(env.capabilities))
    assert _kept_names([_skill_md(skill)], both) == [skill.name]


def test_default_mock_authorizes_track_detect_and_keeps_the_distilled_skill():
    """Servo plus detection authorizes the runner op and keeps the distilled skill.

    The default top-down mock does not declare ``vision.eye_in_hand``. That
    marker is not the gate. The published skill requires servo and detection,
    and excludes ``vision.eye_to_hand``, which this body does not have.
    """
    from jiuwensymbiosis.agent.fast.sequence import TRACK_DETECT
    from jiuwensymbiosis.agent.run import _resolve_fast_special_ops
    from jiuwensymbiosis.env.mock import MockArmEnv
    from tests.mocks.mock_api import MockApi

    env = MockArmEnv()
    api = MockApi(env)
    assert "vision.eye_in_hand" not in env.capabilities
    assert "vision.eye_in_hand" not in api.capabilities
    assert "vision.eye_to_hand" not in env.capabilities
    assert TRACK_DETECT in _resolve_fast_special_ops(env.capabilities, api, env)

    skill = distill_sequence(
        "keep the cup in view",
        [{"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"}],
    )
    assert "vision.eye_in_hand" not in skill.requires_capabilities
    assert skill.requires_capabilities == ("motion.servo", "vision.detection")
    assert skill.excludes_capabilities == ("vision.eye_to_hand",)
    api_caps = sorted(api.capabilities)
    assert _kept_names([_skill_md(skill)], api_caps) == [skill.name]
    both = sorted(set(api.capabilities) & set(env.capabilities))
    assert _kept_names([_skill_md(skill)], both) == [skill.name]


def _run_eye_in_hand_track_detect(
    monkeypatch,
    api,
    env,
    *,
    before_follow=None,
    stale_first=False,
    live=True,
    thread_error=None,
):
    """Run ``track_detect`` against the wrist-camera fixture with a synchronous tracker.

    The tracker calls the real detect function. ``before_follow`` runs once,
    after the entry detection is locked and before the servo samples again.
    ``stale_first`` reports a hit whose sample is already gone. ``live=False``
    drops the target on the first servo tick. ``thread_error`` is raised from
    ``raise_if_failed`` after a successful follow.
    """
    from types import SimpleNamespace

    from jiuwensymbiosis.agent.execution_config import ServoConfig
    from jiuwensymbiosis.agent.fast import runner
    from jiuwensymbiosis.agent.fast.runner import TrackingConfig

    class _Tracker:
        def __init__(self, detect_fn, **kwargs):
            self._detect_fn = detect_fn
            self._locks = 0
            self._before_follow = before_follow
            self._stale_first = stale_first
            self._saw_first = False
            self._live = live
            self._thread_error = thread_error

        def start(self):
            return self

        def wait_first(self, timeout_s, *, cancel_token=None):
            if self._stale_first:
                return True
            return self._detect_fn() is not None

        def latest_target(self):
            if self._stale_first and not self._saw_first:
                self._saw_first = True
                return None
            if self._locks == 1 and self._before_follow is not None:
                self._before_follow()
                self._before_follow = None
            sample = self._detect_fn()
            self._locks += 1
            return None if sample is None else dict(sample)

        def target_is_live(self, **kwargs):
            return self._live

        def stop(self):
            return None

        def raise_if_failed(self):
            if self._thread_error is not None:
                raise self._thread_error

    monkeypatch.setattr(runner, "BackgroundTracker", _Tracker)
    cfg = TrackingConfig(
        servo=ServoConfig(
            control_hz=100.0,
            max_lin_step_mm=1000.0,
            pos_tol_mm=0.01,
            ang_tol_deg=0.01,
            settle_ticks=1,
            timeout_s=2.0,
            absolute_timeout_s=3.0,
        )
    )
    return runner._track_detect(SimpleNamespace(api=api, env=env), "cup", cfg, {}, occluded=False)


def test_eye_in_hand_fixture_reports_a_base_frame_point():
    """A flange move leaves a stationary object put. Moving the object moves both readings."""
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv, MockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi, MockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    pose0 = env.get_flange_pose()
    first = api.get_grasp_info_simple("cup")["position"]
    env.move(pose0.x + 40.0, pose0.y - 15.0, pose0.z)
    latest = api.get_grasp_info_simple("cup")["position"]
    assert latest == pytest.approx(first)
    pixel = api.pixel_to_base_xyz(320, 240, 0.2)
    assert (pixel["x"], pixel["y"], pixel["z"]) == pytest.approx((first[0], first[1], first[2]))

    api.set_object_xyz(first[0] + 25.0, first[1] - 8.0, first[2] + 3.0)
    moved = api.get_grasp_info_simple("cup")["position"]
    assert moved == pytest.approx([first[0] + 25.0, first[1] - 8.0, first[2] + 3.0])
    pixel = api.pixel_to_base_xyz(320, 240, 0.2)
    assert (pixel["x"], pixel["y"], pixel["z"]) == pytest.approx((moved[0], moved[1], moved[2]))
    pose1 = env.get_flange_pose()
    env.move(pose1.x - 10.0, pose1.y + 6.0, pose1.z)
    assert api.get_grasp_info_simple("cup")["position"] == pytest.approx(moved)

    # The default top-down mock is also a constant base point, and still has no wrist marker.
    plain_env = MockArmEnv()
    plain = MockApi(plain_env)
    held = plain.get_grasp_info_simple("cup")["position"]
    flange = plain_env.get_flange_pose()
    plain_env.move(flange.x + 40.0, flange.y - 15.0, flange.z)
    assert plain.get_grasp_info_simple("cup")["position"] == held
    assert "vision.eye_in_hand" not in plain_env.capabilities
    assert "vision.eye_in_hand" not in plain.capabilities


def test_track_detect_keeps_the_entry_pose_when_the_object_stays_put(monkeypatch):
    """Flange travel is not a detection. A stationary base-frame target holds the entry pose."""
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    home = env.get_flange_pose()
    held = api.get_grasp_info_simple("cup")["position"]
    env.move(home.x + 40.0, home.y - 15.0, home.z)
    assert api.get_grasp_info_simple("cup")["position"] == pytest.approx(held)

    entry = api.get_pose()
    result = _run_eye_in_hand_track_detect(monkeypatch, api, env)
    final = api.get_pose()
    assert result["x"] == pytest.approx(held[0])
    assert result["y"] == pytest.approx(held[1])
    assert final["x"] == pytest.approx(entry["x"])
    assert final["y"] == pytest.approx(entry["y"])
    assert final["z"] == pytest.approx(entry["z"])


def test_track_detect_adds_base_frame_object_motion_to_the_entry_pose(monkeypatch):
    """track_detect adds the object's base-frame displacement to the pose sampled at entry."""
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    entry = api.get_pose()
    first = api.get_grasp_info_simple("cup")["position"]
    dx, dy = 30.0, -12.0

    def move_object():
        api.set_object_xyz(first[0] + dx, first[1] + dy, first[2])

    result = _run_eye_in_hand_track_detect(monkeypatch, api, env, before_follow=move_object)
    final = api.get_pose()
    assert result["x"] == pytest.approx(first[0] + dx)
    assert result["y"] == pytest.approx(first[1] + dy)
    assert final["x"] == pytest.approx(entry["x"] + dx)
    assert final["y"] == pytest.approx(entry["y"] + dy)
    assert final["z"] == pytest.approx(entry["z"])


def test_unknown_op_is_rejected():
    with pytest.raises(DistillError, match="unknown op"):
        distill_sequence("fly", [{"op": "fly_to_moon"}])


def test_stale_coordinates_are_rejected():
    with pytest.raises(DistillError, match="stale"):
        distill_sequence(
            "bad",
            [
                {"op": "get_grasp_info_simple", "params": {"object_name": "x"}, "bind": "obj"},
                {"op": "home"},
                {"op": "goto_xyzr", "params": {"x": "obj.x", "y": "obj.y", "z": "obj.z"}},
            ],
        )


def test_empty_query_is_rejected():
    with pytest.raises(DistillError, match="query"):
        distill_sequence("  \n", _PICK)


def test_written_skill_is_loadable_via_register_skill_dir(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_pick_cup")
    md_path = write_skill(skill, tmp_path)
    assert md_path == tmp_path / "distilled_pick_cup" / "SKILL.md"

    isolated = SkillRegistry()
    assert isolated.register_dir(tmp_path) == 1
    loaded = isolated.get("distilled_pick_cup")
    assert loaded is not None
    assert loaded.requires == skill.requires
    assert loaded.may_require == skill.may_require
    assert loaded.provides == skill.provides
    assert loaded.invalidates == skill.invalidates
    assert loaded.invalidates_locations is True
    assert loaded.capabilities == frozenset()
    assert loaded.requires_capabilities == frozenset(skill.requires_capabilities)
    assert loaded.excludes_capabilities == frozenset(skill.excludes_capabilities)
    assert loaded.description == skill.description

    before = set(DEFAULT_REGISTRY.names())
    try:
        assert register_skill_dir(tmp_path) == 1
        registered = DEFAULT_REGISTRY.get("distilled_pick_cup")
        assert registered is not None
        assert registered.provides == skill.provides
    finally:
        DEFAULT_REGISTRY._skills.pop("distilled_pick_cup", None)
    assert set(DEFAULT_REGISTRY.names()) == before


def test_refuses_built_in_skill_names(tmp_path):
    for name in sorted(BUILTIN_SKILL_NAMES):
        with pytest.raises(DistillError, match="built-in"):
            distill_sequence("pick", _PICK, name=name)
        forged = DistilledSkill(name=name, description="x", sequence=[{"op": "home"}])
        with pytest.raises(DistillError, match="built-in"):
            write_skill(forged, tmp_path)


def test_refuses_to_write_into_packaged_skills():
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_packaged")
    with pytest.raises(DistillError, match="packaged"):
        write_skill(skill, SKILLS_DIR)
    with pytest.raises(DistillError, match="packaged"):
        write_skill(skill, SKILLS_DIR / "visual_pick")


def test_chinese_query_gets_a_portable_name():
    skill = distill_sequence("把红杯子抓起来", _PICK)
    assert skill.name.startswith("distilled_")
    assert skill.description == "把红杯子抓起来"
    assert slugify_skill_name("pick the red cup") == "pick_the_red_cup"


def test_cli_prints_markdown_and_can_write(tmp_path, capsys):
    seq_path = tmp_path / "seq.json"
    seq_path.write_text(json.dumps(_PICK), encoding="utf-8")
    assert main([str(seq_path), "--query", "pick the red cup"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("---")
    assert "pick_the_red_cup" in printed

    out_dir = tmp_path / "skills"
    assert main([str(seq_path), "--query", "pick the red cup", "--write", str(out_dir)]) == 0
    written = capsys.readouterr().out.strip()
    assert Path(written) == out_dir / "pick_the_red_cup" / "SKILL.md"
    assert Path(written).is_file()


def test_cli_json_and_object_payload(tmp_path, capsys):
    payload = {"query": "grip", "sequence": [{"op": "close_gripper"}]}
    seq_path = tmp_path / "plan.json"
    seq_path.write_text(json.dumps(payload), encoding="utf-8")
    assert main([str(seq_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["requires"] == ["payload.clear"]
    assert data["provides"] == ["payload.held"]
    assert data["markdown"].startswith("---")


def test_cli_rejects_empty_and_illegal_sequences(tmp_path, caplog):
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    assert main([str(empty), "--query", "pick"]) == 1
    assert "non-empty" in caplog.text

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"op": "not_an_action"}]), encoding="utf-8")
    assert main([str(bad), "--query", "pick"]) == 1
    assert "unknown op" in caplog.text


def test_existing_user_skill_is_not_overwritten(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_once")
    write_skill(skill, tmp_path)
    with pytest.raises(DistillError, match="already exists"):
        write_skill(skill, tmp_path)
    write_skill(skill, tmp_path, overwrite=True)


def _frontmatter(skill):
    return yaml.safe_load(skill.markdown().split("---", 2)[1])


def test_effector_require_is_rechecked_and_frontmatter_stays_root():
    skill = distill_sequence("grip left", [{"op": "close_gripper", "params": {"effector": "left"}}])
    assert skill.requires == ("payload.clear",)
    assert skill.provides == ("payload.held",)
    assert "payload.clear" in skill.invalidates
    meta = _frontmatter(skill)
    assert meta["requires"] == ["payload.clear"]
    published = meta["requires"] + meta["provides"] + meta["invalidates"]
    assert all(":" not in token for token in published)


def test_same_effector_open_then_close_needs_nothing_up_front():
    skill = distill_sequence(
        "regrip left",
        [
            {"op": "open_gripper", "params": {"effector": "left"}},
            {"op": "close_gripper", "params": {"effector": "left"}},
        ],
    )
    assert skill.requires == ()
    assert "payload.held" in skill.provides


def test_two_effectors_share_one_root_require():
    skill = distill_sequence(
        "grip both",
        [
            {"op": "close_gripper", "params": {"effector": "left"}},
            {"op": "close_gripper", "params": {"effector": "right"}},
        ],
    )
    assert skill.requires == ("payload.clear",)
    assert "payload.held" in skill.provides
    assert all(":" not in token for token in skill.requires)


def test_effector_close_feeds_a_later_unscoped_step():
    skill = distill_sequence(
        "lift left",
        [
            {"op": "close_gripper", "params": {"effector": "left"}},
            {"op": "lift_to_clearance"},
        ],
    )
    assert skill.requires == ("payload.clear",)
    assert "payload.held" in skill.provides
    assert "payload.stowed" in skill.provides


def _loop(body, detect=None, max_iters=None):
    if detect is None:
        detect = {"op": "get_grasp_info_simple", "params": {"object_name": "cup"}}
    loop = {"detect": detect, "bind": "obj", "body": body}
    if max_iters is not None:
        loop["max_iters"] = max_iters
    return [{"loop": loop}]


def test_loop_body_require_missing_from_detect_is_conditional():
    """Zero iterations need nothing; a real body still needs what detect did not establish."""
    skill = distill_sequence("pick every cup", _loop([{"op": "close_gripper"}]))
    assert skill.requires == ()
    assert skill.may_require == ("payload.clear",)
    assert "payload.held" not in skill.provides
    assert "payload.clear" in skill.invalidates
    meta = _frontmatter(skill)
    assert "requires" not in meta
    assert meta["may_require"] == ["payload.clear"]


def test_loop_body_require_established_by_detect_is_not_published():
    skill = distill_sequence(
        "close what the loop opened",
        _loop([{"op": "close_gripper"}], detect={"op": "open_gripper"}),
    )
    assert "payload.clear" not in skill.requires
    assert "payload.clear" not in skill.may_require


def test_loop_body_drop_is_union_and_kept_token_is_intersection():
    skill = distill_sequence(
        "home unless the loop moves",
        [{"op": "home"}, *_loop([{"op": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 3}}])],
    )
    assert "body.home" not in skill.provides
    assert "body.home" in skill.invalidates


def test_hard_cap_can_end_after_the_body_without_another_detect():
    """An omitted max_iters still stops on the runner hard cap, after the body."""
    skill = distill_sequence(
        "home each look",
        _loop([{"op": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 3}}], detect={"op": "home"}),
    )
    assert "body.home" not in skill.provides
    assert "body.home" in skill.invalidates
    assert skill.invalidates_locations is True


def test_max_iters_one_ends_after_the_body():
    skill = distill_sequence(
        "home once",
        _loop(
            [{"op": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 3}}],
            detect={"op": "home"},
            max_iters=1,
        ),
    )
    assert "body.home" not in skill.provides
    assert "body.home" in skill.invalidates


def test_max_iters_one_does_not_invent_a_later_detect():
    """One iteration never runs the detect that would follow the body."""
    skill = distill_sequence(
        "grip once",
        _loop([{"op": "close_gripper"}], detect={"op": "open_gripper"}, max_iters=1),
    )
    assert "payload.held" not in skill.provides
    assert "payload.held" not in skill.invalidates
    unlimited = distill_sequence(
        "grip until clear",
        _loop([{"op": "close_gripper"}], detect={"op": "open_gripper"}),
    )
    assert "payload.held" in unlimited.invalidates


def test_token_kept_on_every_loop_path_stays_provided():
    skill = distill_sequence(
        "home then maybe grip",
        [{"op": "home"}, *_loop([{"op": "close_gripper"}])],
    )
    assert "body.home" in skill.provides
    assert "payload.held" not in skill.provides


def test_later_step_does_not_trust_loop_detect_for_its_precondition():
    skill = distill_sequence(
        "close after the loop opens",
        _loop([{"op": "get_pose"}], detect={"op": "open_gripper"}) + [{"op": "close_gripper"}],
    )
    assert skill.requires == ("payload.clear",)
    assert "payload.held" in skill.provides


def test_step_after_a_loop_is_not_rejected():
    skill = distill_sequence(
        "lift after sweeping",
        _loop([{"op": "close_gripper"}]) + [{"op": "lift_to_clearance"}],
    )
    assert "payload.held" in skill.requires
    assert "payload.held" not in skill.provides
    assert "payload.stowed" in skill.provides


@pytest.mark.parametrize(
    "name",
    ["../evil", "a/b", "/abs/path", "..", "foo/../../etc", "a\\b", "foo..bar", "./sneaky"],
)
def test_path_like_names_are_rejected(name):
    with pytest.raises(DistillError, match="not a path"):
        distill_sequence("pick the red cup", _PICK, name=name)


def test_write_skill_rejects_path_like_names(tmp_path):
    catalogue = tmp_path / "catalogue"
    escaped = tmp_path / "escaped-skill"
    names = ["../evil", "a/b", "..", "foo/../../etc", "a\\b", "foo..bar", "./sneaky", str(escaped)]
    for name in names:
        forged = DistilledSkill(name=name, description="x", sequence=[{"op": "home"}])
        with pytest.raises(DistillError, match="not a path"):
            write_skill(forged, catalogue)
    assert list(tmp_path.rglob("SKILL.md")) == []
    assert not escaped.exists()
    assert not (tmp_path / "evil").exists()


def test_safe_name_resolves_inside_the_catalogue(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_safe_name")
    md_path = write_skill(skill, tmp_path)
    resolved = md_path.resolve()
    assert resolved.is_relative_to(tmp_path.resolve())
    assert resolved.parent.name == "distilled_safe_name"
    assert resolved.name == "SKILL.md"
    assert not md_path.is_symlink()


def test_allowed_ops_rejects_a_body_action_outside_the_set():
    sequence = _loop([{"op": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 3}}], detect={"op": "home"})
    with pytest.raises(DistillError, match="goto_xyzr"):
        distill_sequence("home only", sequence, allowed_ops={"home"})
    with pytest.raises(DistillError, match="goto_xyzr"):
        distill_sequence("home only", sequence, allowed_ops={"home": lambda **_kwargs: None})
    home = distill_sequence("go home", [{"op": "home"}], allowed_ops={"home"})
    assert home.name == "go_home"


def test_allowed_ops_still_reads_the_shared_contract():
    skill = distill_sequence(
        "grip",
        [{"op": "close_gripper"}],
        allowed_ops={"close_gripper": lambda **_kwargs: None},
    )
    assert skill.requires == ("payload.clear",)
    assert skill.requires_capabilities == ("grasp.parallel",)
    with pytest.raises(DistillError, match="home"):
        distill_sequence(
            "grip then home",
            [{"op": "close_gripper"}, {"op": "home"}],
            allowed_ops={"close_gripper"},
        )


def test_write_skill_refuses_a_dangling_skill_md_symlink(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_link")
    skill_dir = tmp_path / skill.name
    skill_dir.mkdir()
    outside = tmp_path / "outside.md"
    (skill_dir / "SKILL.md").symlink_to(outside)
    with pytest.raises(DistillError, match="symlink"):
        write_skill(skill, tmp_path)
    assert not outside.exists()
    assert (skill_dir / "SKILL.md").is_symlink()


def test_write_skill_refuses_to_overwrite_through_a_symlink(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_link")
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    skill_dir = tmp_path / skill.name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").symlink_to(outside)
    with pytest.raises(DistillError, match="symlink"):
        write_skill(skill, tmp_path, overwrite=True)
    assert outside.read_text(encoding="utf-8") == "secret"


def test_written_loop_skill_passes_canary(tmp_path):
    """The SKILL.md distill writes for a loop is the contract canary simulates."""
    linear = distill_sequence("close the gripper", [{"op": "close_gripper"}], name="distilled_close")
    write_skill(linear, tmp_path)
    linear_result = run_canary(tmp_path / linear.name, capabilities=["grasp.parallel"])
    assert linear_result.ok

    looped = distill_sequence(
        "pick every cup",
        _loop([{"op": "close_gripper"}]),
        name="distilled_every_cup",
    )
    assert looped.requires == ()
    assert looped.may_require == ("payload.clear",)
    assert "payload.held" not in looped.provides
    md_path = write_skill(looped, tmp_path)
    result = run_canary(md_path.parent, capabilities=["vision.detection", "grasp.parallel"])
    assert result.ok
    checks = {item["name"]: item for item in result.checks}
    assert checks["contract_consistency"]["ok"]
    assert "matches" in checks["contract_consistency"]["detail"]


def test_write_skill_keeps_an_existing_mode_and_starts_readable(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_mode")
    md_path = write_skill(skill, tmp_path)
    assert md_path.stat().st_mode & 0o777 == 0o644
    md_path.chmod(0o640)
    write_skill(skill, tmp_path, overwrite=True)
    assert md_path.stat().st_mode & 0o777 == 0o640
    assert md_path.read_text(encoding="utf-8").startswith("---\n")


def test_registry_rejects_bad_requires_capabilities_and_may_require(tmp_path):
    cases = [
        ("scalar_caps", "requires_capabilities: vision.eye_in_hand", "requires_capabilities must be a list"),
        ("null_caps", "requires_capabilities: null", "requires_capabilities must be a list"),
        ("unknown_cap", "requires_capabilities: [not_a_capability]", "unknown capability"),
        ("number_cap", "requires_capabilities: [1]", "list of strings"),
        ("scalar_excludes", "excludes_capabilities: vision.eye_to_hand", "excludes_capabilities must be a list"),
        ("null_excludes", "excludes_capabilities: null", "excludes_capabilities must be a list"),
        ("unknown_excludes", "excludes_capabilities: [not_a_capability]", "unknown capability"),
        ("number_excludes", "excludes_capabilities: [1]", "list of strings"),
        ("scalar_may", "may_require: payload.clear", "may_require must be a list"),
        ("bad_may", "may_require: [not.a.token]", "unknown state token"),
    ]
    for name, frontmatter, match in cases:
        root = tmp_path / name
        skill_dir = root / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: x\n{frontmatter}\n---\n\n# {name}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=match):
            SkillRegistry().register_dir(root)


def test_description_keeps_a_literal_ellipsis():
    skill = distill_sequence("pick the red cup ...", [{"op": "home"}])
    meta = _frontmatter(skill)
    assert meta["description"] == "pick the red cup ..."
    assert skill.description == "pick the red cup ..."


def test_distilled_gates_show_up_in_the_planner_header(tmp_path):
    from jiuwensymbiosis.agent.fast.planner import _format_skills_md

    skill = distill_sequence("pick every cup", _loop([{"op": "close_gripper"}]), name="distilled_every_cup")
    write_skill(skill, tmp_path)
    catalogue = SkillRegistry()
    catalogue.register_dir(tmp_path)
    block = _format_skills_md(catalogue.skills_markdown())
    assert "可能需要" in block and "payload.clear" in block
    assert "须全部具备" in block
    assert "vision.detection" in block and "grasp.parallel" in block
    assert "有其中任一即可用" not in block


def test_special_op_tables_are_read_only():
    from jiuwensymbiosis.agent.fast import SPECIAL_OP_CAPABILITIES, TRACK_GRASP_ANY_CAPABILITIES
    from jiuwensymbiosis.agent.fast.sequence import SPECIAL_OP_CAPS

    assert TRACK_GRASP_ANY_CAPABILITIES == ("grasp.parallel", "grasp.suction")
    with pytest.raises(TypeError):
        SPECIAL_OP_CAPABILITIES["track_detect"] = ()
    with pytest.raises(TypeError):
        SPECIAL_OP_CAPS["extra"] = SPECIAL_OP_CAPS["track_detect"]


def test_max_iters_true_is_rejected_and_models_one_pass():
    from jiuwensymbiosis.agent.fast.distill import _ops_with_contracts
    from jiuwensymbiosis.agent.fast.sequence import SequenceError, parse_sequence
    from jiuwensymbiosis.agent.fast.state_contract import derive_state_contract

    raw = _loop([{"op": "close_gripper"}], detect={"op": "open_gripper"}, max_iters=True)
    with pytest.raises(SequenceError, match="max_iters"):
        parse_sequence(raw, allowed_ops={"open_gripper", "close_gripper"})
    with pytest.raises(DistillError, match="max_iters"):
        distill_sequence("grip", raw)
    contract = derive_state_contract(raw, _ops_with_contracts(None))
    assert "payload.held" not in contract.invalidates


def test_max_iters_two_models_the_later_detect():
    twice = distill_sequence(
        "grip twice",
        _loop([{"op": "close_gripper"}], detect={"op": "open_gripper"}, max_iters=2),
    )
    assert "payload.held" in twice.invalidates
    once = distill_sequence(
        "grip once more",
        _loop([{"op": "close_gripper"}], detect={"op": "open_gripper"}, max_iters=1),
    )
    assert "payload.held" not in once.invalidates


def test_many_stateless_loops_do_not_explode():
    sequence: list = []
    for _ in range(20):
        sequence.extend(_loop([{"op": "get_pose"}]))
    skill = distill_sequence("look often", sequence)
    assert skill.requires == ()


def test_custom_callable_without_tool_meta_is_rejected():
    with pytest.raises(DistillError, match="ToolMeta"):
        distill_sequence("spin", [{"op": "spin"}], allowed_ops={"spin": lambda **_kwargs: None})
    with pytest.raises(DistillError, match="ToolMeta"):
        distill_sequence("spin", [{"op": "spin"}], allowed_ops=["spin"])


def test_later_detect_records_a_precondition_the_body_dropped():
    skill = distill_sequence(
        "lift then open",
        [{"op": "close_gripper"}, *_loop([{"op": "open_gripper"}], detect={"op": "lift_to_clearance"})],
    )
    assert "payload.held" in skill.may_require
    once = distill_sequence(
        "lift then open once",
        [
            {"op": "close_gripper"},
            *_loop([{"op": "open_gripper"}], detect={"op": "lift_to_clearance"}, max_iters=1),
        ],
    )
    assert "payload.held" not in once.may_require


def test_track_detect_invalidates_home_and_locations():
    skill = distill_sequence(
        "watch the cup",
        [{"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"}],
    )
    assert "body.home" in skill.invalidates
    assert "body.home" not in skill.provides
    assert skill.invalidates_locations is True


def test_home_then_track_detect_drops_home():
    skill = distill_sequence(
        "home then watch",
        [
            {"op": "home"},
            {"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"},
        ],
    )
    assert "body.home" not in skill.provides
    assert "body.home" in skill.invalidates
    assert skill.invalidates_locations is True


def test_track_detect_then_home_still_provides_home():
    skill = distill_sequence(
        "watch then home",
        [
            {"op": "track_detect", "params": {"object_name": "cup"}, "bind": "obj"},
            {"op": "home"},
        ],
    )
    assert "body.home" in skill.provides
    assert "body.home" not in skill.invalidates
    assert skill.invalidates_locations is True


def test_track_grasp_invalidates_locations_without_inventing_home():
    skill = distill_sequence(
        "grasp the cup",
        [{"op": "track_grasp", "params": {"object_name": "cup", "approach_mm": 40}, "bind": "obj"}],
    )
    assert skill.invalidates_locations is True
    assert "body.home" not in skill.invalidates
    assert "body.home" not in skill.provides


def test_loop_body_consumption_does_not_change_the_outer_require():
    """A loop is not folded into the outer state, matching parse_sequence."""
    skill = distill_sequence(
        "close again after a loop",
        [
            {"op": "open_gripper"},
            *_loop([{"op": "close_gripper"}], detect={"op": "get_pose"}),
            {"op": "close_gripper"},
        ],
    )
    assert skill.requires == ()
    assert "payload.clear" not in skill.may_require


def test_capabilities_covered_by_excludes_are_rejected(tmp_path):
    with pytest.raises(DistillError, match="covered by excludes"):
        DistilledSkill(
            name="dead",
            description="x",
            sequence=[{"op": "home"}],
            capabilities=("vision.eye_to_hand",),
            excludes_capabilities=("vision.eye_to_hand",),
        )
    skill = DistilledSkill(name="dead", description="x", sequence=[{"op": "home"}])
    object.__setattr__(skill, "capabilities", ("vision.eye_to_hand",))
    object.__setattr__(skill, "excludes_capabilities", ("vision.eye_to_hand",))
    with pytest.raises(DistillError, match="covered by excludes"):
        write_skill(skill, tmp_path)
    assert list(tmp_path.rglob("SKILL.md")) == []

    kept = DistilledSkill(
        name="partial",
        description="x",
        sequence=[{"op": "home"}],
        capabilities=("vision.camera", "vision.detection"),
        excludes_capabilities=("vision.camera",),
    )
    assert set(kept.capabilities) == {"vision.camera", "vision.detection"}

    skill_dir = tmp_path / "dead_md" / "dead_md"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: dead_md\n"
        "description: x\n"
        "capabilities: [vision.eye_to_hand]\n"
        "excludes_capabilities: [vision.eye_to_hand]\n"
        "---\n\n# dead_md\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="covered by excludes"):
        SkillRegistry().register_dir(tmp_path / "dead_md")


def test_write_skill_refuses_a_directory_symlink(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="alias")
    catalogue = tmp_path / "catalogue"
    target = catalogue / "real_skill"
    target.mkdir(parents=True)
    (target / "SKILL.md").write_text("keep", encoding="utf-8")
    (catalogue / skill.name).symlink_to(target, target_is_directory=True)
    with pytest.raises(DistillError, match="symlink"):
        write_skill(skill, catalogue, overwrite=True)
    assert (target / "SKILL.md").read_text(encoding="utf-8") == "keep"


def test_write_skill_chmods_when_fchmod_is_missing(tmp_path, monkeypatch):
    import os

    monkeypatch.delattr(os, "fchmod", raising=False)
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_nofchmod")
    md_path = write_skill(skill, tmp_path)
    assert md_path.stat().st_mode & 0o777 == 0o644


def test_overwrite_without_write_is_an_error(tmp_path, caplog):
    seq_path = tmp_path / "seq.json"
    seq_path.write_text(json.dumps([{"op": "home"}]), encoding="utf-8")
    assert main([str(seq_path), "--query", "go home", "--overwrite"]) == 1
    assert "overwrite" in caplog.text


def test_write_skill_keeps_a_file_the_exists_check_missed(tmp_path, monkeypatch):
    skill = distill_sequence("pick the red cup", _PICK, name="raced")
    skill_dir = tmp_path / skill.name
    skill_dir.mkdir()
    md_path = skill_dir / "SKILL.md"
    md_path.write_text("keep", encoding="utf-8")
    real_exists = Path.exists

    def fake_exists(self):
        if self.name == "SKILL.md":
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    with pytest.raises(DistillError, match="skill file already exists"):
        write_skill(skill, tmp_path, overwrite=False)
    assert md_path.read_text(encoding="utf-8") == "keep"


def test_long_description_round_trips_through_the_registry(tmp_path):
    query = 'pick the cup: say "go" now ' + ("detail " * 30)
    skill = distill_sequence(query, [{"op": "home"}], name="long_desc")
    write_skill(skill, tmp_path)
    catalogue = SkillRegistry()
    assert catalogue.register_dir(tmp_path) == 1
    loaded = catalogue.get("long_desc")
    assert loaded is not None
    assert loaded.description == skill.description
    assert ":" in loaded.description
    assert '"' in loaded.description


def test_distill_imports_machine_output_not_the_cli():
    import jiuwensymbiosis.agent.fast.distill as distill_mod

    source = Path(distill_mod.__file__).read_text(encoding="utf-8")
    assert "jiuwensymbiosis.cli" not in source
    assert "utils.machine_output" in source


def test_eye_in_hand_keeps_an_explicit_detection_failure():
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    detection = {"ok": False, "position": [1.0, 2.0, 3.0], "reason": "no_camera"}
    api = EyeInHandMockApi(env, detection_result=detection)
    result = api.get_grasp_info_simple("cup")
    assert result["ok"] is False
    assert detection["position"] == [1.0, 2.0, 3.0]


def test_set_object_xyz_does_not_mutate_the_caller_dict():
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    detection = {"ok": True, "position": [1.0, 2.0, 3.0]}
    api = EyeInHandMockApi(env, detection_result=detection)
    api.set_object_xyz(9.0, 8.0, 7.0)
    assert detection["position"] == [1.0, 2.0, 3.0]
    assert api.get_grasp_info_simple("cup")["position"] == pytest.approx([9.0, 8.0, 7.0])


def test_track_detect_rejects_a_stale_first_sample(monkeypatch):
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    with pytest.raises(RuntimeError, match="already stale"):
        _run_eye_in_hand_track_detect(monkeypatch, api, env, stale_first=True)


def test_track_detect_stops_when_the_target_is_lost(monkeypatch):
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    with pytest.raises(Exception, match="target_lost"):
        _run_eye_in_hand_track_detect(monkeypatch, api, env, live=False)


def test_track_detect_surfaces_a_tracker_thread_failure(monkeypatch):
    from jiuwensymbiosis.env.mock import EyeInHandMockArmEnv
    from tests.mocks.mock_api import EyeInHandMockApi

    env = EyeInHandMockArmEnv()
    api = EyeInHandMockApi(env)
    with pytest.raises(RuntimeError, match="tracker thread failed"):
        _run_eye_in_hand_track_detect(
            monkeypatch,
            api,
            env,
            thread_error=RuntimeError("tracker thread failed"),
        )

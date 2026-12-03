# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fast task dispatch, capability filtering, pre-plan perception and trace recording."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig
from jiuwensymbiosis.agent.fast import PlanResult
from jiuwensymbiosis.agent.fast.sequence import TRACK_DETECT, TRACK_GRASP
from jiuwensymbiosis.agent.run import _perceive_scene, _resolve_fast_special_ops, run_fast_task
from jiuwensymbiosis.agent.trace import TraceRail
from jiuwensymbiosis.introspect import build_session
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from tests.helpers import FakeCtx, make_mock_session

# A minimal pick-like sequence (no track_detect → no servo threads, deterministic).
_FIXED_SEQUENCE = [
    {"op": "home"},
    {"op": "open_gripper"},
    {"op": "get_grasp_info_simple", "params": {"object_name": "box"}, "bind": "b"},
    {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.z"}},
    {"op": "close_gripper"},
]


def _make_session():
    session = make_mock_session(name="piper_mock")
    # This trace fixture simulates a confirmed grip; it does not exercise contact physics.
    session.api.is_grasp_confirmed = lambda result: result.get("state") == "closed"
    return session


def _install_fast_agent_doubles(monkeypatch, session):
    """Keep run_fast_task unit-level: real runner + TraceRail, fake DeepAgent."""
    state = SimpleNamespace(agent=None)

    def _build_robot_agent(_session, config):
        trace = None
        if config.modules.tracing.enabled:
            trace = TraceRail(
                _session,
                workspace=config.workspace,
                max_entries=config.modules.tracing.max_entries,
                max_frames=config.modules.tracing.max_frames,
                save_frames=config.modules.tracing.save_frames,
            )
            _session._trace_rail = trace
        state.agent = SimpleNamespace(trace_rail=trace)
        return state.agent

    def _prime_fast_agent(_agent):
        return None

    def _fire_invoke_event(agent, event, *, conversation_id, query):
        trace = agent.trace_rail
        if trace is None:
            return
        ctx = FakeCtx(conversation_id=conversation_id, query=query)
        if getattr(event, "name", "") == "BEFORE_INVOKE":
            asyncio.run(trace.before_invoke(ctx))
        else:
            asyncio.run(trace.after_invoke(ctx))

    def _build_ability_executor(agent):
        action_index = _build_action_index(session.api)

        def _run(op, params):
            trace = agent.trace_rail
            ctx = FakeCtx(tool_name="robot_control", tool_args={"action": op, "params": params})
            if trace is not None:
                asyncio.run(trace.before_tool_call(ctx))
            try:
                result = action_index[op](**params)
            except Exception as exc:
                if trace is not None:
                    ctx.exception = exc
                    asyncio.run(trace.on_tool_exception(ctx))
                return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
            ctx.inputs.tool_result = {"ok": True, "result": result}
            if trace is not None:
                asyncio.run(trace.after_tool_call(ctx))
            return {"ok": True, "result": result}

        return _run

    monkeypatch.setattr("jiuwensymbiosis.agent.run._build_fast_agent", _build_robot_agent)
    monkeypatch.setattr("jiuwensymbiosis.agent.run._prime_fast_agent", _prime_fast_agent)
    monkeypatch.setattr("jiuwensymbiosis.agent.run._fire_invoke_event", _fire_invoke_event)
    monkeypatch.setattr(
        "jiuwensymbiosis.agent.fast.ability_exec.build_ability_executor",
        _build_ability_executor,
    )
    return state


def _patched_run_fast_task(monkeypatch, session, cfg, query, conv_id):
    """Call run_fast_task with plan_task stubbed and DeepAgent faked."""
    _install_fast_agent_doubles(monkeypatch, session)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", lambda *args, **kw: {"targets": []})
    with mock.patch(
        "jiuwensymbiosis.agent.fast.plan_task",
        return_value=PlanResult(sequence=_FIXED_SEQUENCE, tier="skill", skills=("visual_pick",)),
    ):
        return run_fast_task(session, query, cfg, conversation_id=conv_id)


def test_skills_disabled_changes_planning_without_disabling_execution(monkeypatch, tmp_path):
    session = _make_session()
    cfg = RobotAgentConfig(
        model_spec=ModelSpec(),
        workspace=str(tmp_path),
        execution={"fastagent": {"max_replans": 0}},
        modules={"skills": {"enabled": False}},
    )
    _install_fast_agent_doubles(monkeypatch, session)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", lambda *a, **kw: {"targets": []})
    with mock.patch(
        "jiuwensymbiosis.agent.fast.plan_task", return_value=PlanResult(sequence=[{"op": "home"}], tier="action")
    ) as plan:
        with session:
            result = run_fast_task(session, "home", cfg)
    assert result["ok"] is True
    assert plan.call_args.kwargs["skills_md"] == []


class TestFastTracePersistence:
    """The fast path must persist a non-empty trace when tracing is on."""

    def test_trace_json_persisted_with_one_entry_per_step(self, tmp_path, monkeypatch):
        session = _make_session()
        cfg = RobotAgentConfig()
        cfg.model_spec = ModelSpec()  # non-None so run_fast_task proceeds past the spec check
        cfg.execution.mode = "fastagent"
        cfg.modules.tracing.enabled = True
        cfg.workspace = str(tmp_path)
        cfg.modules.visual_feedback.enabled = False
        cfg.modules.skills.enabled = True  # robot_control tool — ability_exec dispatches via it

        conv_id = "fast-trace-test"
        with session:
            result = _patched_run_fast_task(monkeypatch, session, cfg, "pick the box", conv_id)

        assert result["ok"] is True
        assert result["steps_done"] == len(_FIXED_SEQUENCE)

        traces_dir = Path(tmp_path) / "traces"
        json_files = list(traces_dir.glob("*.json"))
        assert len(json_files) == 1, "exactly one trace JSON should be written per run"

        data = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert data["conversation_id"] == conv_id
        assert data["query"] == "pick the box"
        # One trace entry per discrete sequence step (servo ticks are NOT traced —
        # they bypass ability_manager and call api.servo_to_* directly).
        assert len(data["entries"]) == len(_FIXED_SEQUENCE)
        # Every entry corresponds to a robot_control dispatch of one sequence op.
        assert all(e["success"] for e in data["entries"])
        assert [e["step"] for e in data["entries"]] == list(range(1, len(_FIXED_SEQUENCE) + 1))

    def test_no_trace_written_when_tracing_off(self, tmp_path, monkeypatch):
        session = _make_session()
        cfg = RobotAgentConfig()
        cfg.model_spec = ModelSpec()
        cfg.execution.mode = "fastagent"
        cfg.modules.tracing.enabled = False  # default — zero overhead, no trace file
        cfg.workspace = str(tmp_path)
        cfg.modules.visual_feedback.enabled = False
        cfg.modules.skills.enabled = True

        with session:
            result = _patched_run_fast_task(monkeypatch, session, cfg, "noop", "fast-off")

        assert result["ok"] is True
        traces_dir = Path(tmp_path) / "traces"
        assert not traces_dir.exists() or not list(traces_dir.glob("*.json"))

    def test_trace_run_token_embeds_conversation_id(self, tmp_path, monkeypatch):
        """The trace JSON filename derives from conversation_id (replay lookup)."""
        session = _make_session()
        cfg = RobotAgentConfig()
        cfg.model_spec = ModelSpec()
        cfg.execution.mode = "fastagent"
        cfg.modules.tracing.enabled = True
        cfg.workspace = str(tmp_path)
        cfg.modules.visual_feedback.enabled = False
        cfg.modules.skills.enabled = True

        conv_id = "lookup-me-123"
        with session:
            _patched_run_fast_task(monkeypatch, session, cfg, "pick", conv_id)

        json_files = list((Path(tmp_path) / "traces").glob("*.json"))
        assert len(json_files) == 1
        # run_token = sanitized conversation_id + timestamp + pid — starts with cid.
        assert json_files[0].name.startswith(conv_id)


def servo_api(*, has_get_pose: bool = True, has_servo_to_tip: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        get_pose=(lambda: None) if has_get_pose else None,
        servo_to_tip=(lambda p: None) if has_servo_to_tip else None,
    )


def servo_env(
    *,
    caps: frozenset[str],
    has_servo_to_flange: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        capabilities=caps,
        servo_to_flange=(lambda p: None) if has_servo_to_flange else None,
    )


_EYE_IN_HAND_CAPS = frozenset({"motion.servo", "vision.detection"})
_EYE_TO_HAND_CAPS = _EYE_IN_HAND_CAPS | {"grasp.parallel", "vision.eye_to_hand"}


@pytest.mark.parametrize(
    ("caps", "operation"),
    [
        pytest.param(_EYE_IN_HAND_CAPS, TRACK_DETECT, id="eye-in-hand"),
        pytest.param(_EYE_TO_HAND_CAPS, TRACK_GRASP, id="eye-to-hand"),
    ],
)
@pytest.mark.parametrize(
    ("api_sink", "env_sink"), [(True, False), (False, True), (False, False)], ids=["api", "env", "neither"]
)
def test_tracking_uses_available_servo_sink(caps, operation, api_sink, env_sink):
    api = servo_api(has_servo_to_tip=api_sink)
    env = servo_env(caps=caps, has_servo_to_flange=env_sink)
    expected = {operation} if api_sink or env_sink else set()
    assert _resolve_fast_special_ops(caps, api, env) == expected


def test_eye_in_hand_missing_get_pose_disables_tracking():
    api = servo_api(has_get_pose=False)
    env = servo_env(caps=_EYE_IN_HAND_CAPS)
    assert not _resolve_fast_special_ops(env.capabilities, api, env)


def test_eye_to_hand_missing_grasp_disables_track_grasp():
    caps = _EYE_TO_HAND_CAPS - {"grasp.parallel"}
    api = servo_api()
    env = servo_env(caps=caps, has_servo_to_flange=False)
    assert not _resolve_fast_special_ops(caps, api, env)


@pytest.mark.parametrize("caps", [_EYE_TO_HAND_CAPS, _EYE_IN_HAND_CAPS], ids=["grasp", "detect"])
def test_disabled_switch_withholds_tracking_ops(caps):
    assert not _resolve_fast_special_ops(caps, servo_api(), servo_env(caps=caps), enabled=False)


def test_enabled_switch_is_the_default():
    api = servo_api(has_servo_to_tip=True)
    env = servo_env(caps=_EYE_TO_HAND_CAPS)
    assert _resolve_fast_special_ops(env.capabilities, api, env) == _resolve_fast_special_ops(
        env.capabilities, api, env, enabled=True
    )


def _ops(config: str):
    session = build_session(config)
    caps = frozenset(session.api.capabilities) & frozenset(session.env.capabilities)
    return _resolve_fast_special_ops(caps, session.api, session.env), session


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        # Eye-in-hand: the camera rides the arm, so a detection is RELATIVE and tracking
        # corrects step by step.
        ("configs/piper/piper.yaml", TRACK_DETECT),
        # Eye-to-hand: the camera is fixed to the world, so a detection is already an
        # ABSOLUTE point and tracking can servo straight at it.
        ("configs/so101/so101.yaml", TRACK_GRASP),
    ],
)
def test_an_arm_that_can_stream_is_allowed_to_follow(config, expected):
    ops, _ = _ops(config)
    assert expected in ops


@pytest.mark.parametrize("config", ["configs/piper/piper.yaml", "configs/so101/so101.yaml"])
def test_the_api_claims_every_capability_its_hardware_declares(config):
    """No env-only leftovers: a capability the env states and the api omits is an ability
    switched off by bookkeeping, and it fails silently — nothing errors, the feature is
    just absent. Keeping the two sides equal is what makes that impossible."""
    _, session = _ops(config)
    env_only = frozenset(session.env.capabilities) - frozenset(session.api.capabilities)
    assert not env_only, f"{config}: env declares {sorted(env_only)} but the api never claims it"


def _api(objects, caps=("vision.detection",)):
    return SimpleNamespace(
        capabilities=set(caps),
        analyze_scene=lambda t: {"ok": True, "count": len(objects), "objects": [dict(o, object=t) for o in objects]},
    )


def test_perceive_scene_aggregates_nearest_first():
    objs = [{"distance_mm": 800.0, "center_mm": [790, 0, 300]}, {"distance_mm": 500.0, "center_mm": [500, 0, 300]}]
    scene = _perceive_scene(SimpleNamespace(api=_api(objs)), ["box"])
    assert scene["count"] == 2
    assert scene["objects"][0]["distance_mm"] <= scene["objects"][1]["distance_mm"]


def test_perceive_scene_none_without_vision_capability():
    objs = [{"distance_mm": 500.0, "center_mm": [500, 0, 300]}]
    assert _perceive_scene(SimpleNamespace(api=_api(objs, caps=())), ["box"]) is None


def test_perceive_scene_none_when_no_analyze_scene():
    api = SimpleNamespace(capabilities={"vision.detection"})  # no analyze_scene attr
    assert _perceive_scene(SimpleNamespace(api=api), ["box"]) is None


def test_perceive_scene_reports_missing_when_nothing_detected():
    # A clean scan that finds nothing is a FACT ("looked, not in view"), not silence — the planner
    # can act on it by searching first. Only a scan that never ran stays silent (below).
    api = SimpleNamespace(capabilities={"vision.detection"}, analyze_scene=lambda t: {"ok": True, "objects": []})
    scene = _perceive_scene(SimpleNamespace(api=api), ["box"])
    assert scene is not None and scene["count"] == 0 and scene["missing"] == ["box"]


def test_perceive_scene_survives_detector_error():
    # A crashed detector is NOT evidence of absence: no "missing" claim may be made off it.
    def boom(t):
        raise RuntimeError("detector down")

    api = SimpleNamespace(capabilities={"vision.detection"}, analyze_scene=boom)
    assert _perceive_scene(SimpleNamespace(api=api), ["box"]) is None  # best-effort, no crash


def test_perceive_scene_scans_references_and_marks_them_separate():
    def scan(name):
        if name == "drawer":
            return {"ok": True, "objects": [{"object": "drawer", "distance_mm": 600.0, "center_mm": [600, 0, 700]}]}
        return {"ok": True, "objects": []}

    api = SimpleNamespace(capabilities={"vision.detection"}, analyze_scene=scan)
    scene = _perceive_scene(SimpleNamespace(api=api), ["apple"], ["drawer"])
    assert scene["count"] == 0 and scene["objects"] == []  # the apple is not a detection
    assert [o["object"] for o in scene["references"]] == ["drawer"]
    assert scene["missing"] == ["apple"]


def test_perceive_scene_injects_reachable_when_supported():
    objs = [{"distance_mm": 500.0, "center_mm": [500, 0, 300]}]
    api = _api(objs, caps=("vision.detection", "planning.reachability"))
    api.check_reachable = lambda o: o["distance_mm"] < 1000
    scene = _perceive_scene(SimpleNamespace(api=api), ["box"])
    assert scene["objects"][0]["reachable"] is True


def test_perceive_scene_no_reachable_field_without_capability():
    objs = [{"distance_mm": 500.0, "center_mm": [500, 0, 300]}]
    scene = _perceive_scene(SimpleNamespace(api=_api(objs)), ["box"])  # no planning.reachability
    assert "reachable" not in scene["objects"][0]  # piper/others: byte-for-byte unchanged


def test_perceive_scene_survives_reachable_error():
    objs = [{"distance_mm": 500.0, "center_mm": [500, 0, 300]}]
    api = _api(objs, caps=("vision.detection", "planning.reachability"))

    def boom(o):
        raise RuntimeError("ik down")

    api.check_reachable = boom
    scene = _perceive_scene(SimpleNamespace(api=api), ["box"])  # best-effort: no crash, field omitted
    assert scene is not None and "reachable" not in scene["objects"][0]


def test_perceive_scene_no_target_injects_reach_prior():
    # No detections, but a body with planning.reachability still hands the planner its reach envelope.
    api = SimpleNamespace(
        capabilities={"vision.detection", "planning.reachability"},
        analyze_scene=lambda t: {"ok": True, "objects": []},
        describe_reach=lambda: {
            "reachable": True,
            "forward_m": [0.3, 0.8],
            "lateral_m": [-0.4, 0.4],
            "height_m": [0.5, 1.1],
        },
    )
    scene = _perceive_scene(SimpleNamespace(api=api), ["box"])
    assert scene is not None and scene["count"] == 0 and scene["reach_prior"]["reachable"] is True


def test_perceive_scene_no_reach_prior_without_capability():
    # No planning.reachability → no reach envelope in the prompt (piper unchanged on that field).
    api = SimpleNamespace(capabilities={"vision.detection"}, analyze_scene=lambda t: {"ok": True, "objects": []})
    scene = _perceive_scene(SimpleNamespace(api=api), ["box"])
    assert scene is not None and "reach_prior" not in scene


def _box(name, cx, cy, cz, w, h):
    return {
        "object": name,
        "center_mm": [cx, cy, cz],
        "distance_mm": (cx * cx + cy * cy + cz * cz) ** 0.5,
        "width_mm": w,
        "height_mm": h,
        "front_x_mm": cx - w / 2,
        "back_x_mm": cx + w / 2,
        "top_z_mm": cz + h / 2,
    }


def _two_apple_api(apples):
    scene = {"apple": apples, "drawer": [_box("drawer", 600, 0, 700, 400, 300)]}
    return SimpleNamespace(
        capabilities={"vision.detection"}, analyze_scene=lambda n: {"ok": True, "objects": scene.get(n, [])}
    )


_IN_DRAWER = {"apple": {"reference": "drawer", "relation": "in"}}


def test_qualifier_rejects_the_same_label_object_elsewhere():
    # Task says "the apple IN the drawer"; the only apple in view is on the table. It must not be
    # advertised as the target — planning against it is how the wrong apple gets grasped.
    api = _two_apple_api([_box("apple", 350, 450, 780, 70, 70)])
    scene = _perceive_scene(SimpleNamespace(api=api), ["apple"], ["drawer"], _IN_DRAWER)
    assert scene["count"] == 0 and scene["objects"] == []
    assert scene["missing"] == ["apple"]  # the QUALIFIED target is absent
    assert scene["unqualified"][0]["count"] == 1  # ...but say what was rejected
    assert scene["unqualified"][0]["relation"] == "in"


def test_qualifier_keeps_the_matching_one_and_still_reports_the_other():
    api = _two_apple_api([_box("apple", 350, 450, 780, 70, 70), _box("apple", 650, 0, 650, 70, 70)])
    scene = _perceive_scene(SimpleNamespace(api=api), ["apple"], ["drawer"], _IN_DRAWER)
    assert [o["center_mm"] for o in scene["objects"]] == [[650, 0, 650]]
    assert "missing" not in scene
    assert scene["unqualified"][0]["count"] == 1  # the table apple, reported not erased


def test_qualifier_not_applied_when_reference_unseen():
    # Reference not found → nothing judged. A qualifier we could not evaluate must not
    # disqualify the only candidate we have.
    api = SimpleNamespace(
        capabilities={"vision.detection"},
        analyze_scene=lambda n: {"ok": True, "objects": [_box("apple", 350, 450, 780, 70, 70)] if n == "apple" else []},
    )
    scene = _perceive_scene(SimpleNamespace(api=api), ["apple"], ["drawer"], _IN_DRAWER)
    assert scene["count"] == 1 and "unqualified" not in scene


def test_qualifier_not_applied_to_records_without_measured_bounds():
    # extent_of defaults absent bounds to 0.0 (= the base origin); judging on that would answer
    # confidently about geometry nobody measured.
    scene_objs = {
        "apple": [{"object": "apple", "center_mm": [350, 450, 780], "distance_mm": 950.0}],
        "drawer": [_box("drawer", 600, 0, 700, 400, 300)],
    }
    api = SimpleNamespace(
        capabilities={"vision.detection"}, analyze_scene=lambda n: {"ok": True, "objects": scene_objs.get(n, [])}
    )
    scene = _perceive_scene(SimpleNamespace(api=api), ["apple"], ["drawer"], _IN_DRAWER)
    assert scene["count"] == 1 and "unqualified" not in scene

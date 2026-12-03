# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fast planning, task parsing, prompt contracts, capability gating and retry behavior."""

from __future__ import annotations

import ast
import json
import re

import httpx
import pytest
import yaml

from jiuwensymbiosis.agent.fast import DEFAULT_REGISTRY, planner
from jiuwensymbiosis.agent.fast.planner import (
    _filter_skills_md_by_capability,
    _format_grounding,
    _format_skills_md,
    _strip_frontmatter,
)

_VOCAB = ["home", "goto_xyzr", "open_gripper", "close_gripper"]
_SKILLS_MD = [
    {"name": "visual_pick", "markdown": "# visual_pick\n抓取 workflow ..."},
    {"name": "visual_place", "markdown": "# visual_place\n放置 workflow ..."},
]

_GOOD_SEQUENCE = [
    {"op": "home"},
    {"op": "track_detect", "params": {"object_name": "黑盒子"}, "bind": "pick"},
    {"op": "goto_xyzr", "params": {"x": "pick.x", "y": "pick.y", "z": "pick.grasp_z"}},
    {"op": "close_gripper"},
]

_GOOD_TRACK_GRASP_SEQUENCE = [
    {"op": "home"},
    {"op": "track_grasp", "params": {"object_name": "banana", "approach_mm": 40}, "bind": "banana"},
    {"op": "close_gripper"},
]


def _patch_chat(monkeypatch, reply):
    captured = {}

    def fake_chat(system, user, **kwargs):
        captured["system"] = system
        captured["user"] = user
        captured["kwargs"] = kwargs
        return reply if isinstance(reply, str) else reply.pop(0)

    monkeypatch.setattr(planner, "_chat", fake_chat)
    return captured


def _compile(**overrides):
    kwargs = {
        "query": "把黑盒子抓起来",
        "skills_md": _SKILLS_MD,
        "action_vocab": _VOCAB,
        "allowed_ops": set(_VOCAB),
        "special_ops": frozenset({"track_detect"}),
        "api_base": "http://x",
        "model_name": "m",
    }
    kwargs.update(overrides)
    return planner.compile_sequence(**kwargs)


def test_compile_returns_validated_sequence(monkeypatch):
    _patch_chat(monkeypatch, json.dumps(_GOOD_SEQUENCE))
    out = _compile()
    assert [s["op"] for s in out] == ["home", "track_detect", "goto_xyzr", "close_gripper"]


def test_compile_prompt_includes_skill_md_and_vocab(monkeypatch):
    cap = _patch_chat(monkeypatch, json.dumps(_GOOD_SEQUENCE))
    _compile()
    # full SKILL.md text + vocab + track_detect are all in the prompt
    assert "visual_pick" in cap["user"] and "抓取 workflow" in cap["user"]
    assert "goto_xyzr" in cap["user"] and "track_detect" in cap["user"]


def test_compile_disables_thinking_by_default(monkeypatch):
    cap = _patch_chat(monkeypatch, json.dumps(_GOOD_SEQUENCE))
    _compile(model_name="some-openai-compatible-model")
    assert cap["kwargs"]["thinking_mode"] == "disabled"


def test_compile_can_leave_thinking_unspecified_for_incompatible_endpoint(monkeypatch):
    cap = _patch_chat(monkeypatch, json.dumps(_GOOD_SEQUENCE))
    _compile(thinking_mode=None)
    assert cap["kwargs"]["thinking_mode"] is None


def test_chat_serializes_disabled_thinking_mode(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "[]"}}]}

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, url, *, json, headers):
            captured["url"] = url
            captured["payload"] = json
            captured["headers"] = headers
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    reply = planner._chat(
        "system",
        "user",
        api_base="https://api.deepseek.com",
        api_key="",
        model_name="deepseek-v4-flash",
        timeout_s=1.0,
        temperature=0.0,
        proxy=None,
        attempts=1,
        max_tokens=1500,
        thinking_mode="disabled",
    )

    assert reply == "[]"
    assert captured["payload"]["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_llm_logs_summary_and_only_debug_logs_context(monkeypatch, caplog, level):
    caplog.set_level(level, logger=planner.logger.name)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "response-context"}}]})
    )
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client)
    assert (
        planner._chat(
            "system-context",
            "user-context",
            api_base="https://offline.invalid/v1",
            api_key="test-secret-token",
            model_name="test-model",
            timeout_s=1,
            temperature=0,
            proxy=None,
            attempts=1,
            max_tokens=100,
        )
        == "response-context"
    )
    assert "LLM request model=test-model" in caplog.text
    assert "LLM response model=test-model duration=" in caplog.text
    for content in ("system-context", "user-context", "response-context"):
        assert (content in caplog.text) == (level == "DEBUG")
    assert "test-secret-token" not in caplog.text


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_compiled_parameters_are_debug_only(monkeypatch, caplog, level):
    caplog.set_level(level, logger=planner.logger.name)
    _patch_chat(monkeypatch, json.dumps(_GOOD_SEQUENCE))
    _compile()
    assert "4 steps" in caplog.text
    assert ("黑盒子" in caplog.text) == (level == "DEBUG")


def test_compile_uses_runtime_special_ops(monkeypatch):
    cap = _patch_chat(monkeypatch, json.dumps(_GOOD_TRACK_GRASP_SEQUENCE))
    out = _compile(special_ops=frozenset({"track_grasp"}))
    assert [s["op"] for s in out] == ["home", "track_grasp", "close_gripper"]
    assert "track_grasp" in cap["user"]
    assert "track_detect" not in cap["user"].split("【特殊动作】：", 1)[1].split("\n", 1)[0]


def test_compile_takes_special_op_policy_from_skill_markdown(monkeypatch):
    skill_rule = "若 track_grasp 可用，用它替换本 skill 的检测和下降步骤。"
    cap = _patch_chat(monkeypatch, json.dumps(_GOOD_TRACK_GRASP_SEQUENCE))
    _compile(
        skills_md=[{"name": "custom_pick", "markdown": f"# custom_pick\n{skill_rule}"}],
        special_ops=frozenset({"track_grasp"}),
    )
    assert skill_rule in cap["user"]


def test_compile_tolerates_code_fence(monkeypatch):
    fenced = "```json\n" + json.dumps(_GOOD_SEQUENCE) + "\n```"
    _patch_chat(monkeypatch, fenced)
    out = _compile()
    assert out[0]["op"] == "home"


def test_compile_retries_on_invalid_then_raises(monkeypatch):
    bad = json.dumps([{"op": "fly_to_moon"}])  # op not in vocab → SequenceError
    _patch_chat(monkeypatch, bad)
    with pytest.raises(RuntimeError, match="no valid sequence"):
        _compile(attempts=2)


def test_compile_recovers_on_second_attempt(monkeypatch):
    replies = [json.dumps([{"op": "nonsense"}]), json.dumps(_GOOD_SEQUENCE)]
    _patch_chat(monkeypatch, replies)
    out = _compile(attempts=3)
    assert [s["op"] for s in out] == ["home", "track_detect", "goto_xyzr", "close_gripper"]


def test_compile_raises_when_no_json(monkeypatch):
    _patch_chat(monkeypatch, "对不起我不知道怎么做")
    with pytest.raises(RuntimeError):
        _compile(attempts=1)


def test_compile_retries_on_chat_timeout_then_recovers(monkeypatch):
    # A transient LLM/HTTP failure (e.g. read timeout) makes _chat raise; the
    # compiler must count it as one attempt and retry, not abort the whole compile.
    calls = {"n": 0}

    def fake_chat(system, user, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("planner LLM call failed after 1 attempts: The read operation timed out")
        return json.dumps(_GOOD_SEQUENCE)

    monkeypatch.setattr(planner, "_chat", fake_chat)
    out = _compile(attempts=3)
    assert calls["n"] == 2
    assert [s["op"] for s in out] == ["home", "track_detect", "goto_xyzr", "close_gripper"]


def test_compile_raises_after_all_chat_timeouts(monkeypatch):
    def always_timeout(system, user, **kwargs):
        raise RuntimeError("The read operation timed out")

    monkeypatch.setattr(planner, "_chat", always_timeout)
    with pytest.raises(RuntimeError, match="no valid sequence"):
        _compile(attempts=2)


def test_compile_feeds_validation_error_back_and_recovers(monkeypatch):
    # First reply drifts: object_name 'black box' but no bind matching the later
    # 'black_box.*' reference (the production bug). The compiler must reject it,
    # feed the error into the next prompt, and accept the corrected retry.
    bad = json.dumps(
        [
            {"op": "track_detect", "params": {"object_name": "black box"}, "bind": "pick"},
            {"op": "goto_xyzr", "params": {"x": "black_box.position[0]"}},
        ]
    )
    good = json.dumps(
        [
            {"op": "track_detect", "params": {"object_name": "black box"}, "bind": "black_box"},
            {"op": "goto_xyzr", "params": {"x": "black_box.position[0]"}},
        ]
    )
    prompts: list[str] = []

    def fake_chat(system, user, **kwargs):
        prompts.append(user)
        return bad if len(prompts) == 1 else good

    monkeypatch.setattr(planner, "_chat", fake_chat)
    out = _compile(attempts=3)
    assert out[0]["bind"] == "black_box"
    # the retry prompt carries the corrective feedback, not just a re-sample
    assert "unbound" in prompts[1] or "bind" in prompts[1]


def test_format_capabilities_renders_when_given():
    out = planner._format_capabilities(["motion.base", "motion.dual_arm"])
    assert "motion.base" in out and "motion.dual_arm" in out
    assert planner._format_capabilities(None) == ""
    assert planner._format_capabilities([]) == ""


def test_format_scene_renders():
    scene = {
        "count": 2,
        "objects": [
            {"object": "box", "distance_mm": 520.0, "center_mm": [500, 10, 300]},
            {"object": "box", "distance_mm": 800.0, "center_mm": [790, 0, 300]},
        ],
    }
    out = planner._format_scene(scene)
    assert "box" in out
    assert "2" in out  # count surfaced
    assert planner._format_scene(None) == ""
    assert planner._format_scene({}) == ""
    assert planner._format_scene({"count": 0, "objects": []}) == ""


def test_format_scene_renders_reachable_flag():
    base = {"object": "box", "distance_mm": 500.0, "center_mm": [500, 0, 300]}
    assert "可达=是" in planner._format_scene({"count": 1, "objects": [dict(base, reachable=True)]})
    assert "可达=否" in planner._format_scene({"count": 1, "objects": [dict(base, reachable=False)]})
    # No reachable field (e.g. piper) → no 可达 token, prompt unchanged
    assert "可达" not in planner._format_scene({"count": 1, "objects": [base]})


def test_format_scene_renders_reach_prior_when_no_target():
    # No detections but a body reach envelope → the URDF prior still reaches the planner.
    s = planner._format_scene(
        {
            "count": 0,
            "objects": [],
            "reach_prior": {
                "reachable": True,
                "forward_m": [0.3, 0.8],
                "lateral_m": [-0.4, 0.4],
                "height_m": [0.5, 1.1],
            },
        }
    )
    assert "本体可达域" in s and "前向" in s
    s2 = planner._format_scene({"count": 0, "objects": [], "reach_prior": {"reachable": False}})
    assert "本体可达域" in s2 and "无处可达" in s2
    # No reach_prior and no objects → still empty (piper unchanged)
    assert planner._format_scene({"count": 0, "objects": []}) == ""


_FRONTMATTER_KEYS = {
    "name",
    "description",
    "capabilities",
    "requires",
    "provides",
    "invalidates",
    "invalidates_locations",
}


@pytest.fixture
def skills():
    return DEFAULT_REGISTRY.skills_markdown()


def test_every_frontmatter_field_survives_in_the_header(skills):
    """Strip only what the header already says — anything else would be a real loss."""
    for s in skills:
        declared = set(yaml.safe_load(s["markdown"].split("---")[1]) or {})
        assert declared <= _FRONTMATTER_KEYS, f"{s['name']}: unrendered frontmatter key(s)"
        block = _format_skills_md([s])
        head = block.split("\n#", 1)[0]
        assert s["name"] in head and s["description"][:20] in head
        for cap in s.get("capabilities") or ():
            assert cap in head, f"{s['name']}: capability gate {cap} lost"
        for token in (*s.get("requires", ()), *s.get("provides", ()), *s.get("invalidates", ())):
            assert token in head, f"{s['name']}: contract token {token} lost"


def test_the_frontmatter_is_not_pasted_a_second_time(skills):
    for s in skills:
        body = _format_skills_md([s]).split("\n", 1)[1]
        assert not body.lstrip().startswith("---")
        assert "\nrequires:" not in body and "\nprovides:" not in body


def test_the_workflow_itself_is_untouched(skills):
    for s in skills:
        block = _format_skills_md([s])
        assert f"# {s['name']}" in block, "the SKILL.md body must still be there in full"
        assert block.rstrip().endswith(s["markdown"].rstrip()[-40:])


def test_a_body_without_frontmatter_is_passed_through():
    assert _strip_frontmatter("# skill\nbody") == "# skill\nbody"
    assert _strip_frontmatter("---\nname: x\nno closing fence") == "---\nname: x\nno closing fence"


def test_capability_filtering_is_unaffected(skills):
    """It runs before rendering and reads the field, not the prose — but pin it anyway."""
    kept = _filter_skills_md_by_capability(skills, ["grasp.parallel", "vision.detection"])
    assert {s["name"] for s in kept} == {"visual_pick", "visual_place"}  # transport needs a base
    kept_mobile = _filter_skills_md_by_capability(skills, ["motion.base", "grasp.dual_arm"])
    assert "transport" in {s["name"] for s in kept_mobile}


def test_nothing_is_rendered_when_the_task_qualified_nothing():
    assert _format_grounding({}) == "" and _format_grounding(None) == ""
    assert _format_grounding({"carton": []}) == ""


_SEQ = [{"op": "locate", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}}]


@pytest.mark.parametrize("tier", ["skill", "action"])
def test_plan_task_sends_body_scene_and_grounding_to_each_tier(monkeypatch, tier):
    from jiuwensymbiosis.api.actions import ActionSpec, implements
    from jiuwensymbiosis.api.base import BaseRobotApi
    from jiuwensymbiosis.tools.robot_control_tool import _build_action_index

    class _Api(BaseRobotApi):
        capability = {"vision.detection"}

        @implements(
            ActionSpec(name="locate", description="measure", capability="vision.detection", produces_location=True)
        )
        def locate(self, object_name: str, reference: str | None = None, relation: str = "on") -> dict:
            return {"ok": True}

    index = _build_action_index(_Api(None), planner_only=True)
    seen = _patch_chat(monkeypatch, json.dumps(_SEQ))
    grounding = {
        "white table": [{"reference": "banana", "relation": "under"}],
        "carton": [{"reference": "banana", "relation": "beside"}, {"reference": "cabinet", "relation": "in"}],
    }
    plan = planner.plan_task(
        "拿柜子里的箱子",
        skills_md=[{"name": "pick", "markdown": "# pick"}] if tier == "skill" else [],
        action_index=index,
        allowed_ops=index,
        api_capabilities=["vision.detection", "vision.depth"],
        scene={"objects": [{"object": "yellow toolbox", "distance_mm": 425}]},
        grounding=grounding,
        api_base="http://x",
        model_name="m",
        attempts=1,
    )
    assert plan.tier == tier and plan.sequence == _SEQ
    assert "vision.depth" in seen["user"]
    assert "yellow toolbox" in seen["user"] and "425mm" in seen["user"]
    assert re.search(r"目标\W+关系\W+参照物", seen["user"])
    for target, qualifiers in grounding.items():
        for qualifier in qualifiers:
            assert re.search(rf"{target}\W+{qualifier['relation']}\s+{qualifier['reference']}\b", seen["user"])


def test_parse_task_structured(monkeypatch):
    monkeypatch.setattr(
        planner,
        "_chat",
        lambda *a, **k: (
            '{"targets":["white box"],"destination":"table behind","mode":"continuous","count":10,"intent":"carry"}'
        ),
    )
    out = planner.parse_task("把10个白箱子搬到身后桌子上", api_base="x", model_name="m")
    assert out["targets"] == ["white box"]
    assert out["count"] == 10
    assert out["mode"] == "continuous"
    assert out["destination"] == "table behind"
    assert out["intent"] == "carry"


def test_parse_task_defaults_on_bad_json(monkeypatch):
    monkeypatch.setattr(planner, "_chat", lambda *a, **k: "not json at all")
    out = planner.parse_task("抓杯子", api_base="x", model_name="m")
    # graceful, well-shaped default
    assert isinstance(out, dict)
    assert isinstance(out.get("targets"), list)
    assert out.get("count") is None
    assert out.get("mode") in ("single", "multi", "continuous")


def test_parse_task_fills_missing_fields(monkeypatch):
    # LLM returns only targets; parser fills the rest with safe defaults.
    monkeypatch.setattr(planner, "_chat", lambda *a, **k: '{"targets": ["red cup"]}')
    out = planner.parse_task("拿起红杯子", api_base="x", model_name="m")
    assert out["targets"] == ["red cup"]
    assert out["destination"] is None
    assert out["count"] is None
    assert out["mode"] == "single"


def test_the_parser_keeps_every_qualifier_a_task_states(monkeypatch):
    grounding = {"carton": [{"reference": "banana", "relation": "beside"}, {"reference": "cabinet", "relation": "in"}]}
    seen = _patch_chat(
        monkeypatch,
        json.dumps(
            {
                "targets": ["carton", "carton"],
                "references": ["banana", "cabinet"],
                "grounding": grounding,
                "mode": "multi",
            }
        ),
    )
    out = planner.parse_task("把香蕉旁的箱子和柜子里的箱子都搬走", api_base="x", model_name="m")
    assert out["grounding"] == grounding
    # The first worked table/banana example teaches the direction. A later
    # counterexample shows why swapping the target and reference is wrong.
    examples = re.findall(r"\{[^{}]+\[\s*\{[^{}]+\}\s*\]\s*\}", seen["system"])
    table_example = next(example for example in examples if "white table" in example)
    assert ast.literal_eval(table_example) == {"white table": [{"reference": "banana", "relation": "under"}]}


def test_the_parser_still_accepts_a_single_dict(monkeypatch):
    monkeypatch.setattr(
        planner,
        "_chat",
        lambda *a, **k: json.dumps(
            {
                "targets": ["apple"],
                "references": ["drawer"],
                "grounding": {"apple": {"reference": "drawer", "relation": "in"}},
            }
        ),
    )
    out = planner.parse_task("拿抽屉里的苹果", api_base="x", model_name="m")
    assert out["grounding"]["apple"] == [{"reference": "drawer", "relation": "in"}]

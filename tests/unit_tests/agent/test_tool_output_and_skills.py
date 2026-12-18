"""Result compatibility and read-only skill access."""

import asyncio
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.harness.skill_rail import SkillUseRail
from jiuwensymbiosis.agent.harness.types import ToolOutput, unwrap_tool_output


@pytest.mark.parametrize("value", [False, 0, "0", "false", "OFF", "no", b"false"])
def test_false_values(value):
    assert ToolOutput(value).success is False
    assert unwrap_tool_output({"success": value, "error": "bad"}).success is False


def test_result_serialization():
    output = ToolOutput(False, data={"error": "metadata"})
    assert output.model_dump() == output.to_dict() == output.to_wire()
    assert "error" not in output.to_wire()
    assert unwrap_tool_output(output.to_wire()) == unwrap_tool_output(output) == output
    assert unwrap_tool_output({"error": "metadata"}) is None


@pytest.mark.parametrize("value", [None, [], {}, 2, "unknown"])
def test_invalid_boolean(value):
    with pytest.raises(ValueError):
        ToolOutput(value)


def test_read_only_skills(tmp_path):
    root = tmp_path / "skills"
    folder = root / "pick"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("workflow")
    (folder / "reference.md").write_text("reference")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text("private")
    (root / "escape").symlink_to(outside)
    (folder / "link").symlink_to(outside / "SKILL.md")
    (root / "place").mkdir()
    (root / "place" / "SKILL.md").write_text("place")
    (root / "other").mkdir()
    (root / "other" / "SKILL.md").write_text("---\ncapabilities: [motion.base]\n---\n")
    tools = {}
    rail = SkillUseRail(skills_dir=root, capabilities={"motion.cartesian"})
    rail.init(
        SimpleNamespace(
            add_prompt_builder_section=lambda *args, **kwargs: None,
            ability_manager=SimpleNamespace(list=lambda: [], add_ability=lambda card, t: tools.update({card.name: t})),
        )
    )
    assert set(tools) == {"list_skill", "skill_tool"}
    listing = asyncio.run(tools["list_skill"].invoke({"query": "pick"}))
    assert listing.data["mode"] == "all"
    assert [s["name"] for s in listing.data["skills"]] == ["pick", "place"]

    def read(name, path):
        return asyncio.run(tools["skill_tool"].invoke({"skill_name": name, "relative_file_path": path}))

    for tool in tools.values():
        for prop in tool.card.input_params["properties"].values():
            assert prop["description"]
    path_schema = tools["skill_tool"].card.input_params["properties"]["relative_file_path"]
    assert "SKILL.md" in path_schema["description"]
    for name in ("", "   "):
        assert not asyncio.run(tools["skill_tool"].invoke({"skill_name": name})).success
    assert asyncio.run(tools["skill_tool"].invoke({"skill_name": "pick"})).data["content"] == "workflow"
    assert read("pick", " ").data["content"] == "workflow"
    data = read("pick", "reference.md").data
    assert data["skill_content"] == data["content"] == "reference"
    for name in ("other", "escape", "../outside"):
        assert not read(name, "SKILL.md").success
    for path in ("../other/SKILL.md", "link", str(outside / "SKILL.md")):
        assert not read("pick", path).success


@pytest.mark.parametrize(
    "raw",
    [
        {"ok": "partial"},
        {"success": 2},
        SimpleNamespace(success=[]),
        {"success": True, "include_extracted_content_only_once": "invalid"},
    ],
)
def test_unrecognized_results_do_not_break_observers(raw):
    from jiuwensymbiosis.agent.observation import tool_outcome
    from jiuwensymbiosis.rails.recovery import _read_tool_result

    assert unwrap_tool_output(raw) is None
    assert tool_outcome(raw) == (True, "")
    assert _read_tool_result(raw) == (True, None)


def test_null_optional_wire_boolean_preserves_failure():
    data = {"dispatched": True}
    assert unwrap_tool_output(
        {"success": "false", "include_extracted_content_only_once": None, "data": data}
    ) == ToolOutput(False, data=data)
    with pytest.raises(ValueError):
        ToolOutput(True, include_extracted_content_only_once=None)


@pytest.mark.parametrize("capabilities", [["motion.base"], ("motion.base",)])
def test_skill_capability_sequences(capabilities):
    from jiuwensymbiosis.skills.gating import supports_skill

    assert supports_skill(["motion.base"], capabilities)
    assert not supports_skill(["motion.joint"], capabilities)
    assert not supports_skill(["motion.joint"], [])


@pytest.mark.parametrize("caps, expected", [(None, ["a", "b"]), ([], ["a"]), (["motion.base"], ["a", "b"])])
def test_registry_and_fast_planner_use_same_skill_gate(tmp_path, caps, expected):
    from jiuwensymbiosis.skills import filter_skills_by_capability, list_skills

    for name, required in (("a", []), ("b", ["motion.base", "motion.waist"])):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "SKILL.md").write_text(f"---\ncapabilities: {required}\n---\nworkflow")
    catalogue = []
    for skill in list_skills(tmp_path):
        catalogue.append({"name": skill.name, "capabilities": skill.capabilities, "markdown": skill.markdown()})
    assert [s.name for s in list_skills(tmp_path, capabilities=None if caps is None else set(caps))] == expected
    assert [s["name"] for s in filter_skills_by_capability(catalogue, caps)] == expected


@pytest.mark.parametrize("effective", [frozenset(), frozenset({"motion.cartesian"})])
def test_effective_capabilities_gate_both_agent_paths(effective):
    from jiuwensymbiosis.agent.builder import _maybe_append_skill_rail
    from jiuwensymbiosis.tools.builder import build_robot_tools
    from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
    from tests.helpers import make_mock_session

    api = make_mock_session().api
    env = SimpleNamespace(capabilities=api.capabilities, effective_capabilities=effective)
    session = SimpleNamespace(api=api, env=env)
    (rail,) = _maybe_append_skill_rail([], True, session)
    assert rail.capabilities == effective
    names = {tool.card.name for tool in build_robot_tools(api, env=env, planner_only=True)}
    assert names == set(_build_action_index(api, env=env, planner_only=True))
    assert ("goto_xyzr" in names) == ("motion.cartesian" in effective)

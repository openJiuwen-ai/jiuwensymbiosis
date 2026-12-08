# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Compare two execution traces, including the replay CLI exit codes."""

from __future__ import annotations

import json

import pytest

from jiuwensymbiosis.agent.trace_diff import TraceDiffError, compare_traces
from jiuwensymbiosis.cli import replay_main


def _trace(entries: list[dict], *, query: str = "pick the box", robot: str = "piper") -> dict:
    return {"query": query, "robot_name": robot, "entries": entries}


def _step(step: int, tool: str, *, success: bool = True, error: str | None = None, params: dict | None = None) -> dict:
    return {
        "step": step,
        "tool_name": tool,
        "input_params": {} if params is None else params,
        "success": success,
        "error": error,
        "duration_s": 0.1,
        "observation": {"ignored": True},
        "output_summary": "",
        "rail_events": [],
    }


def _write(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _pair(tmp_path, left: dict, right: dict):
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    _write(left_path, left)
    _write(right_path, right)
    return left_path, right_path


class TestCompareTraces:
    def test_identical_traces_have_no_differences(self, tmp_path):
        entries = [_step(1, "goto_xyzr", params={"x": 1}), _step(2, "close_gripper")]
        left, right = _pair(tmp_path, _trace(entries), _trace(entries))

        report = compare_traces(left, right)

        assert report.identical is True
        assert report.differences == []
        assert report.first_divergence is None
        assert report.left_query == report.right_query == "pick the box"
        assert report.left_robot == report.right_robot == "piper"
        assert (report.left_steps, report.right_steps) == (2, 2)
        assert (report.left_failures, report.right_failures) == (0, 0)

    def test_tool_sequence_marks_steps_only_on_one_side(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr"), _step(2, "close_gripper")]),
            _trace([_step(1, "goto_xyzr"), _step(2, "open_gripper")]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        kinds = [item["kind"] for item in report.differences]
        assert kinds == ["only_left", "only_right"]
        assert report.differences[0]["tool_name"] == "close_gripper"
        assert report.differences[1]["tool_name"] == "open_gripper"
        assert report.first_divergence["kind"] == "only_left"
        assert report.first_divergence["left_step"] == 2

    def test_same_tool_with_different_success(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "close_gripper", success=True)]),
            _trace([_step(1, "close_gripper", success=False, error="timeout")]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.left_failures == 0
        assert report.right_failures == 1
        changed = report.differences[0]
        assert changed["kind"] == "changed"
        assert changed["tool_name"] == "close_gripper"
        assert "success" in changed["fields"]
        assert "error" in changed["fields"]
        assert report.first_divergence["left_step"] == 1

    def test_same_tool_with_different_params(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": 1, "y": 0})]),
            _trace([_step(1, "goto_xyzr", params={"y": 0, "x": 2})]),
        )

        report = compare_traces(left, right)

        assert report.differences[0]["fields"] == ["input_params"]
        assert report.left_query == "pick the box"
        assert report.right_robot == "piper"

    def test_bad_json_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        good = tmp_path / "good.json"
        bad.write_text("{not json", encoding="utf-8")
        _write(good, _trace([_step(1, "goto_xyzr")]))

        with pytest.raises(TraceDiffError, match="not valid"):
            compare_traces(good, bad)
        with pytest.raises(TraceDiffError, match="does not exist"):
            compare_traces(tmp_path / "missing.json", good)


class TestReplayCompareCli:
    def test_identical_json_exits_0(self, tmp_path, capsys):
        entries = [_step(1, "goto_xyzr")]
        left, right = _pair(tmp_path, _trace(entries), _trace(list(entries)))

        code = replay_main([str(left), "--compare", str(right), "--json"])

        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["identical"] is True
        assert payload["left"]["steps"] == 1
        assert payload["differences"] == []

    def test_difference_exits_2(self, tmp_path, capsys):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", success=True)]),
            _trace([_step(1, "goto_xyzr", success=False, error="blocked")]),
        )

        code = replay_main([str(left), "--compare", str(right), "--json"])

        assert code == 2
        payload = json.loads(capsys.readouterr().out)
        assert payload["identical"] is False
        assert payload["first_divergence"]["fields"] == ["success", "error"]

    def test_bad_file_exits_1(self, tmp_path, capsys, caplog):
        good = tmp_path / "good.json"
        bad = tmp_path / "bad.json"
        _write(good, _trace([_step(1, "goto_xyzr")]))
        bad.write_text("[]", encoding="utf-8")

        assert replay_main([str(good), "--compare", str(bad)]) == 1
        assert "must be an object" in caplog.text
        assert capsys.readouterr().out == ""

    def test_single_replay_success_stays_0(self, tmp_path):
        # replay() binds its default stream at import, so the text check goes
        # through the same explicit stream the existing replay tests use.
        path = tmp_path / "one.json"
        _write(path, _trace([_step(1, "goto_xyzr", params={"x": 10})], query="pick the red box"))

        assert replay_main([str(path), "--text"]) == 0

    def test_json_without_compare_exits_1(self, tmp_path, caplog):
        path = tmp_path / "one.json"
        _write(path, _trace([_step(1, "goto_xyzr")]))

        assert replay_main([str(path), "--json"]) == 1
        assert "--compare" in caplog.text

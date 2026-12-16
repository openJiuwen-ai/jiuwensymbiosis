# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Compare two execution traces, including the replay CLI exit codes."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from jiuwensymbiosis.cli import _compare_traces_cli, replay_main
from jiuwensymbiosis.trace_diff import TraceDiffError, _values_equal, compare_traces, diff_loaded, render_text
from jiuwensymbiosis.trace_io import NONFINITE_FLOAT_KEY, NONFINITE_NAN

REPO_ROOT = Path(__file__).resolve().parents[3]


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

    def test_duplicate_tool_name_insertion_pairs_identical_calls(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace(
                [
                    _step(1, "goto_xyzr", params={"x": 1}),
                    _step(2, "close_gripper"),
                    _step(3, "goto_xyzr", params={"x": 3}),
                ]
            ),
            _trace(
                [
                    _step(1, "goto_xyzr", params={"x": 1}),
                    _step(2, "goto_xyzr", params={"x": 2}),
                    _step(3, "close_gripper"),
                ]
            ),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        kinds = [
            (item["kind"], item["tool_name"], item["left_step"], item["right_step"]) for item in report.differences
        ]
        assert kinds == [
            ("only_right", "goto_xyzr", None, 2),
            ("only_left", "goto_xyzr", 3, None),
        ]
        assert report.first_divergence["kind"] == "only_right"
        assert report.first_divergence["right_step"] == 2

    def test_same_name_param_change_is_still_changed(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": 1}), _step(2, "close_gripper")]),
            _trace([_step(1, "goto_xyzr", params={"x": 2}), _step(2, "close_gripper")]),
        )

        report = compare_traces(left, right)

        assert [item["kind"] for item in report.differences] == ["changed"]
        assert report.differences[0]["fields"] == ["input_params"]
        assert report.differences[0]["left_step"] == 1
        assert report.differences[0]["right_step"] == 1

    def test_integers_above_float_precision_are_not_equal(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"id": 2**63})]),
            _trace([_step(1, "goto_xyzr", params={"id": 2**63 + 1})]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.differences[0]["fields"] == ["input_params"]

    def test_true_is_not_equal_to_one(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"flag": True})]),
            _trace([_step(1, "goto_xyzr", params={"flag": 1})]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.differences[0]["fields"] == ["input_params"]

    def test_int_and_float_one_are_equal_and_key_order_does_not_matter(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": 1, "y": 0})]),
            _trace([_step(1, "goto_xyzr", params={"y": 0.0, "x": 1.0})]),
        )

        report = compare_traces(left, right)

        assert report.identical is True

    def test_nan_in_the_same_file_is_identical(self, tmp_path):
        path = tmp_path / "trace.json"
        _write(
            path,
            _trace(
                [
                    _step(
                        1,
                        "goto_xyzr",
                        params={"x": float("nan"), "pose": {"z": float("nan")}, "samples": [1.0, float("nan")]},
                    )
                ]
            ),
        )

        report = compare_traces(path, path)

        assert report.identical is True
        assert report.differences == []

    def test_nan_params_match_across_two_files(self, tmp_path):
        params = {"x": float("nan"), "pose": {"z": float("nan")}, "samples": [float("nan")]}
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params=params)]),
            _trace([_step(1, "goto_xyzr", params=params)]),
        )

        assert compare_traces(left, right).identical is True

    def test_nan_is_not_equal_to_a_number(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": float("nan")})]),
            _trace([_step(1, "goto_xyzr", params={"x": 1})]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.differences[0]["kind"] == "changed"
        assert report.differences[0]["fields"] == ["input_params"]

    def test_infinities_equal_themselves_but_not_each_other(self, tmp_path):
        positive, positive_again = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": float("inf")})]),
            _trace([_step(1, "goto_xyzr", params={"x": float("inf")})]),
        )
        assert compare_traces(positive, positive_again).identical is True

        negative, negative_again = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": float("-inf")})]),
            _trace([_step(1, "goto_xyzr", params={"x": float("-inf")})]),
        )
        assert compare_traces(negative, negative_again).identical is True

        negative, positive = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": float("-inf")})]),
            _trace([_step(1, "goto_xyzr", params={"x": float("inf")})]),
        )
        report = compare_traces(negative, positive)
        assert report.identical is False
        assert report.differences[0]["fields"] == ["input_params"]

    def test_one_sided_nan_is_a_param_change(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": float("nan")})]),
            _trace([_step(1, "goto_xyzr", params={})]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.differences[0]["fields"] == ["input_params"]

    def test_nan_error_equals_nan_error(self, tmp_path):
        left_trace = _trace([_step(1, "goto_xyzr")])
        right_trace = _trace([_step(1, "goto_xyzr")])
        left_trace["entries"][0]["error"] = float("nan")
        right_trace["entries"][0]["error"] = float("nan")
        left, right = _pair(tmp_path, left_trace, right_trace)

        assert compare_traces(left, right).identical is True

    def test_nan_success_is_not_true(self, tmp_path):
        left_trace = _trace([_step(1, "goto_xyzr", success=True)])
        right_trace = _trace([_step(1, "goto_xyzr")])
        right_trace["entries"][0]["success"] = float("nan")
        left, right = _pair(tmp_path, left_trace, right_trace)

        report = compare_traces(left, right)

        assert report.identical is False
        assert "success" in report.differences[0]["fields"]

    def test_nan_is_not_equal_to_the_string_nan(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": float("nan")})]),
            _trace([_step(1, "goto_xyzr", params={"x": "nan"})]),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.differences[0]["fields"] == ["input_params"]
        dumped = json.dumps(report.to_dict(), allow_nan=False)
        payload = json.loads(dumped)
        left_x = payload["differences"][0]["left"]["input_params"]["x"]
        right_x = payload["differences"][0]["right"]["input_params"]["x"]
        assert left_x == {NONFINITE_FLOAT_KEY: NONFINITE_NAN}
        assert right_x == "nan"
        assert left_x != right_x

    def test_duration_and_observation_are_ignored(self, tmp_path):
        left_entries = [_step(1, "goto_xyzr", params={"x": 1})]
        right_entries = [_step(1, "goto_xyzr", params={"x": 1})]
        left_entries[0]["duration_s"] = 9.9
        right_entries[0]["observation"] = {"pose": {"x": 99}}
        right_entries[0]["rail_events"] = [{"rail_name": "SafetyRail"}]
        left, right = _pair(tmp_path, _trace(left_entries), _trace(right_entries))

        assert compare_traces(left, right).identical is True

    def test_query_difference_is_metadata_not_identical(self, tmp_path):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr")], query="pick the box"),
            _trace([_step(1, "goto_xyzr")], query="place the box"),
        )

        report = compare_traces(left, right)

        assert report.identical is False
        assert report.metadata_fields == ["query"]
        assert report.differences == []
        assert report.first_divergence["kind"] == "metadata"

    def test_bad_json_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        good = tmp_path / "good.json"
        bad.write_text("{not json", encoding="utf-8")
        _write(good, _trace([_step(1, "goto_xyzr")]))

        with pytest.raises(TraceDiffError, match="not valid"):
            compare_traces(good, bad)
        with pytest.raises(TraceDiffError, match="does not exist"):
            compare_traces(tmp_path / "missing.json", good)

    def test_empty_object_is_not_a_trace(self, tmp_path):
        left, right = _pair(tmp_path, {}, {"entries": []})

        with pytest.raises(TraceDiffError, match="not a trace"):
            compare_traces(left, right)

    def test_unrelated_object_is_not_a_trace(self, tmp_path):
        left, right = _pair(tmp_path, {"foo": 1}, _trace([]))

        with pytest.raises(TraceDiffError, match="not a trace"):
            compare_traces(left, right)

    def test_missing_entries_without_identity_is_not_a_trace(self):
        with pytest.raises(TraceDiffError, match="not a trace"):
            diff_loaded({"query": "x"}, {"entries": []})

    def test_entries_null_or_object_is_not_an_array(self):
        with pytest.raises(TraceDiffError, match="must be an array"):
            diff_loaded({"entries": None}, {"entries": []})
        with pytest.raises(TraceDiffError, match="must be an array"):
            diff_loaded({"entries": {}}, {"entries": []})

    def test_entry_must_be_an_object(self, tmp_path):
        left, right = _pair(tmp_path, {"entries": [1]}, _trace([]))

        with pytest.raises(TraceDiffError, match=r"entries\[0\] must be an object"):
            compare_traces(left, right)

    def test_illegal_utf8_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        good = tmp_path / "good.json"
        bad.write_bytes(b"\xff\xfe{not utf-8")
        _write(good, _trace([_step(1, "goto_xyzr")]))

        with pytest.raises(TraceDiffError, match="cannot read"):
            compare_traces(good, bad)

    def test_conversation_id_without_entries_is_an_empty_trace(self, tmp_path):
        left, right = _pair(
            tmp_path,
            {"conversation_id": "c1", "query": "pick the box", "robot_name": "piper"},
            _trace([]),
        )

        report = compare_traces(left, right)

        assert report.identical is True
        assert report.left_steps == 0

    def test_lcs_budget_raises(self, tmp_path, monkeypatch):
        import jiuwensymbiosis.trace_diff as trace_diff

        monkeypatch.setattr(trace_diff, "MAX_TRACE_DIFF_STEPS", 1)
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr"), _step(2, "close_gripper")]),
            _trace([_step(1, "goto_xyzr")]),
        )

        with pytest.raises(TraceDiffError, match="LCS limit"):
            compare_traces(left, right)


class ProbeFloat(float):
    """float subclass used to lock ``isinstance(..., float)`` in ``_values_equal``."""


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        (True, 1, False),
        (False, 0, False),
        (True, True, True),
        (1, 1.0, True),
        (float("nan"), float("nan"), True),
        (float("nan"), "nan", False),
        (float("inf"), float("inf"), True),
        (float("-inf"), float("-inf"), True),
        (float("-inf"), float("inf"), False),
        (float("nan"), 1.0, False),
        (ProbeFloat("nan"), ProbeFloat("nan"), True),
        (ProbeFloat("nan"), float("nan"), True),
        (ProbeFloat("inf"), ProbeFloat("inf"), True),
        (ProbeFloat("-inf"), ProbeFloat("-inf"), True),
        (ProbeFloat("inf"), ProbeFloat("-inf"), False),
        (ProbeFloat("nan"), "nan", False),
    ],
)
def test_values_equal_table(left, right, equal):
    assert _values_equal(left, right) is equal
    assert _values_equal(right, left) is equal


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

    def test_nan_self_compare_exits_0(self, tmp_path, capsys):
        path = tmp_path / "trace.json"
        _write(path, _trace([_step(1, "goto_xyzr", params={"x": float("nan"), "ys": [float("nan")]})]))

        code = replay_main([str(path), "--compare", str(path), "--json"])

        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["identical"] is True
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

    def test_metadata_difference_exits_2(self, tmp_path, capsys):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr")], query="a"),
            _trace([_step(1, "goto_xyzr")], query="b"),
        )

        assert replay_main([str(left), "--compare", str(right), "--json"]) == 2
        payload = json.loads(capsys.readouterr().out)
        assert payload["metadata_fields"] == ["query"]
        assert payload["identical"] is False

    def test_text_report_exits_2(self, tmp_path, capsys):
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr", params={"x": 1})]),
            _trace([_step(1, "goto_xyzr", params={"x": 2})]),
        )

        assert replay_main([str(left), "--compare", str(right)]) == 2
        text = capsys.readouterr().out
        assert "identical: false" in text
        assert "changed goto_xyzr" in text
        assert render_text(compare_traces(left, right)) == text

    def test_bad_file_exits_1(self, tmp_path, capsys, caplog):
        good = tmp_path / "good.json"
        bad = tmp_path / "bad.json"
        _write(good, _trace([_step(1, "goto_xyzr")]))
        bad.write_text("[]", encoding="utf-8")

        assert replay_main([str(good), "--compare", str(bad)]) == 1
        assert "must be an object" in caplog.text
        assert capsys.readouterr().out == ""

    def test_empty_object_exits_1(self, tmp_path, capsys, caplog):
        left, right = _pair(tmp_path, {}, {})

        assert replay_main([str(left), "--compare", str(right)]) == 1
        assert "not a trace" in caplog.text
        assert capsys.readouterr().out == ""

    def test_illegal_utf8_exits_1(self, tmp_path, capsys, caplog):
        good = tmp_path / "good.json"
        bad = tmp_path / "bad.json"
        _write(good, _trace([_step(1, "goto_xyzr")]))
        bad.write_bytes(b"\xff\xfe{")

        assert replay_main([str(good), "--compare", str(bad)]) == 1
        assert "cannot read" in caplog.text
        assert capsys.readouterr().out == ""

    def test_oversized_trace_exits_1(self, tmp_path, capsys, caplog, monkeypatch):
        import jiuwensymbiosis.trace_diff as trace_diff

        monkeypatch.setattr(trace_diff, "MAX_TRACE_DIFF_STEPS", 1)
        left, right = _pair(
            tmp_path,
            _trace([_step(1, "goto_xyzr"), _step(2, "close_gripper")]),
            _trace([_step(1, "goto_xyzr")]),
        )

        assert replay_main([str(left), "--compare", str(right)]) == 1
        assert "LCS limit" in caplog.text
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

    def test_compare_rejects_text_and_open(self, tmp_path):
        left, right = _pair(tmp_path, _trace([_step(1, "goto_xyzr")]), _trace([_step(1, "goto_xyzr")]))

        with pytest.raises(SystemExit) as text_exc:
            replay_main([str(left), "--compare", str(right), "--text"])
        assert text_exc.value.code == 2

        with pytest.raises(SystemExit) as open_exc:
            replay_main([str(left), "--compare", str(right), "--open"])
        assert open_exc.value.code == 2

    def test_out_parameter_receives_json(self, tmp_path, capsys):
        left, right = _pair(tmp_path, _trace([_step(1, "goto_xyzr")]), _trace([_step(1, "goto_xyzr")]))
        buf = io.StringIO()

        code = _compare_traces_cli(str(left), str(right), as_json=True, out=buf)

        assert code == 0
        payload = json.loads(buf.getvalue())
        assert payload["identical"] is True
        assert capsys.readouterr().out == ""

    def test_explicit_out_does_not_redirect_fds(self, tmp_path, monkeypatch):
        left, right = _pair(tmp_path, _trace([_step(1, "goto_xyzr")]), _trace([_step(1, "goto_xyzr")]))
        redirected = []

        def _fail_machine_output(as_json):
            redirected.append(as_json)
            raise AssertionError("_machine_output must not run when out is set")

        monkeypatch.setattr("jiuwensymbiosis.cli._machine_output", _fail_machine_output)
        buf = io.StringIO()

        code = _compare_traces_cli(str(left), str(right), as_json=True, out=buf)

        assert code == 0
        assert redirected == []
        assert json.loads(buf.getvalue())["identical"] is True


def test_trace_diff_import_does_not_load_agent():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys
                import jiuwensymbiosis.trace_diff
                loaded = [name for name in sys.modules if name == "jiuwensymbiosis.agent" or name.startswith("openjiuwen")]
                assert not loaded, loaded
                """
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""

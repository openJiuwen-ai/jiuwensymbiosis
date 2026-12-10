# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Direct tests for ``jiuwensymbiosis.trace_io``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jiuwensymbiosis.trace_io import (
    NONFINITE_FLOAT_KEY,
    NONFINITE_NAN,
    NONFINITE_NEG_INF,
    NONFINITE_POS_INF,
    TraceFormatError,
    encode_nonfinite_float,
    is_failed_entry,
    json_ready,
    load_trace_entries,
    load_trace_log,
    read_trace_json,
    read_trace_json_strict,
)


def _reject_constant(name: str) -> None:
    raise AssertionError(f"non-RFC token {name}")


class TestReadTraceJson:
    def test_reads_utf8_object(self, tmp_path: Path):
        path = tmp_path / "trace.json"
        path.write_text('{"entries": []}', encoding="utf-8")

        assert read_trace_json(path) == {"entries": []}

    def test_rejects_illegal_utf8(self, tmp_path: Path):
        path = tmp_path / "bad.json"
        path.write_bytes(b"\xff\xfe{")

        with pytest.raises(UnicodeDecodeError):
            read_trace_json(path)

    def test_rejects_invalid_json(self, tmp_path: Path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")

        with pytest.raises(json.JSONDecodeError):
            read_trace_json(path)


class TestIsFailedEntry:
    def test_missing_success_is_not_failed(self):
        assert is_failed_entry({"tool_name": "goto_xyzr"}) is False

    def test_success_false_is_failed(self):
        assert is_failed_entry({"success": False}) is True

    def test_non_empty_error_is_failed(self):
        assert is_failed_entry({"success": True, "error": "timeout"}) is True

    def test_empty_error_is_not_failed(self):
        assert is_failed_entry({"success": True, "error": ""}) is False


class TestJsonReady:
    def test_nonfinite_tokens_are_distinct_from_nan_string(self):
        encoded = json_ready({"x": float("nan"), "label": "nan"})
        dumped = json.dumps(encoded, allow_nan=False)
        json.loads(dumped, parse_constant=_reject_constant)
        assert encoded["x"] == {NONFINITE_FLOAT_KEY: NONFINITE_NAN}
        assert encoded["label"] == "nan"
        assert encoded["x"] != encoded["label"]

    def test_infinities(self):
        encoded = json_ready({"hi": float("inf"), "lo": float("-inf")})
        json.dumps(encoded, allow_nan=False)
        assert encoded["hi"] == {NONFINITE_FLOAT_KEY: NONFINITE_POS_INF}
        assert encoded["lo"] == {NONFINITE_FLOAT_KEY: NONFINITE_NEG_INF}

    def test_encode_helper_matches_json_ready(self):
        assert encode_nonfinite_float(float("nan")) == json_ready(float("nan"))
        assert encode_nonfinite_float(float("inf")) == json_ready(float("inf"))
        assert encode_nonfinite_float(float("-inf")) == json_ready(float("-inf"))


class TestLoadTraceEntries:
    def test_entries_array(self):
        assert load_trace_entries({"entries": [{"tool_name": "goto_xyzr"}]}) == [{"tool_name": "goto_xyzr"}]

    def test_conversation_id_without_entries_is_empty(self):
        assert load_trace_entries({"conversation_id": "c1"}) == []

    def test_null_entries_is_not_an_array(self):
        with pytest.raises(TraceFormatError, match="must be an array"):
            load_trace_entries({"entries": None})

    def test_non_dict_entry(self):
        with pytest.raises(TraceFormatError, match=r"entries\[0\] must be an object"):
            load_trace_entries({"entries": [1]})

    def test_empty_object_is_not_a_trace(self):
        with pytest.raises(TraceFormatError, match="not a trace"):
            load_trace_entries({})


class TestLoadTraceLog:
    def test_missing_is_empty(self):
        assert load_trace_log({"entries": []}) == []

    def test_null_is_not_an_array(self):
        with pytest.raises(TraceFormatError, match="trace_log must be an array"):
            load_trace_log({"entries": [], "trace_log": None})

    def test_non_dict_event(self):
        with pytest.raises(TraceFormatError, match=r"trace_log\[0\] must be an object"):
            load_trace_log({"entries": [], "trace_log": ["x"]})


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_read_trace_json_strict_rejects_nonfinite_token(tmp_path: Path, token: str):
    path = tmp_path / "bad.json"
    path.write_text(f'{{"z": {token}}}', encoding="utf-8")

    with pytest.raises(ValueError, match=f"non-finite JSON constant: {token}"):
        read_trace_json_strict(path)


def test_read_trace_json_strict_accepts_float_marker(tmp_path: Path):
    path = tmp_path / "marker.json"
    path.write_text('{"__float__":"NaN"}', encoding="utf-8")

    assert read_trace_json_strict(path) == {NONFINITE_FLOAT_KEY: NONFINITE_NAN}

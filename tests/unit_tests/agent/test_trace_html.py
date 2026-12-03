# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.agent.trace_html.render_trace_html."""

from __future__ import annotations

import base64
import html as html_module
import re

import pytest
from PIL import Image

from jiuwensymbiosis.agent import trace_html
from jiuwensymbiosis.agent.trace_html import render_trace_html


def _sample_trace() -> dict:
    return {
        "conversation_id": "conv-1",
        "robot_name": "test_robot",
        "query": "pick the red box",
        "entries": [
            {
                "step": 1,
                "tool_name": "goto_xyzr",
                "input_params": {"x": 150, "y": 0, "z": 80},
                "success": True,
                "duration_s": 0.8,
                "error": None,
                "observation": {"pose": {"x": 150, "y": 0, "z": 80}},
                "frame_path": None,
                "output_summary": '{"ok": true}',
                "rail_events": [],
                "log_events": [],
            },
            {
                "step": 2,
                "tool_name": "close_gripper",
                "input_params": {"force_n": 10},
                "success": False,
                "duration_s": 1.2,
                "error": "ValueError: gripper timeout",
                "observation": None,
                "frame_path": None,
                "rail_events": [
                    {"rail_name": "RecoveryRail", "kind": "recover", "detail": {"home_ok": True}, "success": True},
                ],
                "log_events": [
                    {
                        "logger": "jiuwensymbiosis.rails.recovery",
                        "level": "WARNING",
                        "msg": "home() retried",
                        "ts": 0.0,
                    },
                ],
            },
        ],
        "trace_log": [
            {"logger": "jiuwensymbiosis.detector", "level": "WARNING", "msg": "detector unreachable", "ts": 0.0},
        ],
    }


def _jpeg_data_uri(raw: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def _assert_valid_logo_fallback(html: str) -> None:
    m = re.search(r'onerror="([^"]*)"', html)
    assert m, "onerror attribute not found"
    js = html_module.unescape(m.group(1))
    assert js.startswith("this.outerHTML='") and js.endswith("'"), (
        f"onerror JS must be this.outerHTML='<svg…>', got: {js[:60]!r}"
    )
    payload = js[len("this.outerHTML='") : -1]
    assert "'" not in payload, (
        "SVG payload must be single-quote-free or the JS '-literal closes "
        f"early (the original bug); got a bare ' in: {payload[:60]!r}"
    )
    assert payload.startswith("<svg") and payload.endswith("</svg>"), (
        f"onerror payload must be a full <svg>…</svg>, got: {payload[:60]!r}"
    )


class TestRenderTraceHtml:
    def test_report_header_and_summary(self):
        html = render_trace_html(_sample_trace())
        assert "test_robot" in html
        assert "conv-1" in html
        assert "pick the red box" in html
        assert "goto_xyzr" in html
        assert "close_gripper" in html
        assert "✅" in html
        assert "❌" in html
        assert "RecoveryRail" in html
        assert "recover" in html
        assert "home() retried" in html
        assert "detector unreachable" in html
        assert "2 step(s) recorded" in html
        assert "JiuwenSymbiosis" in html
        assert "data:image/png;base64," in html
        assert "cdn-img.gitcode.com" not in html
        _assert_valid_logo_fallback(html)

    @pytest.mark.parametrize(
        ("frame_path", "trace_file", "exists"),
        [
            pytest.param("absolute", None, True, id="absolute"),
            pytest.param("absolute", None, False, id="missing"),
            pytest.param("step.jpg", "trace.json", True, id="relative-to-trace"),
            pytest.param("traces/frames/run-1/step.jpg", "traces/trace.json", True, id="relative-to-workspace"),
            pytest.param("step.jpg", None, False, id="relative-without-trace"),
        ],
    )
    def test_frame_resolution(self, tmp_path, frame_path, trace_file, exists):
        frame = tmp_path / ("step.jpg" if frame_path == "absolute" else frame_path)
        if exists:
            frame.parent.mkdir(parents=True, exist_ok=True)
            frame.write_bytes(b"\xff\xd8\xff\xe0dummy")
        trace = _sample_trace()
        trace["entries"][0]["frame_path"] = str(frame) if frame_path == "absolute" else frame_path
        html = render_trace_html(trace, trace_path=tmp_path / trace_file if trace_file else None)
        if exists:
            assert _jpeg_data_uri(frame.read_bytes()) in html
            assert 'alt="step 1 before"' not in html
            assert "frame missing" not in html
        else:
            assert "frame missing" in html
            assert "data:image/jpeg;base64," not in html

    def test_html_escapes_angle_brackets(self):
        t = _sample_trace()
        # Error only renders on a failed step (new layout: error is a timeline
        # FAIL row + callout), so mark step 1 failed to surface the error text.
        t["entries"][0]["success"] = False
        t["entries"][0]["error"] = "ValueError: <script>bad & stuff"
        t["trace_log"][0]["msg"] = "a < b & c"
        html = render_trace_html(t)
        assert "<script>bad" not in html  # raw <script> must not survive
        assert "&lt;script&gt;bad" in html
        assert "a &lt; b &amp; c" in html

    def test_empty_report(self):
        t = _sample_trace()
        t["entries"] = []
        html = render_trace_html(t)
        assert "0 step(s) recorded" in html
        assert "✅ 0" in html
        assert "❌ 0" in html
        assert 'class="seg' not in html
        assert 'id="toolbar"' in html

    def test_output_summary_collapsed(self):
        t = _sample_trace()
        t["entries"][0]["output_summary"] = '{"ok": true, "n": 3}'
        html = render_trace_html(t)
        assert "<details><summary>output</summary>" in html
        assert "{&quot;ok&quot;: true, &quot;n&quot;: 3}" in html

    def test_step_details_and_timeline(self):
        t = _sample_trace()
        html = render_trace_html(t)
        assert 'class="error-callout"' in html
        assert "gripper timeout" in html
        assert html.count('class="timeline"') >= 1
        assert '<span class="badge fail">FAIL</span>' in html
        assert '<span class="badge ok">ok</span>' in html
        assert "RecoveryRail/recover" in html
        assert 'class="row output"' in html
        assert 'id="step-1"' in html
        assert 'id="step-2"' in html
        assert 'data-status="ok"' in html
        assert 'data-status="fail"' in html
        assert html.count('class="seg "') + html.count('class="seg fail"') == len(t["entries"])
        assert 'class="seg fail"' in html
        assert 'href="#step-1"' in html
        assert 'data-tip="[1] goto_xyzr' in html
        li2 = html.split('id="step-2"', 1)[1].split(">", 1)[0]
        assert "collapsed" not in li2
        assert 'class="step ok collapsed"' in html
        assert re.findall(r'<i style="width:(\d+)%">', html) == ["67", "100"]

    def test_logo_fallback_onerror_is_valid_js_when_png_missing(self, monkeypatch):
        # Missing PNG → _LOGO_SRC="" → <img src=""> fires onerror. Verify the
        # fallback JS is balanced (no bare ' closing the '-literal early — the
        # original SyntaxError bug) and carries a real <svg>…</svg>.
        monkeypatch.setattr(trace_html, "_LOGO_SRC", "")
        html = render_trace_html(_sample_trace())
        assert 'src=""' in html
        _assert_valid_logo_fallback(html)

    def test_before_after_frames_side_by_side(self, tmp_path):
        frames = [tmp_path / f"step_{step}.jpg" for step in range(3)]
        for frame, color in zip(frames, ("red", "green", "blue"), strict=True):
            Image.new("RGB", (2, 2), color).save(frame)
        trace = _sample_trace()
        trace["initial_frame_path"] = str(frames[0])
        for entry, frame in zip(trace["entries"], frames[1:], strict=True):
            entry["frame_path"] = str(frame)

        report = render_trace_html(trace)
        buttons = [
            (attributes, body)
            for attributes, body in re.findall(r"<button\b([^>]*)>(.*?)</button>", report, re.S)
            if 'class="frame-zoom"' in attributes
        ]
        expected = [
            (1, "before", frames[0]),
            (1, "after", frames[1]),
            (2, "before", frames[1]),
            (2, "after", frames[2]),
        ]
        for (attributes, body), (step, label, frame) in zip(buttons, expected, strict=True):
            assert f'data-step="{step}"' in attributes and f'data-label="{label}"' in attributes
            assert "<img " in body and f'src="{_jpeg_data_uri(frame.read_bytes())}"' in body

    def test_report_navigation(self):
        html = render_trace_html(_sample_trace())
        assert 'id="toolbar"' in html
        assert 'data-filter="all"' in html and 'class="active"' in html
        assert 'data-filter="fail"' in html
        assert 'data-filter="ok"' in html
        assert 'id="collapse-all"' in html
        assert 'id="expand-all"' in html
        assert '<dialog class="lightbox"' in html
        assert 'id="lightbox"' in html
        assert 'id="lb-img"' in html
        assert 'id="lb-close"' in html
        assert "<noscript>" in html

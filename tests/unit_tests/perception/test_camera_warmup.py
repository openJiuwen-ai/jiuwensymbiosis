# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""RealSense start-up waits until the depth image has filled in, not for a fixed number of frames."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.perception import camera as camera_module
from jiuwensymbiosis.perception.camera import RealSenseCamera

_FPS = 30.0


class _Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t


def _frameset(fill):
    if fill is None:
        return SimpleNamespace(get_depth_frame=lambda: None)
    data = np.zeros((10, 10), dtype=np.uint16)
    data.flat[: int(round(fill * 100))] = 1
    return SimpleNamespace(get_depth_frame=lambda: SimpleNamespace(get_data=lambda: data))


@pytest.fixture
def start_camera(monkeypatch):
    """Start a RealSenseCamera on a fake SDK whose i-th frame has depth fill ``fills(i)``; TimeoutError times out."""

    def start(fills):
        clock = _Clock()
        seen: list = []

        class _Pipeline:
            def start(self, _config):
                stream = SimpleNamespace(get_intrinsics=lambda: SimpleNamespace(fx=600, fy=600, ppx=320, ppy=240))
                sensor = SimpleNamespace(get_depth_scale=lambda: 0.001)
                return SimpleNamespace(
                    get_device=lambda: SimpleNamespace(first_depth_sensor=lambda: sensor),
                    get_stream=lambda _kind: SimpleNamespace(as_video_stream_profile=lambda: stream),
                )

            def wait_for_frames(self, timeout_ms):
                seen.append(fills(len(seen)))
                if seen[-1] is TimeoutError:
                    clock.t += timeout_ms / 1000.0
                    raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
                clock.t += 1.0 / _FPS
                return _frameset(seen[-1])

        config = SimpleNamespace(enable_device=lambda _serial: None, enable_stream=lambda *_args: None)
        rs = SimpleNamespace(
            pipeline=_Pipeline,
            config=lambda: config,
            align=lambda _stream: object(),
            stream=SimpleNamespace(color="color", depth="depth"),
            format=SimpleNamespace(bgr8="bgr8", z16="z16"),
        )
        monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
        monkeypatch.setattr(camera_module, "time", clock)
        assert RealSenseCamera("fake-serial").start() is True
        return seen, clock

    return start


def test_start_waits_while_depth_is_still_filling_in(start_camera):
    # ~30 % valid at first, climbing to ~83 % over 1.5 s, then flat.
    seen, clock = start_camera(lambda i: min(0.83, 0.30 + 0.53 * i / 45))
    assert seen[-1] == pytest.approx(0.83)  # did not stop while it was still climbing
    assert 1.5 <= clock.t <= 2.5


def test_a_stable_stream_is_ready_after_the_minimum_frames_and_one_window(start_camera):
    seen, clock = start_camera(lambda i: 0.8)
    assert len(seen) >= camera_module._SETTLE_MIN_FRAMES
    assert clock.t < 1.0


def test_a_stream_without_depth_keeps_the_fixed_warm_up(start_camera):
    seen, _clock = start_camera(lambda i: None)
    assert len(seen) == camera_module._SETTLE_MIN_FRAMES


def test_warm_up_is_bounded_when_depth_keeps_filling_in(start_camera):
    # Still rising by 7.5 % every half second when the bound is reached (it would level off at 6 s).
    _seen, clock = start_camera(lambda i: min(1.0, 0.1 + 0.005 * i))
    assert clock.t <= camera_module._SETTLE_MAX_S + 0.1


@pytest.mark.parametrize(
    "fills, said",
    [(lambda i: min(1.0, 0.1 + 0.005 * i), "still filling in"), (lambda i: TimeoutError, "not arrived yet")],
)
def test_warm_up_that_runs_out_says_whether_any_depth_arrived(start_camera, caplog, fills, said):
    with caplog.at_level(logging.WARNING, logger=camera_module.__name__):
        start_camera(fills)
    assert said in caplog.text

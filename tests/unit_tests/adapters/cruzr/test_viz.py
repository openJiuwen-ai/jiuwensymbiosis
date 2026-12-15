# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""DetectionViz debug window is a zero-side-effect no-op when disabled.

The visualizer is a hardware-debug aid; on headless CI / unit runs it must never import cv2,
open a window, or throw — so the default (disabled) path has to be fully inert."""

import sys

from jiuwensymbiosis.adapters.cruzr._viz import DetectionViz


def test_disabled_viz_is_inert():
    viz = DetectionViz(enabled=False)
    # No cv2/numpy captured, no panes rendered.
    assert viz._enabled is False
    assert viz._cv2 is None
    assert viz._panes == {}
    # Every call is a safe no-op (no exception, no state change).
    viz.update("waist", "box", object(), mask=object(), box=[0, 0, 1, 1], score=0.9, ok=True)
    viz.update("head", "table", None)
    viz.close()
    assert viz._panes == {}


def test_disabled_viz_never_imports_cv2():
    # Constructing a disabled viz must not pull cv2 into the interpreter (headless safety).
    had_cv2 = "cv2" in sys.modules
    DetectionViz(enabled=False)
    if not had_cv2:
        assert "cv2" not in sys.modules


class _FakeCv2:
    """Records HighGUI calls; image ops just pass frames through (no real window)."""

    COLOR_RGB2BGR = 0
    FONT_HERSHEY_SIMPLEX = 0
    BORDER_CONSTANT = 0

    def __init__(self):
        self.shown = []

    def cvtColor(self, img, _code):
        return img

    def putText(self, *_a, **_k):
        return None

    def copyMakeBorder(self, img, *_a, **_k):
        return img

    def imshow(self, name, _img):
        self.shown.append(name)

    def waitKey(self, _ms):
        return -1


def _enabled_viz_with_fake_cv2():
    import numpy as np

    viz = DetectionViz(enabled=False)
    fake = _FakeCv2()
    viz._enabled, viz._cv2, viz._np = True, fake, np
    return viz, fake


def test_viz_skips_window_off_main_thread():
    # A GUI host runs the task on a worker thread; HighGUI calls from there can hang forever,
    # so the window must not be touched — and the viz stays enabled for main-thread callers.
    import threading

    import numpy as np

    viz, fake = _enabled_viz_with_fake_cv2()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    worker = threading.Thread(target=viz.update, args=("head", "banana", frame))
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert fake.shown == []
    assert viz._enabled is True

    viz.update("head", "banana", frame)  # main thread → window refreshed
    assert fake.shown == [DetectionViz.WINDOW]

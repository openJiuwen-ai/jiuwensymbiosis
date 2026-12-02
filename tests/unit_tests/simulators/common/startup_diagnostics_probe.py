"""Subprocess probe for the simulation worker's startup and diagnostic output."""

import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS


def run(worker_dir: Path, mode: str) -> None:
    sys.path.insert(0, str(worker_dir))
    import worker

    worker.sys.platform = "linux"
    PreviewSettings = worker.PreviewSettings
    OrbitCamera = sys.modules[worker.__package__ + ".camera"].OrbitCamera
    logging.basicConfig(level=logging.INFO)

    cfg = NS(
        offline_cache=True,
        offline_cache_file_path="/actual/cache",
        offline_cache_max_size_of_files=123456,
        offline_cache_cleaning_policy="lru",
        offline_cache_cleaning_factor=0.25,
    )
    calls = []

    def init(**kwargs):
        calls.append("init")
        logging.getLogger("genesis").setLevel(logging.WARNING)

    sys.modules["genesis"] = NS(cuda="fake", init=init, destroy=lambda: calls.append("destroy"))
    nyx = ModuleType("gs_nyx")
    nyx.nyx_py_sdk = NS(startup=lambda: calls.append("nyx_startup"), shutdown=lambda: calls.append("nyx_shutdown"))
    sys.modules["gs_nyx"] = nyx
    sys.modules["gs_nyx.nyx_py_sdk"] = nyx.nyx_py_sdk

    def current_cfg():
        calls.append("current_cfg")
        return cfg

    sys.modules["quadrants"] = NS(lang=NS(impl=NS(current_cfg=current_cfg)))
    sys.modules["torch"] = NS(cuda=NS(current_stream=lambda: NS(synchronize=lambda: None)))

    class Runtime:
        def __init__(self, settings, directory, *, startup):
            with startup.phase("scene_build"):
                if mode == "build_failure":
                    raise RuntimeError("test build failure")
            self.settings = settings
            self.info = {"mode": "static_background", "instance_id": "test"}
            self.pose = self.initial_pose = OrbitCamera().snapshot()
            self.renderer = NS(read_rgb=lambda name: None, fov_y=60, render_counts={})
            self.robot = self.motion = self.indoor = None
            self.cameras = {}
            self.bodies = []
            self.steps = self.cycle = 0

        def frame_size(self, name):
            return (320, 240)

        def step(self):
            self.steps += 1

        def selection_snapshot(self):
            return None

        def close(self):
            calls.append("runtime_close")

        def close_renderer(self):
            calls.append("renderer_close")

        def build_renderer(self, settings):
            calls.append("renderer_build")

    class Mailbox:
        def __init__(self):
            self.states = []

        def read_control(self):
            ready = any(s["state"] == "ready" for s in self.states)
            settings = asdict(PreviewSettings())
            revision = 0
            if mode == "quality_change" and ready:
                settings["spp"] = 2
                revision = 1
            return {
                "settings": settings,
                "camera": OrbitCamera().snapshot(),
                "stream_epoch": 0,
                "streaming": False,
                "keyframe_request": 0,
                "config_revision": revision,
            }

        def write_status(self, state):
            self.states.append(state)

        def stopping(self):
            ready_count = sum(s["state"] == "ready" for s in self.states)
            return any(s["state"] == "failed" for s in self.states) or ready_count >= (
                2 if mode in {"quality_change", "unscoped_after_ready", "delayed_frame"} else 1
            )

    class Clock(worker.PhysicsClock):
        def __init__(self, dt):
            super().__init__(dt, monotonic=lambda: loop_time.now)

        def run_batch(self, *args, **kwargs):
            ready = any(s["state"] == "ready" for s in mailbox.states)
            if mode == "unscoped_before_ready" or (mode == "unscoped_after_ready" and ready):
                raise RuntimeError("test failure outside startup phases")
            return super().run_batch(*args, **kwargs)

        def render_ready(self):
            if mode == "delayed_frame" and not any(s.get("rendered_frames") == 0 for s in mailbox.states):
                return False
            return super().render_ready()

    # Advance the worker clock through its status/first-frame deadlines without wall-clock sleeps.
    loop_time = NS(now=10.0)

    def advance(seconds):
        loop_time.now += max(seconds, 0.001)

    worker.time = NS(monotonic=lambda: loop_time.now, sleep=advance)
    worker.create_runtime = Runtime
    worker.NvEncoder = lambda *a, **kw: NS(close=lambda: calls.append("encoder_close"))
    worker.PhysicsClock = Clock
    mailbox = Mailbox()
    worker.run_preview(mailbox, Path.cwd())
    assert "destroy" in calls and "nyx_shutdown" in calls
    assert calls.count("current_cfg") == 1
    assert any(s.get("startup", {}).get("current_phase") == "scene_build" for s in mailbox.states)
    ready = [s for s in mailbox.states if s["state"] == "ready"]
    if mode == "quality_change":
        assert ready[0]["startup"] == ready[-1]["startup"]
        assert ready[-1]["config_revision"] == 1
        assert calls.count("renderer_build") == 1
    if mode == "delayed_frame":
        waiting = [s for s in mailbox.states if s.get("rendered_frames") == 0]
        assert waiting and all(s["state"] == "starting" for s in waiting)
        assert all(s["startup"]["state"] == "running" for s in waiting)
        assert all(s["loading"]["state"] == "running" for s in waiting)
        assert ready[0]["startup"]["first_frame_ms"] is not None
        assert ready[0]["startup"]["total_ms"] >= ready[0]["startup"]["first_frame_ms"]
        assert ready[0]["startup"]["total_ms"] == ready[-1]["startup"]["total_ms"]
        assert not any(s["state"] == "starting" for s in mailbox.states[mailbox.states.index(ready[0]) + 1 :])
    print(json.dumps(mailbox.states[-1], allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])

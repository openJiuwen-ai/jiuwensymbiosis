"""Worker scheduling and the physics clock under load, cancellation and control changes."""

import copy
import importlib.util
import sys
from dataclasses import asdict, replace
from itertools import pairwise
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.simulators.common.camera import PreviewSettings
from jiuwensymbiosis.simulators.common.scheduling import PhysicsClock
from jiuwensymbiosis.simulators.common.startup_diagnostics import StartupDiagnostics


@pytest.fixture
def worker_loop(monkeypatch, tmp_path):
    state = SimpleNamespace(now=0.0, stopping=False, renders=0, encoders=0, commands=[], statuses=[], steps=[])

    def advance(seconds):
        state.now += seconds

    state.advance = advance
    state.command = {
        "settings": asdict(PreviewSettings()),
        "config_revision": 0,
        "stream_epoch": 0,
        "streaming": True,
        "camera": {"revision": 1},
        "keyframe_request": 0,
    }
    state.on_camera = state.on_render = state.on_encode_init = state.on_step = lambda: None
    state.on_ready = lambda: setattr(state, "stopping", True)
    state.current_base = None

    def stop_base():
        state.current_base = None

    def command_base(*args):
        state.current_base = args
        state.commands.append(args)

    def read_rgb(camera_name="observer"):
        state.renders += 1
        advance(0.020)
        state.on_render()
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros((2, 2, 3), dtype=np.uint8)))

    runtime = SimpleNamespace(
        info={"mode": "robot_mobile", "instance_id": "scene"},
        pose={"revision": 0},
        initial_pose={},
        motion=SimpleNamespace(active=False, result={}, accept_request=lambda *a, **kw: None, cancel=lambda *a: None),
        robot=SimpleNamespace(stop=stop_base, command=command_base, snapshot=lambda: {}),
        renderer=SimpleNamespace(read_rgb=read_rgb, fov_y=60, render_counts={}),
        cameras={},
        frame_size=lambda name: (1280, 720),
        bodies=[],
        indoor=None,
        steps=0,
        cycle=0,
        selection_snapshot=lambda: None,
        close=lambda: None,
    )

    def update_camera(camera):
        runtime.pose = camera.copy()
        state.on_camera()

    def step():
        runtime.steps += 1
        state.steps.append(state.current_base)
        advance(0.010)
        state.on_step()

    runtime.update_camera = update_camera
    runtime.step = step

    def write_status(status):
        state.statuses.append(status)
        if "steps" in status:
            state.on_ready()

    mailbox = SimpleNamespace(
        read_control=lambda: copy.deepcopy(state.command),
        write_status=write_status,
        write_frame=lambda *a: None,
        acknowledged=lambda: 100000,
        stopping=lambda: state.stopping,
    )

    def encoder(settings, **kwargs):
        state.encoders += 1
        state.on_encode_init()
        return SimpleNamespace(
            close=lambda: state.encoder_closes.append(settings),
            copy_ms=0,
            encode_ms=0,
            encode=lambda rgb, metadata, **kw: [{**metadata, "h264": b"frame"}],
        )

    def module(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    module("base_motion", measure=lambda robot: {})
    module("camera", PreviewSettings=PreviewSettings)
    module("encoding", NvEncoder=encoder, SoftwareEncoder=encoder)
    module("ipc", Mailbox=object)
    module("scene_catalog", resolve_scene=lambda _: None, validate_material_bundle=lambda _: None)
    module("scene_runtime", create_runtime=lambda *a, **kw: runtime, reset_runtime=lambda *a, **kw: (runtime, {}))
    module("quadrants")
    module("scheduling", PhysicsClock=lambda dt: PhysicsClock(dt, monotonic=lambda: state.now))
    module("startup_diagnostics", StartupDiagnostics=lambda **kw: StartupDiagnostics(**kw, clock=lambda: state.now))
    module("usd_scene", prepare_static_stage=lambda *a: None)
    module(
        "genesis",
        cuda="cuda",
        cpu="cpu",
        metal="metal",
        init=lambda **kw: setattr(state, "backend", kw["backend"]),
        destroy=lambda: None,
    )
    sdk = module("gs_nyx.nyx_py_sdk", startup=lambda: None, shutdown=lambda: None)
    module("gs_nyx", nyx_py_sdk=sdk)
    module("torch", cuda=SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: None)))
    worker = importlib.import_module("jiuwensymbiosis.simulators.common.worker")
    monkeypatch.setattr(worker, "measure", lambda robot: {})
    from jiuwensymbiosis.simulators.common import encoding

    monkeypatch.setattr(encoding, "SoftwareEncoder", encoder)
    monkeypatch.setattr(worker, "NvEncoder", encoder)
    monkeypatch.setattr(worker, "create_runtime", lambda *a, **kw: runtime)
    monkeypatch.setattr(worker, "reset_runtime", lambda *a, **kw: (runtime, {}))
    monkeypatch.setattr(worker, "PhysicsClock", lambda dt: PhysicsClock(dt, monotonic=lambda: state.now))
    monkeypatch.setattr(worker, "StartupDiagnostics", lambda **kw: StartupDiagnostics(**kw, clock=lambda: state.now))
    monkeypatch.setattr(worker.sys, "platform", "linux")
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: state.now, sleep=advance))
    state.run = lambda: worker.run_preview(mailbox, tmp_path)
    state.worker = worker
    state.runtime = runtime
    state.directory = tmp_path
    state.encoder_closes = []
    return state


@pytest.mark.parametrize("requested, expected", [(None, "cpu"), ("cpu", "cpu"), ("metal", "metal")])
def test_macos_physics_backend_keeps_the_worker_contract(worker_loop, monkeypatch, requested, expected):
    state = worker_loop
    monkeypatch.setattr(state.worker.sys, "platform", "darwin")
    if requested is None:
        monkeypatch.delenv("JIUWEN_GENESIS_MACOS_BACKEND", raising=False)
    else:
        monkeypatch.setenv("JIUWEN_GENESIS_MACOS_BACKEND", requested)
    state.run()
    assert state.backend == expected
    assert state.statuses[-1]["state"] == "ready"
    assert state.statuses[-1]["physics_backend"] == expected


def test_macos_invalid_backend_fails_before_scene_or_encoder(worker_loop, monkeypatch):
    state = worker_loop
    monkeypatch.setattr(state.worker.sys, "platform", "darwin")
    monkeypatch.setenv("JIUWEN_GENESIS_MACOS_BACKEND", "invalid")
    state.run()
    assert state.encoders == 0
    assert state.statuses[-1]["state"] == "failed"
    assert state.statuses[-1]["startup"]["failed_phase"] == "genesis_init"


def capture_request():
    return {"id": "test", "config_revision": 0, "scene_instance_id": "scene", "camera_revision": 1, "expires_at": 10}


def test_invalid_capture_is_rejected_while_physics_blocks_render(worker_loop):
    state = worker_loop
    state.command["capture"] = {**capture_request(), "camera_revision": 0}
    state.on_camera = lambda: state.advance(0.100)

    state.run()

    assert state.renders == 0
    waiting = [status for status in state.statuses if status.get("rendered_frames") == 0]
    assert waiting and all(status["state"] == "starting" for status in waiting)
    assert all(status["loading"]["state"] == "running" for status in waiting)
    assert all("已就绪" not in status["message"] for status in waiting)
    assert state.statuses[-1]["capture_result"] == {"id": "test", "error": "capture_failed"}


def test_stop_during_capture_prevents_an_extra_video_render(worker_loop):
    state = worker_loop
    state.command["capture"] = capture_request()
    state.on_render = lambda: setattr(state, "stopping", True)

    state.run()

    assert state.renders == 1
    assert not (state.directory / "capture-test.jpg").exists()
    assert all(status["state"] != "failed" for status in state.statuses)


def test_cancel_during_capture_removes_the_late_image(worker_loop):
    state = worker_loop
    state.command["capture"] = capture_request()
    state.on_render = lambda: state.command.update(capture=None)
    state.on_ready = lambda: None
    state.cleaned_before_exit = False

    def step():
        if state.renders:
            state.cleaned_before_exit = not (state.directory / "capture-test.jpg").exists()
            state.stopping = True

    state.on_step = step
    state.run()

    assert state.cleaned_before_exit
    assert all(status["state"] != "failed" for status in state.statuses)


@pytest.mark.parametrize("slot, filename", [("capture", "capture-test.jpg"), ("scene_query", "query-test.json")])
def test_non_object_control_replaces_request_with_pending_file(worker_loop, slot, filename):
    state = worker_loop
    state.runtime.query_truth = lambda *args: {"objects": []}
    state.command[slot] = (
        capture_request() if slot == "capture" else {**capture_request(), "operation": "scene", "params": {}}
    )
    path = state.directory / filename

    def ready():
        if path.exists():
            state.command[slot] = [1]
        elif state.command[slot] == [1] and state.statuses[-1]["state"] == "ready":
            state.stopping = True

    state.on_ready = ready
    state.on_step = lambda: setattr(state, "stopping", True) if state.now > 1.0 else None
    state.run()

    assert state.command[slot] == [1]
    assert not path.exists()
    assert state.statuses[-1]["state"] == "ready"
    assert state.statuses[-1][f"{slot}_result"]["error"]


def test_encoder_rebuild_cannot_apply_a_stale_motion_lease(worker_loop):
    state = worker_loop

    def ready():
        state.command.update(
            stream_epoch=1,
            base_command={
                "id": "stale",
                "scene_instance_id": "scene",
                "config_revision": 0,
                "expires_at": state.now + 0.100,
                "vx": 0.1,
                "vy": 0,
                "wz": 0,
            },
        )

    def encoder_init():
        if state.encoders == 2:
            state.advance(0.200)
            state.command["base_command"] = None

    state.on_ready = ready
    state.on_encode_init = encoder_init
    state.on_step = lambda: setattr(state, "stopping", True)

    state.run()

    assert state.encoders == 2
    assert state.commands == []
    assert state.steps == [None]
    assert all(status["state"] != "failed" for status in state.statuses)


def test_unconfigured_arm_request_does_not_destroy_scene(worker_loop):
    state = worker_loop
    state.command["base_motion"] = {
        "id": "arm-invalid",
        "kind": "arm",
        "scene_instance_id": "scene",
        "config_revision": 0,
        "lease_until": state.now + 10,
        "cancelled": False,
    }
    state.on_ready = lambda: setattr(state, "stopping", bool(state.steps and state.renders))
    state.on_camera = lambda: state.advance(0.100)
    state.run()
    assert state.steps
    ready = [s for s in state.statuses if s.get("state") == "ready"]
    assert ready and not any(s.get("state") == "failed" for s in state.statuses)
    result = ready[-1]["base_motion"]
    assert result["id"] == "arm-invalid" and not result["ok"]
    assert result["stop_confirmation"] == "unknown"


def test_configuration_switch_updates_settings_through_the_reconfigurator(worker_loop):
    state = worker_loop
    target = replace(PreviewSettings(), fps=30)

    def ready():
        current = state.statuses[-1]
        if state.command["config_revision"] == 0:
            state.command.update(config_revision=1, settings=asdict(target))
        elif current.get("config_revision") == 1:
            state.stopping = True

    state.on_ready = ready
    state.run()

    ready_statuses = [status for status in state.statuses if status.get("state") == "ready"]
    assert ready_statuses[-1]["config_revision"] == 1
    assert ready_statuses[-1]["settings"]["fps"] == 30
    assert ready_statuses[-1]["reconfigure_error"] is None
    assert state.encoders == 2
    assert all(status["state"] != "failed" for status in state.statuses)


def test_failed_configuration_switch_keeps_old_settings_and_reports_the_error(worker_loop, monkeypatch):
    state = worker_loop
    target = replace(PreviewSettings(), fps=30)
    original = state.worker._encoder_type

    def failing_factory(settings):
        if settings.fps == 30:
            return lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("nvenc unavailable"))
        return original(settings)

    monkeypatch.setattr(state.worker, "_encoder_type", failing_factory)

    def ready():
        if state.command["config_revision"] == 0:
            state.command.update(config_revision=1, settings=asdict(target))
        elif state.statuses[-1].get("config_revision") == 1:
            state.stopping = True

    state.on_ready = ready
    state.run()

    ready_statuses = [status for status in state.statuses if status.get("state") == "ready"]
    final = ready_statuses[-1]
    assert final["config_revision"] == 1
    assert final["settings"]["fps"] == 60
    assert "切换失败" in final["reconfigure_error"]
    assert all(status["state"] != "failed" for status in state.statuses)


def test_malformed_control_requests_stay_request_scoped(worker_loop, caplog, monkeypatch):
    state = worker_loop
    state.command["capture"] = {**capture_request(), "include_depth": True}
    state.command["pick"] = "not-an-object"
    state.command["scene_query"] = {
        "id": "query-bad",
        "operation": "scene",
        "params": [],
        "scene_instance_id": "scene",
        "config_revision": 0,
        "expires_at": 10,
    }
    state.command["reset"] = {"id": "reset-bad"}
    state.command["base_command"] = {
        "id": "base-bad",
        "vx": "fast",
        "vy": 0,
        "wz": 0,
        "scene_instance_id": "scene",
        "config_revision": 0,
        "expires_at": 10,
    }
    state.command["base_motion"] = {"id": "motion-bad", "kind": "arm", "cancelled": 1}

    parsed = []
    original_parse = state.worker.parse_pick_request

    def parse_pick(message):
        parsed.append(message)
        return original_parse(message)

    monkeypatch.setattr(state.worker, "parse_pick_request", parse_pick)
    state.on_ready = lambda: None
    state.on_step = lambda: setattr(state, "stopping", True) if state.runtime.steps >= 10 else None
    state.run()

    ready = [status for status in state.statuses if status.get("state") == "ready"]
    final = state.statuses[-1]
    assert ready and final["state"] == "ready"
    assert final["capture_result"]["error"] == "capture_failed"
    assert final["pick_result"]["error"]
    assert final["scene_query_result"]["error"]
    assert final["reset_result"]["error"]
    assert final["base_command_result"]["applied"] is False
    assert final["base_command_result"]["error"]
    assert final["base_motion"]["reason"] == "invalid_request"
    assert final["base_motion"]["id"] == "motion-bad"
    assert state.commands == []
    assert parsed == ["not-an-object"]
    warnings = [record for record in caplog.records if "rejected" in record.message]
    assert len(warnings) == 6
    assert len([status for status in state.statuses if "steps" in status]) == 1


def test_valid_control_can_correct_a_rejected_request_with_the_same_id(worker_loop):
    state = worker_loop
    state.command["scene_query"] = {
        "id": "query",
        "operation": "scene",
        "params": [],
        "scene_instance_id": "scene",
        "config_revision": 0,
        "expires_at": 10,
    }
    state.runtime.query_truth = lambda *args: {"objects": []}
    received = []

    def ready():
        received.append(state.statuses[-1]["scene_query_result"])
        state.command["scene_query"]["params"] = {}
        state.stopping = len(received) >= 2

    state.on_ready = ready
    state.on_step = lambda: setattr(state, "stopping", True) if state.now > 1.0 else None
    state.run()

    assert received[0]["error"]
    assert received[1]["id"] == "query"
    assert "error" not in received[1]


def test_cached_invalid_motion_blocks_manual_base_until_the_slot_is_corrected(worker_loop):
    state = worker_loop
    common = {"scene_instance_id": "scene", "config_revision": 0}
    state.command["base_command"] = {**common, "id": "pulse", "vx": 0.1, "vy": 0, "wz": 0, "expires_at": 10}
    state.command["base_motion"] = {**common, "id": "motion", "lease_until": 10, "cancelled": 0}
    accepted = []
    state.runtime.motion.accept_request = lambda request, **_: accepted.append(request)
    state.on_ready = lambda: None

    def step():
        if state.runtime.steps == 5:
            assert state.commands == []
            state.command["base_motion"]["cancelled"] = False
        if state.runtime.steps == 10:
            state.stopping = True

    state.on_step = step
    state.run()

    assert accepted[0] is None
    assert any(request and request["cancelled"] is False for request in accepted)
    assert len(state.commands) == 1
    assert all(status["state"] != "failed" for status in state.statuses)


def test_rgbd_capture_reports_depth_and_the_base_sample(worker_loop):
    state = worker_loop
    runtime = state.runtime
    runtime.robot.bounds = np.array([[0.1, 0.1, 0.0], [0.3, 0.3, 0.2]])
    runtime.renderer.last_camera = {"T_world_camera": np.eye(4).tolist()}
    state.worker.measure = lambda robot: {"position_m": [0.0, 0.0, 0.0], "body_yaw_rad": 0.0}

    def read_rgbd(name, *, stride, check):
        check()
        return np.zeros((4, 6, 3), dtype=np.uint8), np.zeros((4, 6), dtype=np.float32)

    runtime.renderer.read_rgbd = read_rgbd
    state.command["capture"] = {**capture_request(), "camera_name": "wrist", "include_depth": True, "depth_stride": 8}
    seen = {}

    def on_ready():
        if state.renders:
            seen["depth_bytes"] = (state.directory / "capture-test.npz").stat().st_size
        state.stopping = bool(state.steps and state.renders)

    state.on_ready = on_ready
    state.run()

    final = state.statuses[-1]
    assert final["state"] == "ready"
    result = final["capture_result"]
    assert (result["width"], result["height"]) == (6, 4)
    assert result["base_sample"] == {"position_m": [0.0, 0.0, 0.0], "body_yaw_rad": 0.0}
    assert result["body_bounds_m"] == [[0.1, 0.1, 0.0], [0.3, 0.3, 0.2]]
    # The worker deletes the pending depth file on exit; it must exist while live.
    assert seen["depth_bytes"] > 0


def test_rgbd_check_treats_a_non_object_replacement_as_cancellation(worker_loop):
    state = worker_loop
    state.command["capture"] = {**capture_request(), "camera_name": "wrist", "include_depth": True}
    cancelled = []

    def read_rgbd(name, *, stride, check):
        state.command["capture"] = "not-an-object"
        try:
            check()
        except ValueError as exc:
            cancelled.append(str(exc))
            raise
        pytest.fail("capture continued with a malformed replacement")

    state.runtime.renderer.read_rgbd = read_rgbd
    state.run()

    assert cancelled == ["RGB-D capture cancelled or expired"]
    assert state.statuses[-1]["state"] != "failed"
    assert state.statuses[-1]["capture_result"]["error"] == "capture_failed"


def test_unconfirmed_cleanup_fails_the_worker_instead_of_reporting_ready(worker_loop, monkeypatch):
    state = worker_loop
    from jiuwensymbiosis.simulators.common import reconfigurator

    def cleanup_failure(self, *args, **kwargs):
        raise reconfigurator.ReconfigurationCleanupError("old world release unconfirmed", ())

    monkeypatch.setattr(reconfigurator.Reconfigurator, "apply", cleanup_failure)
    state.on_ready = lambda: state.command.update(config_revision=1) if state.steps else None
    state.run()

    ready = [status for status in state.statuses if status.get("state") == "ready"]
    final = state.statuses[-1]
    assert ready
    assert final["state"] == "failed"
    assert "unconfirmed" in final["message"]
    assert all(status.get("config_revision") != 1 for status in ready)


def test_fatal_renderer_rollback_leaves_no_replacement_or_second_encoder_close(worker_loop):
    state = worker_loop
    initial = PreviewSettings()
    state.runtime.close_renderer = lambda: None

    def fail_renderer(settings):
        raise RuntimeError(f"renderer {settings.width} failed")

    state.runtime.build_renderer = fail_renderer
    state.on_ready = lambda: state.command.update(
        config_revision=1, settings=asdict(replace(initial, width=960, height=540))
    )
    state.run()

    assert state.statuses[-1]["state"] == "failed"
    assert "renderer 1280 failed" in state.statuses[-1]["message"]
    assert state.encoders == 1
    assert state.encoder_closes == [initial]


def test_failed_video_reconnect_does_not_close_the_old_encoder_twice(worker_loop):
    state = worker_loop
    runtime_closed = []
    state.runtime.close = lambda: runtime_closed.append(True)
    state.on_ready = lambda: state.command.update(stream_epoch=1)

    def fail_reconnect():
        if state.encoders > 1:
            raise RuntimeError("reconnect encoder unavailable")

    state.on_encode_init = fail_reconnect
    state.run()

    assert state.statuses[-1]["state"] == "failed"
    assert "reconnect encoder unavailable" in state.statuses[-1]["message"]
    assert state.encoder_closes == [PreviewSettings()]
    assert runtime_closed == [True]


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_physics_catches_up_after_a_slow_render_across_control_batches():
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    wall.advance(0.100)  # One reference-quality frame blocks the sole GPU owner.
    batches = []
    while clock.next_step <= wall():
        batches.append(clock.run_batch(lambda: wall.advance(0.001)))
        if len(batches) == 1:
            assert not clock.render_ready()
            assert wall() < 0.110  # Control/stop gets serviced between batches.

    assert len(batches) > 1
    assert sum(batches) == 13  # The former eight-step cap silently lost this debt.
    assert clock.render_ready()
    assert clock.dt == 1 / 120
    assert clock.snapshot()["dropped_wall_time_s"] == 0


def test_extreme_stall_is_reported_instead_of_hidden_as_realtime_progress():
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    wall.advance(2.0)  # A stalled driver or GPU exceeds the explicit 0.5 s limit.
    clock.run_batch(lambda: wall.advance(0.001))
    status = clock.snapshot()

    assert status["overload_events"] == 1
    assert 1.4 < status["dropped_wall_time_s"] < 1.6
    assert status["lag_s"] <= 0.5
    assert status["real_time_factor"] < 0.1
    assert clock.dt == 1 / 120


def test_slow_frames_retain_120_hz_physics_without_reducing_the_timestep():
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    frames = 0
    while frames < 100:
        clock.run_batch(lambda: wall.advance(0.001))
        if clock.render_ready():
            frames += 1
            wall.advance(0.100)
            clock.mark_render()
    while clock.next_step <= wall():
        clock.run_batch(lambda: wall.advance(0.001))

    status = clock.snapshot()
    assert 119 <= status["actual_hz"] <= 120
    assert 0.99 <= status["real_time_factor"] <= 1
    assert status["dropped_wall_time_s"] == 0
    assert status["overload_events"] == 0
    assert status["dt_s"] == 1 / 120


def test_stop_can_interrupt_a_batch_and_debt_survives_between_batches():
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    wall.advance(0.100)
    steps = 0

    def step():
        nonlocal steps
        steps += 1
        wall.advance(0.001)

    assert clock.run_batch(step, stopping=lambda: steps == 3) == 3
    assert not clock.render_ready()
    assert clock.snapshot()["simulated_s"] == pytest.approx(0.025)
    assert clock.run_batch(step, stopping=lambda: True) == 0
    assert steps == 3
    while clock.next_step <= wall():
        clock.run_batch(step)
    assert steps == 13


def test_fast_steps_still_yield_control_at_the_hard_batch_cap():
    wall = FakeTime()
    clock = PhysicsClock(0.001, monotonic=wall)
    wall.advance(0.400)

    assert clock.run_batch(lambda: None) == 64
    assert not clock.render_ready()
    assert clock.snapshot()["dropped_wall_time_s"] == 0


def test_new_clock_after_configuration_pause_does_not_fake_catchup_steps():
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    wall.advance(0.050)
    clock.run_batch(lambda: None)
    wall.advance(10)  # Scene/renderer replacement intentionally pauses physics.
    clock = PhysicsClock(1 / 120, monotonic=wall)

    assert clock.run_batch(lambda: pytest.fail("No step is due yet")) == 0
    assert clock.snapshot()["simulated_s"] == 0
    assert clock.snapshot()["dropped_wall_time_s"] == 0
    wall.advance(1 / 120)
    assert clock.run_batch(lambda: None) == 1


@pytest.mark.parametrize("step_cost", [1 / 120, 0.0083])
def test_physics_near_capacity_keeps_video_alive_without_a_dropped_time_event(step_cost):
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    wall.advance(0.100)
    clock.mark_render()
    frames = []
    while wall() < 2:
        clock.run_batch(lambda: wall.advance(step_cost))
        if clock.render_ready():
            # Near-capacity physics can keep stable debt below the drop limit.
            assert clock.snapshot()["overload_events"] == 0
            frames.append(wall())
            wall.advance(0.100)
            clock.mark_render()
            assert not clock.render_ready()

    assert len(frames) >= 3
    assert all(0.5 <= b - a <= 0.7 for a, b in pairwise(frames))
    assert clock.snapshot()["dropped_wall_time_s"] == 0


def test_sustained_slow_physics_keeps_a_bounded_degraded_picture_and_stop():
    wall = FakeTime()
    clock = PhysicsClock(1 / 120, monotonic=wall)
    wall.advance(1 / 120)
    frames = []
    while wall() < 10:
        batch_started = wall()
        assert clock.run_batch(lambda: wall.advance(0.010)) == 1
        assert wall() - batch_started == pytest.approx(0.010)
        if clock.render_ready():
            frames.append(wall())
            wall.advance(0.100)
            clock.mark_render()
            assert not clock.render_ready()  # Capture and video share one budget.

    late_frames = [t for t in frames if t > 5]
    assert len(late_frames) >= 5  # Cannot freeze permanently when physics is slow.
    assert all(0.5 <= b - a <= 0.7 for a, b in pairwise(late_frames))
    assert wall() - late_frames[-1] < 0.7
    status = clock.snapshot()
    assert status["degraded"] is True
    assert status["dropped_wall_time_s"] > 0
    assert status["real_time_factor"] < 1
    assert status["dt_s"] == 1 / 120
    assert clock.run_batch(lambda: pytest.fail("Stop must prevent another step"), stopping=lambda: True) == 0

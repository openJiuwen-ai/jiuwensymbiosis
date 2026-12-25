"""Camera boundaries and real process ownership, using a CPU-only child."""

import importlib.util
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.simulators.common import preview, worker_python


def wait_for(predicate, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError("Child did not reach expected state")


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(preview.sys, "platform", "linux")
    worker = tmp_path / "cpu_worker.py"
    worker.write_text(
        "import sys, time, uuid\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(preview._WORKER.parent)!r})\n"
        "from ipc import Mailbox\n"
        "assert not any(k.startswith('openjiuwen') for k in sys.modules)\n"
        "mailbox = Mailbox(Path(sys.argv[1]))\nstep = 0\n"
        "scene_key = scene_id = None\n"
        "while not mailbox.stopping():\n"
        "    command = mailbox.read_control()\n    step += 1\n"
        "    key = command['settings']['scene_id']\n"
        "    if key != scene_key: scene_key, scene_id = key, uuid.uuid4().hex\n"
        "    mailbox.write_status({'scene': {'instance_id':scene_id},\n"
        "        'robot':{'control_mode':'wheel_velocity_physics'}, 'measured_at':time.monotonic(),\n"
        "        'state':'ready', 'steps':step, 'streaming':command['streaming'],\n"
        "        'revision':command['camera']['revision'], 'settings':command['settings'],\n"
        "        'config_revision':command.get('config_revision',0)})\n"
        "    time.sleep(.02)\n"
        "mailbox.close()\n"
    )
    monkeypatch.setattr(preview, "_WORKER", worker)
    original = importlib.util.find_spec
    monkeypatch.setattr(
        preview.importlib.util,
        "find_spec",
        lambda name: (
            object() if name in {"genesis", "gs_nyx_plugin", "aiortc", "av", "PyNvVideoCodec"} else original(name)
        ),
    )
    instance = preview.SimulationPreview(state_dir=tmp_path / "state")
    yield instance
    instance.stop()


def test_import_and_status_do_not_load_optional_sdks(tmp_path):
    code = "import sys; from jiuwensymbiosis.simulators.common.stream import PreviewStream; s=PreviewStream(); assert s.status()['state']=='stopped'; assert not ({'genesis','gs_nyx','gs_nyx_plugin','aiortc','av','PyNvVideoCodec','nicegui','jiuwensymbiosis_gui'} & sys.modules.keys())"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=30)
    instance = preview.SimulationPreview(state_dir=tmp_path / "unused")
    assert instance.status()["state"] == "stopped"
    assert not instance.state_dir.exists()


def test_worker_asset_import_keeps_sdk_lookup_and_agent_isolation(tmp_path):
    code = (
        "import sys, importlib.util\n"
        f"sys.path.insert(0, {str(preview._WORKER.parent)!r})\n"
        "before = importlib.util.find_spec('genesis')\n"
        "import scene_catalog\n"
        "after = importlib.util.find_spec('genesis')\n"
        "assert (before.origin if before else None) == (after.origin if after else None)\n"
        "assert not {'openjiuwen', 'jiuwensymbiosis', 'torch', 'genesis'} & sys.modules.keys()\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, check=True, timeout=30)


def test_standalone_worker_can_query_truth_without_the_host_package(tmp_path):
    code = """
import runpy
import sys
from importlib import import_module
from types import SimpleNamespace

# An editable installation must not hide a dependency on the host package.
sys.modules["jiuwensymbiosis"] = None
worker = runpy.run_path(sys.argv[1])
runtime = import_module("..genesis.scene_runtime", worker["__package__"])
scene = SimpleNamespace(
    truth=None, source=None, robot=None, motion=None, bodies=[], cycle=0, steps=12,
    settings=SimpleNamespace(scene_id="demo", dt=0.01), info={"instance_id": "scene-1"},
)
query = runtime.RuntimeScene.query_truth
page = query(scene, "list_entities", {})
assert page["source"] == "simulation_ground_truth"
assert page["frame"] == "world" and page["units"]["length"] == "m"
entity = query(scene, "entity_state", {
    "snapshot_id": page["snapshot_id"], "entity_id": page["entities"][0]["entity_id"],
})
assert entity["snapshot_id"] == page["snapshot_id"]
assert entity["entity"]["kind"] == "ground"
assert not {"openjiuwen", "openjiuwen_py", "torch", "genesis"} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-c", code, str(preview._WORKER)],
        cwd=tmp_path,
        env=preview._worker_environment(),
        check=True,
        timeout=30,
    )


def test_concurrent_start_disconnect_and_stop_own_exactly_one_child(manager):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: manager.start(), range(4)))
    assert len({r["pid"] for r in results}) == 1
    wait_for(lambda: manager.status()["state"] == "ready")
    pid = manager.status()["pid"]
    manager.set_streaming(True)
    wait_for(lambda: manager.status().get("streaming"))
    for _ in range(100):
        manager.camera_command("orbit", dx=0.01)
    manager.set_streaming(False)
    wait_for(lambda: manager.status().get("revision") == 100 and manager.status().get("streaming") is False)
    before = manager.status()["steps"]
    wait_for(lambda: manager.status()["steps"] > before)
    assert manager.status()["pid"] == pid
    assert manager.stop()["state"] == "stopped"
    assert manager.stop()["pid"] is None
    assert manager.latest_frame() is None
    assert manager.start()["pid"] != pid


def test_child_crash_is_reported_and_can_restart(manager):
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")

    manager._process.terminate()
    manager._process.wait(timeout=5)
    assert manager.status()["state"] == "failed"
    assert manager.start()["state"] == "starting"
    wait_for(lambda: manager.status()["state"] == "ready")


def test_backend_switch_and_restart_use_compatible_mujoco_python(manager, monkeypatch, tmp_path):
    fallback = tmp_path / ".venv-sim4/bin/python"
    fallback.parent.mkdir(parents=True)
    fallback.symlink_to(sys.executable)
    monkeypatch.delenv(worker_python.MUJOCO_PYTHON_ENV, raising=False)
    monkeypatch.setattr(worker_python, "source_checkout", lambda: tmp_path)
    probes = []

    def probe(python, modules, environment):
        probes.append(python)
        return "加载的 mujoco 为 3.17.0" if python == sys.executable else None

    monkeypatch.setattr(worker_python, "_probe_mujoco", probe)
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    old = manager._process
    manager.set_streaming(True)
    before = manager.status()
    owner = manager.acquire_motion()
    with pytest.raises(RuntimeError, match="控制权"):
        manager.configure(backend="mujoco", width=960, height=540, fps=30)
    assert manager.status()["pid"] == old.pid and old.poll() is None
    assert manager._streaming and manager._motion_owner == owner
    assert manager.status()["scene"] == before["scene"]
    manager.release_motion(owner)
    manager.configure(backend="mujoco", width=960, height=540, fps=30)
    wait_for(lambda: manager.status()["state"] == "ready")
    assert old.poll() is not None and manager.status()["pid"] != old.pid
    assert manager.status()["backend"] == "mujoco"
    assert manager.status()["scene"] != before["scene"]
    assert manager.status()["worker_id"] != before["worker_id"]
    assert manager.status()["config_revision"] > before["config_revision"]
    assert manager.status()["stream_epoch"] > before["stream_epoch"]
    assert manager._process.args[0] == str(fallback)
    with pytest.raises(RuntimeError, match="会话已失效"):
        manager.motion_state(owner)
    switched_revision = manager.status()["config_revision"]
    manager.stop()
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    assert manager._process.args[0] == str(fallback)
    assert manager.status()["config_revision"] > switched_revision
    assert probes == [sys.executable, str(fallback)] * 2


@pytest.mark.parametrize("slot", ["_capture_request", "_scene_query", "_pick_request"])
@pytest.mark.parametrize("backend", ["genesis", "mujoco"])
def test_pending_perception_preserves_worker_and_stream(manager, slot, backend):
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    manager.set_streaming(True)
    before = manager.status()
    old = manager._process
    with manager._one_shot_request(slot, lambda: {"id": "pending"}):
        with pytest.raises(RuntimeError, match="感知请求"):
            manager.configure(backend=backend, width=1920, height=1080, fps=30)
        after = manager.status()
        for key in ("pid", "scene", "stream_epoch", "config_revision"):
            assert after[key] == before[key]
        assert manager._streaming and getattr(manager, slot)["id"] == "pending"
        assert old.poll() is None


def test_scene_change_in_same_worker_has_a_new_scene_id(manager, monkeypatch):
    monkeypatch.setattr(preview, "scene_path", lambda *_: None)
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    before = manager.status()
    manager.configure(scene_id="room", width=1280, height=720, fps=30)
    wait_for(lambda: manager.status()["state"] == "ready")
    after = manager.status()
    assert after["pid"] == before["pid"]
    assert after["worker_id"] == before["worker_id"]
    assert after["scene"]["instance_id"] != before["scene"]["instance_id"]


def test_missing_target_dependency_preserves_running_engine(manager, monkeypatch):
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    old = manager._process
    monkeypatch.delenv(worker_python.MUJOCO_PYTHON_ENV, raising=False)
    monkeypatch.setattr(worker_python, "source_checkout", lambda: None)
    monkeypatch.setattr(worker_python, "_probe_mujoco", lambda *_: "缺少 mujoco")
    with pytest.raises(RuntimeError, match="缺少 mujoco"):
        manager.configure(backend="mujoco", width=960, height=540, fps=30)
    assert manager._process is old and old.poll() is None
    assert manager.status()["backend"] == "genesis"


def test_explicit_mujoco_python_is_checked_for_the_robot_mode(monkeypatch, tmp_path):
    configured = tmp_path / "python"
    configured.touch()
    probe = Mock(return_value="缺少 bam")
    monkeypatch.setattr(worker_python, "_probe_mujoco", probe)
    environment = {worker_python.MUJOCO_PYTHON_ENV: str(configured)}
    with pytest.raises(RuntimeError, match=r"缺少 bam.*\.\[mujoco,microduck\]"):
        worker_python.mujoco_worker_python("microduck", environment)
    probe.assert_called_once_with(str(configured), ("mujoco", "aiortc", "av", "PIL", "onnxruntime", "bam"), environment)


def test_missing_dependency_never_spawns(manager, monkeypatch):
    monkeypatch.setattr(preview.importlib.util, "find_spec", lambda _: None)
    assert manager.start()["state"] == "failed"
    assert manager.status()["pid"] is None
    message = manager.status()["message"]
    assert ".[genesis]" in message
    assert "gui" not in message


def test_macos_starts_without_nyx_and_keeps_its_process_contract(manager, monkeypatch):
    monkeypatch.setattr(preview.sys, "platform", "darwin")
    original = importlib.util.find_spec
    monkeypatch.setattr(
        preview.importlib.util, "find_spec", lambda name: None if name == "gs_nyx_plugin" else original(name)
    )
    assert manager.start()["state"] == "starting"
    wait_for(lambda: manager.status()["state"] == "ready")
    assert manager.status()["renderer"] == "Genesis Rasterizer"
    pid = manager.status()["pid"]
    assert pid is not None
    assert manager.stop()["pid"] is None


def test_macos_defaults_and_missing_dependency_guidance(tmp_path, monkeypatch):
    monkeypatch.setattr(preview.sys, "platform", "darwin")
    monkeypatch.setattr(preview.importlib.util, "find_spec", lambda _: None)
    instance = preview.SimulationPreview(state_dir=tmp_path / "macos")
    assert (instance.settings.width, instance.settings.height, instance.settings.fps) == (960, 540, 30)
    state = instance.start()
    assert state["state"] == "failed"
    assert ".[genesis]" in state["message"]
    assert "gs_nyx" not in state["message"]
    assert not instance.state_dir.exists()


def test_failed_spawn_and_stop_before_ready_release_mailbox(manager, monkeypatch):
    monkeypatch.setattr(preview.subprocess, "Popen", Mock(side_effect=OSError("fixture spawn failure")))
    assert manager.start()["state"] == "failed"
    assert "fixture spawn failure" in manager.status()["message"]
    assert not list(manager.state_dir.glob("*.mmap"))
    assert manager.stop()["state"] == "stopped"


def test_stop_while_starting_leaves_no_process_or_shared_buffer(manager):
    manager.start()
    pid = manager.status()["pid"]
    assert manager.stop()["state"] == "stopped"
    assert not preview.Path(f"/proc/{pid}").exists()
    assert not list(manager.state_dir.glob("*.mmap"))


def test_packet_mailbox_has_variable_payload_and_explicit_ack(tmp_path):
    from jiuwensymbiosis.simulators.common.ipc import Mailbox

    path = tmp_path / "packets.mmap"
    path.touch()
    producer = Mailbox(path, frame_bytes=64)
    consumer = Mailbox(path)
    try:
        producer.write_frame({"sequence": 1}, b"A" * 64)
        assert consumer.read_frame()["h264"] == b"A" * 64
        assert producer.acknowledged() == 0  # reading status/metadata is not delivery
        consumer.acknowledge(1)
        assert producer.acknowledged() == 1
        producer.write_frame({"sequence": 2}, b"B" * 3)
        assert consumer.read_frame(1)["h264"] == b"BBB"
        assert consumer.read_frame(2) is None
        with pytest.raises(ValueError, match="capacity"):
            producer.write_frame({"sequence": 3}, b"C" * 65)
        assert consumer.read_frame()["sequence"] == 2
    finally:
        consumer.close()
        producer.close()


def test_running_preview_reconfigures_without_restarting_child(manager, monkeypatch):
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    pid = manager.status()["pid"]
    before = manager.status()["steps"]
    manager.configure(width=1280, height=720, fps=60)
    send = manager._send_control
    monkeypatch.setattr(manager, "_send_control", lambda: None)
    pending = manager.configure(width=1920, height=1080, fps=30)
    assert pending["state"] == "reconfiguring"
    assert pending["settings"]["width"] == 1280
    assert pending["requested_settings"]["width"] == 1920
    with pytest.raises(RuntimeError, match="切换"):
        manager.configure(width=1280, height=720, fps=60)
    with pytest.raises(RuntimeError, match="就绪"):
        manager.camera_command("orbit", dx=0.1)
    monkeypatch.setattr(manager, "_send_control", send)
    send()
    wait_for(lambda: manager.status()["state"] == "ready")
    assert manager.status()["settings"]["width"] == 1920
    assert manager.status()["settings"]["fps"] == 30
    assert manager.status()["pid"] == pid
    assert manager.status()["steps"] >= before


def test_old_configuration_frame_is_not_delivered_after_switch(manager, monkeypatch):
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    manager.set_streaming(True)
    monkeypatch.setattr(manager, "_send_control", lambda: None)
    manager.configure(width=1280, height=720, fps=30)
    manager._mailbox.write_frame({"sequence": 1, "stream_epoch": manager._stream_epoch, "config_revision": 0}, b"old")
    assert manager.latest_frame() is None
    manager._mailbox.write_frame({"sequence": 2, "stream_epoch": manager._stream_epoch, "config_revision": 1}, b"new")
    assert manager.latest_frame()["h264"] == b"new"


def test_reference_quality_switch_preserves_worker_and_physics_budget(manager):
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    pid = manager.status()["pid"]
    dt = manager.settings.dt
    manager.configure(width=1280, height=720, fps=30, render_quality="reference")
    wait_for(lambda: manager.status()["state"] == "ready")
    assert manager.status()["pid"] == pid
    assert manager.settings.render_mode == "reference"
    assert manager.status()["renderer"] == "Nyx RefPathTracer"
    assert manager.settings.spp == 64
    assert manager.settings.dt == dt
    for quality in ("balanced", "high", "fast"):
        with pytest.raises(ValueError, match="仅支持 reference"):
            manager.configure(width=1280, height=720, fps=30, render_quality=quality)
    assert manager.settings.render_mode == "reference"
    assert manager.status()["renderer"] == "Nyx RefPathTracer"
    assert manager.status()["pid"] == pid


@pytest.mark.parametrize("world_changed", [False, True])
def test_camera_catalog_validation_uses_the_requested_world(tmp_path, monkeypatch, world_changed):
    manager = preview.SimulationPreview(state_dir=tmp_path)
    manager.settings = replace(manager.settings, scene_id="room")
    manager._state = {"state": "ready", "cameras": []}
    monkeypatch.setattr(preview, "scene_path", lambda _, backend=None: tmp_path)
    options = {"width": 1280, "height": 720, "fps": 30, "scene_id": "room", "camera_name": "head_cam"}
    if world_changed:
        result = manager.configure(**options, robot_id="moz1", robot_mode="moz1_wheels")
        assert result["requested_settings"]["camera_name"] == "head_cam"
    else:
        with pytest.raises(ValueError, match="没有相机"):
            manager.configure(**options)


def test_worker_environment_keeps_gpu_paths_without_host_credentials(manager, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")
    monkeypatch.setenv("UNRELATED_HOST_SECRET", "private-custom-secret")
    monkeypatch.setenv("HTTP_PROXY", "http://user:password@proxy")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/test/cuda/lib")
    monkeypatch.setenv("GS_CACHE_FILE_PATH", "/test/genesis/cache")
    monkeypatch.setenv("QD_NUM_THREADS", "2")
    monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", "relative-quadrants-cache")
    monkeypatch.setenv("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES", "2147483647")
    monkeypatch.setenv("QD_OFFLINE_CACHE", "0")
    original = preview.subprocess.Popen
    captured = {}

    def spawn(*args, **kwargs):
        captured.update(kwargs["env"])
        return original(*args, **kwargs)

    monkeypatch.setattr(preview.subprocess, "Popen", spawn)
    manager.start()
    wait_for(lambda: manager.status()["state"] == "ready")
    assert not {"OPENAI_API_KEY", "UNRELATED_HOST_SECRET", "HTTP_PROXY", "PYTHONPATH", "PYTHONHOME"} & captured.keys()
    assert captured["CUDA_VISIBLE_DEVICES"] == "0"
    assert captured["LD_LIBRARY_PATH"] == "/test/cuda/lib"
    assert captured["GS_CACHE_FILE_PATH"] == "/test/genesis/cache"
    assert captured["QD_NUM_THREADS"] == "2"
    assert captured["QD_OFFLINE_CACHE_FILE_PATH"] == str((preview.Path.cwd() / "relative-quadrants-cache").resolve())
    assert captured["QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES"] == "2147483647"
    assert "QD_OFFLINE_CACHE" not in captured  # Do not expand the allowlist to arbitrary QD flags.
    assert preview.Path(captured["JIUWENSYMBIOSIS_SIMULATOR_HOME"]).is_absolute()


def test_stop_retains_unconfirmed_process_and_can_retry(tmp_path):
    manager = preview.SimulationPreview(state_dir=tmp_path)
    process = Mock()
    process.wait.side_effect = [subprocess.TimeoutExpired("worker", 1)] * 3 + [0]
    mailbox = Mock()
    manager._process, manager._mailbox = process, mailbox
    with pytest.raises(subprocess.TimeoutExpired):
        manager.stop()
    assert manager._process is process and manager._mailbox is mailbox
    mailbox.close.assert_not_called()
    assert manager.stop()["state"] == "stopped"
    assert manager._process is None and manager._mailbox is None
    mailbox.close.assert_called_once()


def test_oversized_status_preserves_previous_snapshot_and_allows_failure_report(tmp_path):
    from jiuwensymbiosis.simulators.common.ipc import Mailbox

    path = tmp_path / "status.mmap"
    path.touch()
    mailbox = Mailbox(path, frame_bytes=64)
    try:
        mailbox.write_status({"state": "ready"})
        with pytest.raises(ValueError):
            mailbox.write_status({"payload": "x" * 16384})
        assert mailbox.read_status() == {"state": "ready"}
        mailbox.write_status({"state": "failed", "message": "status capacity exceeded"})
        assert mailbox.read_status()["state"] == "failed"
    finally:
        mailbox.close()


def test_invalid_worker_data_root_is_rejected_before_allocating_resources(manager, monkeypatch):
    monkeypatch.setenv("JIUWENSYMBIOSIS_SIMULATOR_HOME", "relative/path")
    with pytest.raises(ValueError, match="absolute path"):
        manager.start()
    assert manager._process is None and manager._mailbox is None
    assert not manager.state_dir.exists()


@pytest.mark.parametrize("size", ["", "0", "-1", "2147483648", "1.0", "1e6", " 1", "1 ", "+1", "１", "9" * 5000])
def test_invalid_quadrants_cache_size_is_rejected_before_allocating_resources(manager, monkeypatch, size):
    monkeypatch.setenv("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES", size)
    with pytest.raises(ValueError, match="1..2147483647"):
        manager.start()
    assert manager._process is None and manager._mailbox is None
    assert not manager.state_dir.exists()


@pytest.mark.parametrize("size", ["1", "104857600", "2147483647"])
def test_quadrants_cache_size_preserves_explicit_boundary_values(monkeypatch, size):
    monkeypatch.setenv("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES", size)
    assert preview._worker_environment()["QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES"] == size


def test_unspecified_quadrants_cache_keeps_sdk_defaults(monkeypatch):
    monkeypatch.delenv("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES", raising=False)
    monkeypatch.delenv("QD_OFFLINE_CACHE_FILE_PATH", raising=False)
    assert (
        not {"QD_OFFLINE_CACHE_FILE_PATH", "QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES"} & preview._worker_environment().keys()
    )


def test_quadrants_cache_path_is_resolved_before_worker_changes_cwd(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    monkeypatch.chdir(parent)
    monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", "../cache")
    environment = preview._worker_environment()
    assert environment["QD_OFFLINE_CACHE_FILE_PATH"] == str(tmp_path / "cache")
    assert not (tmp_path / "cache").exists()  # Validation never populates or clears it.
    monkeypatch.setenv("HOME", str(parent))
    monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", "~/cache")
    assert preview._worker_environment()["QD_OFFLINE_CACHE_FILE_PATH"] == str(parent / "cache")


@pytest.mark.parametrize("path", ["", " ", "cache\npath", "cache\rpath"])
def test_invalid_quadrants_cache_path_is_rejected(manager, monkeypatch, path):
    monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", path)
    with pytest.raises(ValueError, match="QD_OFFLINE_CACHE_FILE_PATH"):
        manager.start()
    assert manager._process is None and manager._mailbox is None
    assert not manager.state_dir.exists()


def test_quadrants_cache_path_rejects_an_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_text("keep")
    monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", str(path))
    with pytest.raises(ValueError, match="must name a directory"):
        preview._worker_environment()
    assert path.read_text() == "keep"

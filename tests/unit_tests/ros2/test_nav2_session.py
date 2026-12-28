# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Offline tests for the complete Nav2 binding, worker and cancellation protocol."""

import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis._cancel_context import bind_cancel_token
from jiuwensymbiosis.adapters.nav2 import Nav2Config, Ros2NavigationEnv
from jiuwensymbiosis.agent.cancel import CancelToken
from jiuwensymbiosis.motion.navigation.map_binding import MapBinding
from jiuwensymbiosis.motion.navigation.map_fingerprint import decode_cells, normalize_map, read_map_reference
from jiuwensymbiosis.perception.grid2d import OccupancyGrid2D
from jiuwensymbiosis.ros2.contracts import private_spool
from jiuwensymbiosis.ros2.navigation import nav_client_worker as worker
from jiuwensymbiosis.ros2.navigation.nav_transport import SubprocessRos2NavTransport, build_system_ros2_env
from jiuwensymbiosis.runtime.bindings import prepare_binding


def _map(root: Path) -> Path:
    folder = root / "map"
    folder.mkdir()
    path = folder / "map.yaml"
    path.write_text("image: custom.pgm\nresolution: 0.05\norigin: [0, 0, 0]\n", encoding="utf-8")
    (folder / "custom.pgm").write_bytes(b"P5\n2 2\n255\n" + bytes([205, 0, 255, 128]))
    return path


@pytest.mark.parametrize("clock,domain", [(0, 0), ("false", 0), (True, False), (False, True), (True, -1), (True, 1.5)])
def test_nav2_config_rejects_invalid_clock_or_domain(tmp_path, clock, domain):
    data = {"scene_id": "lab", "source_run_id": "run", "map_reference_yaml": str(_map(tmp_path))}
    with pytest.raises(ValueError, match="Invalid Nav2 clock or ROS domain"):
        Nav2Config.from_dict({**data, "use_sim_time": clock, "ros_domain_id": domain})


def test_yaml_session_uses_frozen_map_and_domain_and_forwards_endpoints(tmp_path):
    path = _map(tmp_path)
    config = tmp_path / "nav.yaml"
    config.write_text(
        "adapter: nav2\nscene_id: lab\nsource_run_id: run\nros_domain_id: 11\n"
        "map_reference_yaml: map/map.yaml\nendpoints:\n  base_frame: base_link\n"
        "  e_stop_topic: /lab/stop\n  camera_info_qos: latched\n",
        encoding="utf-8",
    )
    snapshot = prepare_binding(config, workspace=tmp_path)
    assert "ros:11:/navigate_to_pose" in snapshot.resources
    session = snapshot.build_session()
    transport = session.env.transport
    assert transport._worker.proc is None
    assert transport.map_binding == MapBinding.from_run_dir(tmp_path, scene_id="lab", source_run_id="run")
    assert transport.map_binding.map_fingerprint == read_map_reference(path)[0]
    assert transport._env_overrides["ROS_DOMAIN_ID"] == "11"
    args = worker.build_arg_parser().parse_args(transport._make_cmd()[2:])
    assert (args.base_frame, args.e_stop_topic, args.camera_info_qos) == ("base_link", "/lab/stop", "latched")
    assert args.odom_topic == "/odom" and args.camera_frame == "camera_optical_frame"
    transport.disconnect()


@pytest.mark.parametrize(
    "mode,negate,values",
    [
        ("trinary", 0, [0, 100, 0, -1]),
        ("trinary", 1, [100, 0, 100, -1]),
        ("scale", 0, [0, 100, 0, 50]),
        ("raw", 0, [-1, 0, -1, -1]),
    ],
)
def test_map_reference_and_planning_decode_identically(mode, negate, values):
    gray = np.array([[205, 0, 255, 128]], dtype=np.uint8)
    meta = normalize_map(
        {"resolution": 0.1, "mode": mode, "negate": negate, "free_thresh": 0.25, "occupied_thresh": 0.75}
    )
    cells = decode_cells(gray, meta)
    assert cells.tolist() == [values]
    grid = OccupancyGrid2D.from_pgm_and_meta(gray, meta)
    np.testing.assert_array_equal(grid.grid_free, cells == 0)
    np.testing.assert_array_equal(grid.grid_occupied, cells == 100)


def test_threshold_endpoints_and_invalid_metadata(tmp_path):
    meta = normalize_map({"resolution": 1, "negate": 1, "free_thresh": 0, "occupied_thresh": 1})
    assert decode_cells(np.array([[0, 255]], dtype=np.uint8), meta).tolist() == [[0, 100]]
    for invalid in ({"resolution": True}, {"negate": "0"}, {"free_thresh": float("nan")}, {"origin": [0, 0]}):
        with pytest.raises(ValueError):
            normalize_map({**meta, **invalid})
    path = _map(tmp_path)
    path.write_text("image: ../outside.pgm\nresolution: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes map directory"):
        MapBinding.from_run_dir(tmp_path, scene_id="lab")


def test_worker_environment_uses_ros_prefix_and_fastdds(tmp_path, monkeypatch):
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
    monkeypatch.setenv("SNAP", "host")
    monkeypatch.setenv("AMENT_PREFIX_PATH", "/overlay")
    monkeypatch.delenv("ROS_DISTRO", raising=False)
    monkeypatch.delenv("FASTDDS_DEFAULT_PROFILES_FILE", raising=False)
    monkeypatch.delenv("FASTRTPS_DEFAULT_PROFILES_FILE", raising=False)
    env = build_system_ros2_env(ros_root=tmp_path)
    assert "ROS_DISTRO" not in env and "SNAP" not in env
    prefix = tmp_path / "jazzy"
    site = prefix / "lib/python3.12/site-packages"
    site.mkdir(parents=True)
    env = build_system_ros2_env(ros_root=tmp_path)
    assert env["ROS_DISTRO"] == "jazzy" and env["ROS_VERSION"] == "2"
    assert env["AMENT_PREFIX_PATH"] == f"{prefix}:/overlay"
    assert env["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
    assert env["PYTHONPATH"] == str(site)
    assert env["PATH"].split(":")[0] == str(prefix / "bin")
    assert env["LD_LIBRARY_PATH"].split(":")[0] == str(prefix / "lib")


def test_private_spool_per_connection_rejects_links_and_shared_directories(tmp_path):
    transport = SubprocessRos2NavTransport(MapBinding("s", "r", "fp"), spool_dir=tmp_path)
    first = transport.spool_dir
    assert first.stat().st_mode & 0o777 == 0o700
    (first / "partial.npz").touch()
    transport.disconnect()
    assert not first.exists()
    second = transport.spool_dir
    assert second != first
    link = tmp_path / "link"
    link.symlink_to(second)
    with pytest.raises(PermissionError):
        private_spool(link)
    second.chmod(0o755)
    with pytest.raises(PermissionError):
        private_spool(second)
    transport.disconnect()


def test_idle_worker_processes_estop_before_reading_motion(monkeypatch):
    node = worker.Ros2NavClientWorker.__new__(worker.Ros2NavClientWorker)
    node._stdin_eof = node._stop_requested = node._e_stop_active = False
    node._pending_lines = deque()
    node._stdin_buf = bytearray()
    node.node = object()
    node._next_diagnostic = float("inf")
    read_fd, write_fd = os.pipe()

    def tick(_node):
        node._on_e_stop(SimpleNamespace(data=True))
        os.write(write_fd, b'{"cmd":"rotate_base"}\n')

    monkeypatch.setattr(worker._actions, "tick", tick)
    monkeypatch.setattr(node, "_stdin_fileno", lambda: read_fd)
    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace(ok=lambda: True, spin_once=lambda *a, **k: None))
    try:
        assert node._next_request_line() == '{"cmd":"rotate_base"}'
        assert node._is_e_stop_active()
    finally:
        os.close(read_fd)
        os.close(write_fd)


# Real OS pipes with no ROS node, device or external network.
_WORKER = """
import json, sys
from pathlib import Path
log=Path(sys.argv[1])
def emit(**data):
    print(json.dumps(dict(source="ros2_nav2",**data)),flush=True)
def record(cmd):
    with log.open('a') as f:
        f.write(cmd+'\\n')
for line in sys.stdin:
    if line.strip()=="stop":
        break
    cmd=json.loads(line)["cmd"]
    record(cmd)
    if cmd=="ping":
        emit(ok=True)
    elif cmd=="status":
        emit(ok=True,localization=dict(state="localized",map_binding=dict(scene_id="s",source_run_id="r",
              map_fingerprint="fp"),localization_epoch=1,valid_stamp_ns=5,pose_xy_yaw=[0,0,0],
              xy_std_m=.01,yaw_std_rad=.01))
    elif cmd=="navigate_to_pose":
        cancel=json.loads(sys.stdin.readline())["cmd"]
        record(cancel)
        emit(ok=False,goal_reached=False,nav2_terminal_status="CANCELED",settled=True,
             settled_stamp_ns=123,stop_confirmation="measured")
    else:
        emit(ok=False,reason="unexpected command")
"""


@pytest.mark.parametrize("trigger", ["token", "explicit", "disconnect"])
def test_interrupt_real_pipe_without_losing_goal_or_stop(tmp_path, trigger, monkeypatch):
    log = tmp_path / "events"
    binding = MapBinding("s", "r", "fp")
    tr = SubprocessRos2NavTransport(binding, spool_dir=tmp_path)
    monkeypatch.setattr(tr._worker, "_make_cmd", lambda: [sys.executable, "-I", "-c", _WORKER, str(log)])
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=tr, nav_timeout_s=1)
    token = CancelToken()

    def move():
        with bind_cancel_token(token):
            return env.navigate_to_pose(0, 0, 0)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(move)
            deadline = time.monotonic() + 5
            while not log.exists() or "navigate_to_pose" not in log.read_text():
                if result.done():
                    pytest.fail(str(result.result()))
                assert time.monotonic() < deadline
                time.sleep(0.01)
            if trigger == "token":
                token.set()
            elif trigger == "explicit":
                assert env.cancel_navigation()["ok"]
            else:
                env.disconnect()
            response = result.result(timeout=3)
        assert not response["goal_reached"] and not response["ok"]
        assert response["stop_confirmation"] == "measured"
        assert log.read_text().splitlines() == ["ping", "status", "navigate_to_pose", "cancel_inflight"]
        env.disconnect()
        with pytest.raises(RuntimeError, match="closed"):
            env.get_localization_status()
        env.connect()
        token.set()
        assert env.get_localization_status().state == "localized"
        assert log.read_text().splitlines()[-2:] == ["ping", "status"]
    finally:
        env.disconnect()


def test_subscription_qos_and_missing_stream_diagnostics(monkeypatch):
    from jiuwensymbiosis.ros2.contracts import Nav2Endpoints

    qos = SimpleNamespace(
        DurabilityPolicy=SimpleNamespace(VOLATILE="volatile", TRANSIENT_LOCAL="latched"),
        ReliabilityPolicy=SimpleNamespace(BEST_EFFORT="sensor", RELIABLE="reliable"),
        QoSProfile=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "rclpy.qos", qos)
    node = worker.Ros2NavClientWorker.__new__(worker.Ros2NavClientWorker)
    node.endpoints = Nav2Endpoints(odom_topic="/base/odom")
    sensor, estop, info = node._subscription_qos()
    assert sensor.durability == "volatile" and sensor.reliability == "sensor"
    assert info is sensor and estop.reliability == "reliable"
    node._next_diagnostic = 0
    node._last_odom_wall = node._amcl_pose = node._latest_cam_info = None
    assert node._diagnose_streams() == ["/base/odom", "/amcl_pose", "/camera/color/camera_info"]
    assert node._diagnose_streams() == []
    node.endpoints = Nav2Endpoints(camera_info_qos="latched")
    assert node._subscription_qos()[2].durability == "latched"

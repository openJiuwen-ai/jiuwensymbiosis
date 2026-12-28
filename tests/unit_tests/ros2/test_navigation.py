# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Nav2 preflight, measured stop, cancellation and worker ownership without a ROS installation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jiuwensymbiosis.motion.navigation.map_binding import LocalizationStatus, MapBinding
from jiuwensymbiosis.perception.grid2d import OccupancyGrid2D
from jiuwensymbiosis.ros2.navigation.nav_adapter import (
    REQUIRED_NAV_SOURCE,
    Ros2NavigationApi,
    Ros2NavigationEnv,
)
from jiuwensymbiosis.ros2.navigation.nav_client_worker import OdomSettleTracker


class _FakeRos2NavTransport:
    """Deterministic in-process ROS 2 Nav2 transport for unit/negative-case testing."""

    def __init__(
        self,
        binding: MapBinding,
        *,
        initial_pose: tuple[float, float, float] = (0.5, 0.5, 0.0),
        source: str = REQUIRED_NAV_SOURCE,
    ) -> None:
        self.binding = binding
        self.pose = initial_pose
        self.source = source
        self.epoch = 1
        self.loc_state = "localized"
        self.xy_std_m = 0.05
        self.yaw_std_rad = 0.03
        self.stamp_ns = 1_000_000_000
        self.next_nav_mode = "SUCCEEDED"
        self.next_spin_mode = "SUCCEEDED"
        self.commands: list[dict[str, Any]] = []

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def _loc_dict(self) -> dict[str, Any]:
        return LocalizationStatus(
            state=self.loc_state,
            map_binding=self.binding,
            localization_epoch=self.epoch,
            valid_stamp_ns=self.stamp_ns,
            pose_xy_yaw=self.pose,
            xy_std_m=self.xy_std_m,
            yaw_std_rad=self.yaw_std_rad,
            tf_publisher="nav2_amcl",
        ).to_dict()

    def request(self, payload: dict[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
        self.commands.append(dict(payload))
        cmd = payload.get("cmd")
        if cmd == "ping":
            return {"ok": True, "source": self.source}
        if cmd == "status":
            return {
                "ok": True,
                "source": self.source,
                "localization": self._loc_dict(),
                "settled": True,
                "settled_stamp_ns": self.stamp_ns,
            }
        if cmd == "set_initial_pose":
            self.pose = (float(payload["x"]), float(payload["y"]), float(payload["yaw"]))
            self.epoch += 1
            self.loc_state = "localized"
            self.stamp_ns += 500_000_000
            return {"ok": True, "source": self.source, "localization": self._loc_dict()}
        if cmd == "navigate_to_pose":
            self.stamp_ns += 2_000_000_000
            if self.next_nav_mode == "SUCCEEDED":
                self.pose = (float(payload["x_m"]), float(payload["y_m"]), float(payload["yaw_rad"]))
                return {
                    "ok": True,
                    "goal_reached": True,
                    "settled": True,
                    "stop_confirmation": "measured",
                    "reason": "ok",
                    "source": self.source,
                    "nav2_goal_id": "a1b2c3d4e5f6",
                    "nav2_terminal_status": "SUCCEEDED",
                    "settled_stamp_ns": self.stamp_ns,
                    "position_error_m": 0.02,
                    "yaw_error_rad": 0.01,
                    "pose_xy_yaw": list(self.pose),
                }
            if self.next_nav_mode == "CANCELED":
                return {
                    "ok": False,
                    "goal_reached": False,
                    "settled": True,
                    "stop_confirmation": "measured",
                    "reason": "nav2_canceled",
                    "source": self.source,
                    "nav2_goal_id": "cancel001",
                    "nav2_terminal_status": "CANCELED",
                    "settled_stamp_ns": self.stamp_ns,
                }
            if self.next_nav_mode == "FAULT_ODOM_DROPPED":
                return {
                    "ok": False,
                    "goal_reached": False,
                    "settled": False,
                    "stop_confirmation": "unknown",
                    "reason": "odom_stream_timeout",
                    "source": self.source,
                    "nav2_goal_id": "odomdrop001",
                    "nav2_terminal_status": "FAULT_ODOM_DROPPED",
                    "settled_stamp_ns": 0,
                }
            return {
                "ok": False,
                "goal_reached": False,
                "settled": True,
                "stop_confirmation": "measured",
                "reason": "nav2_aborted",
                "source": self.source,
                "nav2_goal_id": "abort001",
                "nav2_terminal_status": "ABORTED",
                "settled_stamp_ns": self.stamp_ns,
            }
        if cmd == "rotate_base":
            self.stamp_ns += 1_500_000_000
            if self.next_spin_mode == "SUCCEEDED":
                self.pose = (self.pose[0], self.pose[1], self.pose[2] + float(payload["dyaw_rad"]))
                return {
                    "ok": True,
                    "settled": True,
                    "stop_confirmation": "measured",
                    "reason": "ok",
                    "source": self.source,
                    "nav2_goal_id": "spin001",
                    "nav2_terminal_status": "SUCCEEDED",
                    "settled_stamp_ns": self.stamp_ns,
                }
            return {
                "ok": False,
                "settled": False,
                "stop_confirmation": "unknown",
                "reason": "nav2_spin_aborted",
                "source": self.source,
                "nav2_goal_id": "spin_fail",
                "nav2_terminal_status": "ABORTED",
                "settled_stamp_ns": 0,
            }
        if cmd == "cancel":
            self.stamp_ns += 600_000_000
            return {
                "ok": True,
                "settled": True,
                "stop_confirmation": "measured",
                "source": self.source,
                "nav2_terminal_status": "CANCELED",
                "settled_stamp_ns": self.stamp_ns,
            }
        raise AssertionError(f"Unexpected cmd: {cmd}")


def test_odom_settle_tracker_requires_continuous_low_speed_window() -> None:
    tracker = OdomSettleTracker(stable_window_s=0.6, max_sample_gap_s=0.1)
    t = 1_000_000_000
    for _ in range(15):
        tracker.update(t, 0.0, 0.0, 0.0)
        t += 50_000_000  # 50 ms
    assert tracker.settled is True
    assert tracker.settled_stamp_ns > 1_000_000_000

    # Gap > 0.1s resets settled state
    tracker.update(t + 250_000_000, 0.0, 0.0, 0.0)
    assert tracker.settled is False


def test_ros2_nav_env_rejects_ground_truth_and_enforces_map_binding_and_faults() -> None:
    binding_a = MapBinding(
        scene_id="kujiale_0004",
        source_run_id="kujiale_0004_run1",
        map_fingerprint="65fa7049ef8eea6c",
    )
    binding_b = MapBinding(
        scene_id="kujiale_0020",
        source_run_id="kujiale_0020_run1",
        map_fingerprint="5a1b859e96baf9a9",
    )

    # 1. Anti-ground-truth guard: simulation_ground_truth MUST be rejected!
    bad_transport = _FakeRos2NavTransport(binding_a, source="simulation_ground_truth")
    bad_env = Ros2NavigationEnv(expected_map_binding=binding_a, transport=bad_transport)
    assert "simulation.truth" not in bad_env.capabilities
    assert {"motion.goal", "motion.base"} <= bad_env.capabilities
    with pytest.raises(RuntimeError, match="simulation_ground_truth is forbidden"):
        bad_env.get_localization_status()

    # 2. Same "map" frame cross-scene mismatch MUST be rejected with zero Nav2 commands!
    wrong_map_transport = _FakeRos2NavTransport(binding_b)
    env = Ros2NavigationEnv(expected_map_binding=binding_a, transport=wrong_map_transport)
    api = Ros2NavigationApi(env)
    res_wrong = api.navigate_to_pose(1.5, 1.5, 0.0)
    assert res_wrong["ok"] is False
    assert res_wrong["nav2_terminal_status"] == "PREFLIGHT_REJECTED"
    assert "map_binding_mismatch" in res_wrong["reason"]
    assert all(c["cmd"] != "navigate_to_pose" for c in wrong_map_transport.commands)

    # 3. Valid map binding: test SUCCEEDED, CANCELED, FAULT_ODOM_DROPPED, ABORTED, and epoch change.
    tr = _FakeRos2NavTransport(binding_a)
    env_ok = Ros2NavigationEnv(expected_map_binding=binding_a, transport=tr)
    api_ok = Ros2NavigationApi(env_ok)

    api_ok.prepare_navigation()
    r_ok = api_ok.navigate_to_pose(1.5, 1.5, 0.2)
    assert r_ok["ok"] is True
    assert r_ok["source"] == "ros2_nav2"
    assert r_ok["nav2_goal_id"] == "a1b2c3d4e5f6"
    assert r_ok["nav2_terminal_status"] == "SUCCEEDED"
    assert r_ok["goal_reached"] is True
    assert r_ok["settled"] is True
    assert r_ok["settled_stamp_ns"] > 0

    tr.next_nav_mode = "CANCELED"
    r_cancel = api_ok.navigate_to_pose(2.0, 2.0, 0.0)
    assert r_cancel["ok"] is False
    assert r_cancel["nav2_terminal_status"] == "CANCELED"
    assert r_cancel["settled"] is True

    tr.next_nav_mode = "FAULT_ODOM_DROPPED"
    r_odom = api_ok.navigate_to_pose(2.0, 2.0, 0.0)
    assert r_odom["ok"] is False
    assert r_odom["nav2_terminal_status"] == "FAULT_ODOM_DROPPED"
    assert r_odom["settled"] is False
    assert r_odom["stop_confirmation"] == "unknown"

    # Epoch change between planning (epoch=1) and dispatch (epoch=2) invalidates stale plan!
    tr.next_nav_mode = "SUCCEEDED"
    tr.epoch = 2
    r_epoch = api_ok.navigate_with_plan_guard(
        1.5, 1.5, 0.0, expected_map_binding=binding_a, expected_localization_epoch=1
    )
    assert r_epoch["ok"] is False
    assert "localization_epoch_changed" in r_epoch["reason"]


def test_amcl_nonfinite_covariance_double_layer_protection_and_nav_rejection() -> None:
    from collections import deque
    from types import SimpleNamespace

    from jiuwensymbiosis.ros2.navigation.nav_client_worker import Ros2NavClientWorker

    binding = MapBinding(scene_id="kujiale_0004", source_run_id="r1", map_fingerprint="65fa7049ef8eea6c")

    # Layer 1: Ros2NavClientWorker._on_amcl_pose must reject NaN/Inf/negative covariance and zero-norm quat.
    worker = Ros2NavClientWorker.__new__(Ros2NavClientWorker)
    worker.scene_id = binding.scene_id
    worker.source_run_id = binding.source_run_id
    worker._refresh_map_binding = lambda: None  # type: ignore[method-assign]
    worker._live_map_frame = binding.map_frame
    worker._map_reference = (binding.map_fingerprint, "grid")
    worker.map_fingerprint = binding.map_fingerprint
    worker.map_frame = binding.map_frame
    worker.max_xy_std_m = 0.35
    worker.max_yaw_std_rad = 0.25
    worker._localization_epoch = 1
    worker._amcl_pose = (1.0, 2.0, 0.0)
    worker._amcl_xy_std = 0.05
    worker._amcl_yaw_std = 0.03
    worker._amcl_after_ns = 0
    worker._amcl_stamp_ns = 12345
    worker._pending_lines = deque()
    worker._lookup_base_pose = lambda: None  # type: ignore[method-assign]

    def _make_amcl_msg(
        *, cov0: float = 0.01, cov7: float = 0.01, cov35: float = 0.01, px: float = 1.0, qw: float = 1.0
    ):
        cov = [0.0] * 36
        cov[0] = cov0
        cov[7] = cov7
        cov[35] = cov35
        return SimpleNamespace(
            header=SimpleNamespace(frame_id="map", stamp=SimpleNamespace(sec=5, nanosec=0)),
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=px, y=2.0, z=0.0),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=qw),
                ),
                covariance=cov,
            ),
        )

    for bad_msg in (
        _make_amcl_msg(cov0=float("nan")),
        _make_amcl_msg(cov7=float("inf")),
        _make_amcl_msg(cov35=-0.01),
        _make_amcl_msg(px=float("nan")),
        _make_amcl_msg(qw=0.0),
    ):
        # Reset to valid first to prove bad message actively invalidates stale good pose.
        worker._on_amcl_pose(_make_amcl_msg())
        assert worker._amcl_pose is not None
        assert worker._amcl_xy_std == pytest.approx(0.1)

        worker._on_amcl_pose(bad_msg)
        assert worker._amcl_pose is None
        assert worker._amcl_xy_std >= 999.0
        assert worker._amcl_yaw_std >= 999.0
        loc_dict = worker._localization_status_dict()
        assert loc_dict["state"] == "unlocalized"
        assert loc_dict["xy_std_m"] >= 999.0
        assert loc_dict["xy_std_m"] != 0.0

        # End-to-end dispatch through Ros2NavigationEnv must fail closed with zero Nav2 commands.
        class _WorkerLocTransport:
            def __init__(self, payload: dict[str, Any]) -> None:
                self.payload = payload
                self.dispatched: list[str] = []

            def connect(self) -> None:
                return None

            def disconnect(self) -> None:
                return None

            def request(self, req: dict[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
                cmd = str(req.get("cmd") or "")
                self.dispatched.append(cmd)
                if cmd == "status":
                    return {"ok": True, "source": REQUIRED_NAV_SOURCE, "localization": self.payload}
                raise AssertionError(f"Motion command {cmd!r} should never be dispatched on invalid AMCL pose")

        tr = _WorkerLocTransport(loc_dict)
        env = Ros2NavigationEnv(expected_map_binding=binding, transport=tr)
        nav_res = env.navigate_to_pose(1.5, 1.5, 0.0)
        assert nav_res["ok"] is False
        assert nav_res["nav2_terminal_status"] == "PREFLIGHT_REJECTED"
        assert nav_res["settled"] is False
        assert nav_res["stop_confirmation"] == "unknown"
        assert tr.dispatched == ["status"]

    worker._amcl_after_ns = 5_000_000_000
    worker._on_amcl_pose(_make_amcl_msg())
    assert worker._amcl_pose is None  # A delayed sample from before reset cannot authorize a new plan.
    worker._amcl_after_ns = 0
    wrong_frame = _make_amcl_msg()
    wrong_frame.header.frame_id = "odom"
    worker._on_amcl_pose(wrong_frame)
    assert worker._amcl_pose is None

    # Layer 2: LocalizationStatus constructor and is_navigable() fail closed on NaN/Inf.
    for bad_kwargs in (
        {"xy_std_m": float("nan")},
        {"yaw_std_rad": float("inf")},
        {"pose_xy_yaw": (float("nan"), 0.0, 0.0)},
    ):
        kwargs: dict[str, Any] = {
            "state": "localized",
            "map_binding": binding,
            "localization_epoch": 1,
            "valid_stamp_ns": 1000,
            "pose_xy_yaw": (1.0, 1.0, 0.0),
            "xy_std_m": 0.05,
            "yaw_std_rad": 0.02,
            **bad_kwargs,
        }
        with pytest.raises(ValueError, match="finite"):
            LocalizationStatus(**kwargs)

    good_loc = LocalizationStatus(
        state="localized",
        map_binding=binding,
        localization_epoch=1,
        valid_stamp_ns=1000,
        pose_xy_yaw=(1.0, 1.0, 0.0),
        xy_std_m=0.05,
        yaw_std_rad=0.02,
    )
    object.__setattr__(good_loc, "xy_std_m", float("nan"))
    ok_nav, reason = good_loc.is_navigable(binding)
    assert ok_nav is False
    assert "nonfinite" in reason


def test_ros2_nav_env_concurrency_lock_cleanup_relocalization_sim_time_and_ipc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from collections import deque

    from jiuwensymbiosis.agent.builder import build_robot_agent
    from jiuwensymbiosis.agent.config import RobotAgentConfig
    from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError
    from jiuwensymbiosis.agent.session import RobotSession
    from jiuwensymbiosis.ros2.navigation import nav_adapter
    from jiuwensymbiosis.ros2.navigation.amcl import Ros2AmclLocalizationProvider
    from jiuwensymbiosis.ros2.navigation.nav_adapter import SubprocessRos2NavTransport, build_system_ros2_env
    from jiuwensymbiosis.ros2.navigation.nav_client_worker import Ros2NavClientWorker, build_arg_parser

    binding = MapBinding(scene_id="kujiale_0004", source_run_id="r1", map_fingerprint="65fa7049ef8eea6c")
    other_binding = MapBinding(scene_id="kujiale_0020", source_run_id="r2", map_fingerprint="5a1b859e96baf9a9")
    tr = _FakeRos2NavTransport(binding)
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=tr, supports_lateral=False)
    api = Ros2NavigationApi(env)

    # 1. Parallel tool calls MUST be rejected immediately for Ros2NavigationEnv (motion.base / motion.goal).
    session = RobotSession(name="nav_parallel_guard", env=env, api=api)
    cfg = RobotAgentConfig(
        model=object(),
        workspace=str(tmp_path / "ws"),
        execution={"mode": "stepagent", "stepagent": {"mode": "tool", "parallel_tool_calls": True}},
        modules={"skills": {"enabled": False}, "tracing": {"enabled": False}},
    )
    with pytest.raises(ValueError, match="parallel_tool_calls=True is not allowed"):
        build_robot_agent(session, config=cfg)

    # 2. supports_lateral lives on env (not erroneous supports_lateral_base_motion on api).
    assert env.supports_lateral is False
    assert not hasattr(Ros2NavigationApi, "supports_lateral_base_motion")

    # 3. disconnect() propagates HardwareCleanupError and stays connected so cleanup can be retried.
    attempts = {"n": 0}

    def _flaky_disconnect() -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("worker refused stop")

    tr.disconnect = _flaky_disconnect  # type: ignore[method-assign]
    env.connect()
    assert env._connected is True
    with pytest.raises(HardwareCleanupError):
        env.disconnect()
    assert env._connected is True
    env.disconnect()
    assert env._connected is False
    assert attempts["n"] == 2

    with pytest.raises(RuntimeError, match="closed"):
        env.get_localization_status()
    env.connect()

    # 4. Restricted rotate_base_for_relocalization: allows unlocalized spin, enforces binding + max_step_rad.
    tr.loc_state = "unlocalized"
    tr.xy_std_m = 5.0
    regular_spin = env.rotate_base(0.5)
    assert regular_spin["ok"] is False
    assert regular_spin["nav2_terminal_status"] == "PREFLIGHT_REJECTED"
    assert regular_spin["settled"] is False
    assert regular_spin["stop_confirmation"] == "unknown"

    provider = Ros2AmclLocalizationProvider(env)
    reloc_ok = provider.spin_in_place(math.pi / 2.0)
    assert reloc_ok["ok"] is True
    assert reloc_ok["settled"] is True
    assert reloc_ok["stop_confirmation"] == "measured"

    reloc_too_large = env.rotate_base_for_relocalization(2.0 * math.pi, max_step_rad=math.pi)
    assert reloc_too_large["ok"] is False
    assert "relocalization_spin_angle_exceeded" in reloc_too_large["reason"]

    reloc_wrong_map = env.rotate_base_for_relocalization(0.5, expected_map_binding=other_binding)
    assert reloc_wrong_map["ok"] is False
    assert "map_binding_mismatch" in reloc_wrong_map["reason"]

    # 5. use_sim_time full chain: parent default=True preserved, False omits flag, worker parser defaults False.
    tr_sim = SubprocessRos2NavTransport(binding, env_overrides={}, spool_dir=tmp_path / "sp1")
    tr_real = SubprocessRos2NavTransport(binding, use_sim_time=False, env_overrides={}, spool_dir=tmp_path / "sp2")
    cmd_sim = tr_sim._make_cmd()
    cmd_real = tr_real._make_cmd()
    assert "--use-sim-time" in cmd_sim
    assert "--use-sim-time" not in cmd_real
    parser = build_arg_parser()
    assert parser.parse_args(cmd_sim[2:]).use_sim_time is True
    assert parser.parse_args(cmd_real[2:]).use_sim_time is False

    # 6. Build the worker environment without evaluating profile paths as shell code.
    weird_profile = tmp_path / "fast dds;profile.xml"
    weird_profile.write_text("<profiles/>", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", "host-only")
    monkeypatch.setenv("CONDA_PREFIX", "host-conda")
    monkeypatch.setenv("FASTDDS_DEFAULT_PROFILES_FILE", "host-profile")
    out_env = build_system_ros2_env(ros_distro="jazzy", fastdds_profiles_file=weird_profile, ros_domain_id=42)
    assert "CONDA_PREFIX" not in out_env and "host-only" not in out_env.get("PYTHONPATH", "")
    assert out_env["ROS_DOMAIN_ID"] == "42"
    assert out_env["FASTDDS_DEFAULT_PROFILES_FILE"] == str(weird_profile.resolve())
    assert out_env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(weird_profile.resolve())
    assert os.environ["FASTDDS_DEFAULT_PROFILES_FILE"] == "host-profile"
    with pytest.raises(ValueError):
        build_system_ros2_env(ros_distro="..")

    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace(ok=lambda: True, spin_once=lambda *a, **k: None))
    # 7. Unbuffered pipe reader catches cancel_inflight/cancel coalesced with request in one OS write.
    r_fd, w_fd = os.pipe()
    try:
        worker = Ros2NavClientWorker.__new__(Ros2NavClientWorker)
        worker._stdin_buf = bytearray()
        worker._stdin_eof = False
        worker._pending_lines = deque()
        worker._stop_requested = False
        worker.node = object()
        worker._stdin_fileno = lambda: r_fd

        os.write(w_fd, b'{"cmd":"navigate_to_pose","x_m":1.0}\n{"cmd":"cancel"}\n')
        first = worker._next_request_line()
        assert first == '{"cmd":"navigate_to_pose","x_m":1.0}'
        # Second line was already read into _stdin_buf; _poll_inflight_cancel must see it and not re-queue it!
        assert worker._poll_inflight_cancel() is True
        assert list(worker._pending_lines) == []
    finally:
        os.close(r_fd)
        os.close(w_fd)

    # 8. OccupancyGrid2D rejects map.yaml image path traversal outside map directory.
    bad_yaml = tmp_path / "bad_map.yaml"
    bad_yaml.write_text("image: ../../etc/passwd\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes map directory"):
        OccupancyGrid2D.from_map_files(bad_yaml)
    _ = nav_adapter


def test_5cm_wall_gap_rejected_and_grid2d_origin_yaw_negate_unknown(tmp_path: Path) -> None:
    """5 cm wall gap is unreachable for robot_radius_m=0.45; grid2d handles origin[2], negate, unknown."""
    # Build 2-room grid (0.05 m/px, 120x160 = 6m x 8m) separated by solid wall at col 80 with a 1-px (5 cm) gap!
    grid_free = np.zeros((120, 160), dtype=bool)
    grid_free[10:110, 10:80] = True  # Room A (robot at x=2.0, y=3.0)
    grid_free[10:110, 81:150] = True  # Room B (target at x=6.0, y=3.0)
    grid_free[60, 80] = True  # 1-pixel = 5 cm gap in dividing wall!
    occ = OccupancyGrid2D(grid_free, resolution_m=0.05, origin_xy=(0.0, 0.0))

    # Inflated reachability for robot_radius_m=0.45 MUST NOT leak through the 5 cm gap into Room B.
    reach = occ.reachable_mask((2.0, 3.0), robot_radius_m=0.45)
    r_a, c_a = occ.world_to_cell(2.0, 3.0)
    r_b, c_b = occ.world_to_cell(6.0, 3.0)
    assert bool(reach[r_a, c_a]) is True
    assert bool(reach[r_b, c_b]) is False
    assert not np.any(reach[:, 80:])

    pgm = np.full((20, 20), 205, dtype=np.uint8)
    pgm[5:15, 5:15] = 254  # free under negate=0
    pgm[0:3, 0:3] = 0  # occupied under negate=0
    g_std = OccupancyGrid2D.from_pgm_and_meta(
        pgm, {"resolution": 0.1, "origin": [1.0, 2.0, math.pi / 2.0], "free_thresh": 0.196, "occupied_thresh": 0.65}
    )
    assert bool(g_std.grid_unknown[0, 19]) is True
    assert bool(g_std.grid_free[0, 19]) is False
    wx, wy = g_std.cell_to_world(4, 7)
    assert g_std.world_to_cell(wx, wy) == (4, 7)

    # With negate=1, pixel 0 is free (occ_prob = 0.0 < 0.196) and pixel 254 is occupied.
    g_neg = OccupancyGrid2D.from_pgm_and_meta(pgm, {"resolution": 0.1, "origin": [0.0, 0.0, 0.0], "negate": 1})
    assert bool(g_neg.grid_free_top_down[1, 1]) is True
    assert bool(g_neg.grid_occupied_top_down[10, 10]) is True


@pytest.mark.parametrize("command", ["stop", None, '{"cmd":"rotate_base"}'])
@pytest.mark.parametrize("settled", [False, True])
def test_nav_worker_exit_requires_measured_stop(command, settled, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.ros2.navigation.nav_client_worker import Ros2NavClientWorker

    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace(ok=lambda: True))
    worker = Ros2NavClientWorker.__new__(Ros2NavClientWorker)
    worker.node = Mock()
    worker._active_goal_handle = worker._pending_acceptance = None
    worker._stop_requested = True
    monkeypatch.setattr(worker, "_next_request_line", lambda: command)
    monkeypatch.setattr(worker, "handle_rotate_base", lambda req: {"ok": False})
    monkeypatch.setattr(worker, "_wait_for_settle", lambda timeout_s: (settled, 10 if settled else 0))
    if settled:
        worker.serve()
    else:
        with pytest.raises(RuntimeError, match="stop unconfirmed"):
            worker.serve()
    worker.node.destroy_node.assert_called_once()


def test_worker_binds_motion_to_published_grid_and_invalidates_plans_after_reload(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from jiuwensymbiosis.motion.navigation.map_binding import compute_map_fingerprint
    from jiuwensymbiosis.motion.navigation.map_fingerprint import read_map_reference
    from jiuwensymbiosis.ros2.navigation.nav_client_worker import Ros2NavClientWorker

    yaml_path, pgm_path = tmp_path / "map.yaml", tmp_path / "map.pgm"
    yaml_path.write_text(
        "image: map.pgm\nresolution: 0.05\norigin: [-1, 2, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"
    )
    pgm_path.write_bytes(b"P5\n2 2\n255\n" + bytes([0, 255, 128, 255]))
    fingerprint = compute_map_fingerprint(yaml_path, pgm_path)
    msg = NS(
        header=NS(frame_id="map"),
        info=NS(
            height=2,
            width=2,
            resolution=0.05,
            origin=NS(position=NS(x=-1, y=2, z=0), orientation=NS(x=0, y=0, z=0, w=1)),
            map_load_time=NS(sec=1, nanosec=0),
        ),
        data=[-1, 0, 100, 0],
    )
    worker = Ros2NavClientWorker.__new__(Ros2NavClientWorker)
    worker.node = Mock()
    worker._active_goal_handle = worker._pending_acceptance = None
    worker.expected_map_fingerprint = fingerprint
    worker.map_frame = "map"
    worker._localization_epoch = 1
    worker._map_revision = worker._map_reference = None
    monkeypatch.setattr(worker, "_published_map", lambda: msg)
    monkeypatch.setattr(worker, "_read_map_reference", lambda: read_map_reference(yaml_path))

    guard = {"localization_epoch": 1}
    assert worker._motion_map_matches(guard)
    assert worker.map_fingerprint == fingerprint
    msg.data[0] = 100  # LoadMap selected a different grid in the same frame.
    assert not worker._motion_map_matches(guard)
    assert worker.map_fingerprint != fingerprint
    assert worker._localization_epoch == 2
    # Exercise the actual worker dispatch after a map switch between preflight and action send.
    import sys

    monkeypatch.setitem(sys.modules, "rclpy", NS(ok=lambda: True))
    monkeypatch.setitem(sys.modules, "nav2_msgs.action", NS(NavigateToPose=NS(Goal=Mock)))
    worker.nav_cli = Mock()
    rejected = worker.handle_navigate_to_pose({**guard, "x_m": 1.0, "y_m": 0.0, "yaw_rad": 0.0})
    assert not rejected["ok"] and rejected["nav2_terminal_status"] == "PREFLIGHT_REJECTED"
    assert not rejected["goal_reached"] and rejected["stop_confirmation"] == "unknown"
    worker.nav_cli.send_goal_async.assert_not_called()
    msg.data[0] = -1
    assert not worker._motion_map_matches(guard)  # A -> B -> A invalidates the original plan.
    assert worker._motion_map_matches({"localization_epoch": 3})
    msg.header.frame_id = "another_map"
    assert not worker._motion_map_matches({"localization_epoch": 4})
    msg.data = []  # Empty/inactive service response must revoke the last good binding.
    assert not worker._motion_map_matches({"localization_epoch": 5})
    assert worker.map_fingerprint == "unverified"


@pytest.mark.parametrize("motion", ["pose", "spin"])
def test_acceptance_timeout_keeps_one_goal_until_cancel(monkeypatch, motion):
    import sys
    from concurrent.futures import Future
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from jiuwensymbiosis.ros2.navigation import nav_client_worker as module

    now = 0.0

    def advance(node, timeout_sec):
        nonlocal now
        now += timeout_sec

    monkeypatch.setattr(module, "time", NS(monotonic=lambda: now))
    monkeypatch.setitem(sys.modules, "rclpy", NS(ok=lambda: True, spin_once=advance))
    monkeypatch.setitem(sys.modules, "builtin_interfaces.msg", NS(Duration=NS))
    monkeypatch.setitem(sys.modules, "nav2_msgs.action", NS(Spin=NS(Goal=NS), NavigateToPose=Mock()))
    worker = module.Ros2NavClientWorker.__new__(module.Ros2NavClientWorker)
    worker.node = Mock()
    worker._active_goal_handle = worker._pending_acceptance = None
    worker.spin_cli = Mock()
    worker.nav_cli = Mock()
    ack = Future()
    worker.map_frame = "map"
    client, other = (worker.spin_cli, worker.nav_cli) if motion == "spin" else (worker.nav_cli, worker.spin_cli)
    client.send_goal_async.return_value = ack
    monkeypatch.setattr(worker, "_motion_map_matches", lambda req: True)
    monkeypatch.setattr(worker, "_localization_ready", lambda: True)
    monkeypatch.setattr(worker, "_fresh_odom", lambda: True)
    monkeypatch.setattr(worker, "_poll_inflight_cancel", lambda: False)
    monkeypatch.setattr(worker, "_wait_for_settle", lambda timeout_s: (True, 123))
    req = {"dyaw_rad": 0.2}

    result = (
        worker.handle_rotate_base(req)
        if motion == "spin"
        else worker.handle_navigate_to_pose({"x_m": 1, "y_m": 0, "yaw_rad": 0})
    )
    assert not result["ok"] and result["nav2_terminal_status"] == "ACCEPTANCE_UNKNOWN"
    assert not worker.handle_rotate_base(req)["ok"]
    assert not worker.handle_navigate_to_pose({"x_m": 1, "y_m": 0, "yaw_rad": 0})["ok"]
    client.send_goal_async.assert_called_once()
    other.send_goal_async.assert_not_called()
    assert not worker.handle_cancel()["ok"]

    goal = Mock(accepted=True)
    goal.get_result_async.return_value.result.return_value = NS(status=5)
    ack.set_result(goal)
    assert worker.handle_cancel()["ok"]
    goal.cancel_goal_async.assert_called_once()
    assert worker._pending_acceptance is None and worker._active_goal_handle is None


def test_nav_worker_reserves_stdout_for_protocol(tmp_path):
    """Fast DDS can print SHM diagnostics directly to fd 1 during startup."""
    import subprocess
    import sys

    worker = Path(__file__).resolve().parents[3] / "jiuwensymbiosis/ros2/navigation/nav_client_worker.py"
    program = """
import os, runpy, sys
main = runpy.run_path(sys.argv[1])['main']
def serve(args, replies):
    os.write(1, b'DDS diagnostic\\n')
    print('{"ok":true}', file=replies, flush=True)
main.__globals__['_serve_ros'] = serve
main(['--serve', '--scene-id', 'test', '--source-run-id', 'test', '--map-fingerprint', 'test', '--spool-dir', sys.argv[2]])
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", program, str(worker), str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == ['{"ok":true}']
    assert "DDS diagnostic" in result.stderr


def test_nav_worker_e_stop_cancels_inflight_goals_and_rejects_future_motion(monkeypatch) -> None:
    import sys
    from concurrent.futures import Future
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from jiuwensymbiosis.ros2.navigation import nav_client_worker as module

    monkeypatch.setitem(sys.modules, "rclpy", NS(ok=lambda: True, spin_once=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "builtin_interfaces.msg", NS(Duration=NS))
    monkeypatch.setitem(sys.modules, "nav2_msgs.action", NS(Spin=NS(Goal=NS), NavigateToPose=NS(Goal=Mock)))

    worker = module.Ros2NavClientWorker.__new__(module.Ros2NavClientWorker)
    worker.node = Mock()
    worker.map_frame = "map"
    worker.odom_timeout_s = 1.5
    worker.tf_timeout_s = 1.5
    worker._active_goal_handle = None
    worker._pending_acceptance = None
    worker._e_stop_active = False
    worker._last_odom_wall = None
    worker._last_tf_ok_wall = None
    worker._amcl_pose = (0.0, 0.0, 0.0)
    monkeypatch.setattr(worker, "_motion_map_matches", lambda req: True)
    monkeypatch.setattr(worker, "_localization_ready", lambda: True)
    monkeypatch.setattr(worker, "_fresh_odom", lambda: True)
    monkeypatch.setattr(worker, "_poll_inflight_cancel", lambda: False)
    monkeypatch.setattr(worker, "_lookup_base_pose", lambda: (0.0, 0.0, 0.0))
    monkeypatch.setattr(worker, "_wait_for_settle", lambda timeout_s=4.0: (True, 500))
    monkeypatch.setattr(worker, "_localization_status_dict", lambda: {"state": "localized"})

    # 1. In-flight NavigateToPose is immediately canceled when /e_stop=true arrives.
    nav_goal = Mock(accepted=True, goal_id=NS(uuid=bytes(range(16))))
    cancel_fut: Future = Future()
    cancel_fut.set_result(NS())
    nav_res: Future = Future()

    def cancel_nav():
        nav_res.set_result(NS(status=5))
        return cancel_fut

    nav_goal.cancel_goal_async.side_effect = cancel_nav
    nav_goal.get_result_async.return_value = nav_res
    nav_send: Future = Future()
    nav_send.set_result(nav_goal)
    worker.nav_cli = Mock()
    worker.nav_cli.wait_for_server.return_value = True
    monkeypatch.setattr(module._actions, "send_pose", lambda *a, **k: nav_send)

    tick_calls = {"n": 0}

    def tick_fire_estop(_node):
        tick_calls["n"] += 1
        if tick_calls["n"] == 2:
            worker._on_e_stop(NS(data=True))

    monkeypatch.setattr(module._actions, "tick", tick_fire_estop)
    res_nav = worker.handle_navigate_to_pose({"x_m": 1.0, "y_m": 0.0, "yaw_rad": 0.0, "timeout_s": 10.0})
    assert res_nav["ok"] is False
    assert res_nav["goal_reached"] is False
    assert res_nav["reason"] == "e_stop_active"
    assert res_nav["nav2_terminal_status"] == "E_STOP"
    nav_goal.cancel_goal_async.assert_called_once()

    # Latching invariant: a subsequent /e_stop=false must NOT re-enable motion.
    worker._on_e_stop(NS(data=False))
    assert worker._is_e_stop_active() is True

    # Subsequent navigate_to_pose and rotate_base MUST be refused with zero goal dispatch/retries.
    worker.nav_cli.reset_mock()
    worker.spin_cli = Mock()
    refused_nav = worker.handle_navigate_to_pose({"x_m": 1.0, "y_m": 0.0, "yaw_rad": 0.0})
    refused_spin = worker.handle_rotate_base({"dyaw_rad": 0.5})
    assert refused_nav["ok"] is False and refused_nav["reason"] == "e_stop_active"
    assert refused_nav["nav2_terminal_status"] == "E_STOP"
    assert refused_spin["ok"] is False and refused_spin["reason"] == "e_stop_active"
    assert refused_spin["nav2_terminal_status"] == "E_STOP"
    worker.nav_cli.wait_for_server.assert_not_called()
    worker.spin_cli.wait_for_server.assert_not_called()

    # 2. In-flight Spin is immediately canceled when /e_stop=true arrives.
    worker._e_stop_active = False
    spin_goal = Mock(accepted=True, goal_id=NS(uuid=bytes(range(16, 32))))
    spin_cancel_fut: Future = Future()
    spin_cancel_fut.set_result(NS())
    spin_res: Future = Future()

    def cancel_spin():
        spin_res.set_result(NS(status=5))
        return spin_cancel_fut

    spin_goal.cancel_goal_async.side_effect = cancel_spin
    spin_goal.get_result_async.return_value = spin_res
    spin_send: Future = Future()
    spin_send.set_result(spin_goal)
    worker.spin_cli = Mock()
    worker.spin_cli.wait_for_server.return_value = True
    monkeypatch.setattr(module._actions, "send_spin", lambda *a, **k: spin_send)

    spin_ticks = {"n": 0}

    def tick_fire_spin_estop(_node):
        spin_ticks["n"] += 1
        if spin_ticks["n"] == 1:
            worker._on_e_stop(NS(data=True))

    monkeypatch.setattr(module._actions, "tick", tick_fire_spin_estop)
    res_spin = worker.handle_rotate_base({"dyaw_rad": 0.5, "timeout_s": 10.0})
    assert res_spin["ok"] is False
    assert res_spin["reason"] == "e_stop_active"
    assert res_spin["nav2_terminal_status"] == "E_STOP"
    spin_goal.cancel_goal_async.assert_called_once()

    # 3. Even if a lingering _active_goal_handle remained when cancel timed out, e_stop takes precedence
    #    and refuses subsequent motion with reason="e_stop_active" rather than "nav2_previous_goal_unresolved".
    worker._active_goal_handle = Mock(cancel_goal_async=Mock(return_value=spin_cancel_fut))
    monkeypatch.setattr(worker, "handle_cancel", lambda: {"settled": False, "stop_confirmation": "unknown"})
    lingering_nav = worker.handle_navigate_to_pose({"x_m": 1.0, "y_m": 0.0, "yaw_rad": 0.0})
    lingering_spin = worker.handle_rotate_base({"dyaw_rad": 0.5})
    assert lingering_nav["reason"] == "e_stop_active" and lingering_nav["nav2_terminal_status"] == "E_STOP"
    assert lingering_spin["reason"] == "e_stop_active" and lingering_spin["nav2_terminal_status"] == "E_STOP"


@pytest.mark.parametrize(
    "field, value",
    [
        ("settled", "false"),
        ("settled_stamp_ns", 0),
        ("settled_stamp_ns", 1_000_000_000),
        ("stop_confirmation", "unknown"),
        ("settled_stamp_ns", None),
    ],
)
def test_missing_or_stale_stop_locks_motion_until_explicit_cancel(field, value):
    binding = MapBinding("scene", "run", "fp")

    class Transport(_FakeRos2NavTransport):
        def request(self, payload, **kwargs):
            reply = super().request(payload, **kwargs)
            if payload["cmd"] == "navigate_to_pose":
                reply[field] = value
            return reply

    tr = Transport(binding)
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=tr)
    result = env.navigate_to_pose(1, 2, 0)
    assert not result["ok"] and result["stop_confirmation"] == "unknown"
    assert not env.rotate_base(0.5)["ok"]
    assert not env.rotate_base_for_relocalization(0.5)["ok"]
    assert not env.navigate_to_pose(0, 0, 0)["ok"]
    assert [c["cmd"] for c in tr.commands].count("navigate_to_pose") == 1
    assert not any(c["cmd"] == "rotate_base" for c in tr.commands)
    assert env.cancel_navigation()["ok"]
    assert env.rotate_base(0.5)["ok"]


def test_timeout_does_not_transfer_motion_ownership_to_another_goal():
    binding = MapBinding("scene", "run", "fp")

    class Transport(_FakeRos2NavTransport):
        def request(self, payload, **kwargs):
            if payload["cmd"] == "navigate_to_pose":
                raise TimeoutError("no worker reply")
            return super().request(payload, **kwargs)

    env = Ros2NavigationEnv(expected_map_binding=binding, transport=Transport(binding))
    with pytest.raises(TimeoutError):
        env.navigate_to_pose(1, 2, 0)
    assert not env.rotate_base(0.2)["ok"]
    assert env.cancel_navigation()["ok"]
    assert env.rotate_base(0.2)["ok"]


def test_missing_localization_timestamp_and_wrong_env_map_never_dispatch():
    binding = MapBinding("scene", "run", "fp")
    tr = _FakeRos2NavTransport(binding)
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=tr)
    tr.stamp_ns = 0
    assert not env.navigate_to_pose(1, 0, 0)["ok"]
    tr.stamp_ns = 1_000_000_000
    tr.binding = MapBinding("scene", "run", "different")
    assert not env.navigate_to_pose(1, 0, 0, expected_map_binding=tr.binding)["ok"]
    assert all(c["cmd"] == "status" for c in tr.commands)


def test_success_without_final_pose_does_not_report_arrival():
    class Transport(_FakeRos2NavTransport):
        def request(self, payload, **kwargs):
            reply = super().request(payload, **kwargs)
            reply.pop("pose_xy_yaw", None)
            return reply

    binding = MapBinding("scene", "run", "fp")
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=Transport(binding))
    response = env.navigate_to_pose(1, 2, 0)
    assert response["settled"] and not response["ok"] and not response["goal_reached"]
    assert response["reason"] == "missing_goal_feedback"


def test_unresolved_cancel_does_not_claim_measured_stop(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.ros2.navigation import nav_client_worker as module

    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace(ok=lambda: False))
    worker = module.Ros2NavClientWorker.__new__(module.Ros2NavClientWorker)
    worker._pending_acceptance = None
    goal = Mock()
    worker._active_goal_handle = goal
    goal.get_result_async.return_value.result.return_value.status = 2
    monkeypatch.setattr(worker, "_wait_for_settle", lambda timeout_s: (True, 123))
    result = worker.handle_cancel()
    assert not result["ok"] and result["stop_confirmation"] == "unknown"
    assert worker._active_goal_handle is goal


def test_direct_status_query_owns_worker_until_disconnect(monkeypatch):
    from unittest.mock import Mock

    binding = MapBinding("scene", "run", "fp")
    transport = _FakeRos2NavTransport(binding)
    opened, closed = Mock(), Mock()
    monkeypatch.setattr(transport, "connect", opened)
    monkeypatch.setattr(transport, "disconnect", closed)
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=transport)
    with pytest.raises(RuntimeError, match="measured stop"):
        env.capture_settled_rgbd_raw()
    env.get_localization_status()
    env.get_localization_status()
    env.disconnect()
    env.disconnect()
    opened.assert_called_once()
    closed.assert_called_once()


def test_worker_rechecks_localization_before_sending_goal(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.ros2.navigation.nav_client_worker import Ros2NavClientWorker

    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace(ok=lambda: True))
    worker = Ros2NavClientWorker.__new__(Ros2NavClientWorker)
    worker._active_goal_handle = worker._pending_acceptance = worker._amcl_pose = None
    worker.nav_cli = Mock()
    monkeypatch.setattr(worker, "_motion_map_matches", lambda req: True)
    monkeypatch.setattr(worker, "_poll_inflight_cancel", lambda: False)
    result = worker.handle_navigate_to_pose({"x_m": 1, "y_m": 0, "yaw_rad": 0})
    assert not result["ok"] and result["reason"] == "localization_not_ready"
    worker.nav_cli.send_goal_async.assert_not_called()


def test_navigation_action_requires_a_guard_and_rejects_old_epoch():
    binding = MapBinding("scene", "run", "fp")
    tr = _FakeRos2NavTransport(binding)
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=tr)
    api = Ros2NavigationApi(env)
    missing = api.navigate_to_pose(1, 2, 0)
    assert missing["reason"] == "missing_navigation_plan" and not missing["goal_reached"]
    env.get_observation()
    tr.epoch += 1
    env.get_observation()
    stale = api.navigate_to_pose(1, 2, 0)
    assert "localization_epoch_changed" in stale["reason"] and not stale["goal_reached"]
    assert all(c["cmd"] == "status" for c in tr.commands)
    api.prepare_navigation()
    assert api.navigate_to_pose(1, 2, 0)["ok"]


def _navigation_session():
    from jiuwensymbiosis.agent import RobotSession

    binding = MapBinding("scene", "run", "fp")
    transport = _FakeRos2NavTransport(binding)
    env = Ros2NavigationEnv(expected_map_binding=binding, transport=transport)
    return RobotSession(env=env, api=Ros2NavigationApi(env), name="nav2"), transport


@pytest.mark.parametrize("relocalize", [False, True])
def test_stepagent_prepares_navigation_before_first_tool_without_feedback(tmp_path, relocalize):
    from jiuwensymbiosis.agent import run_robot_task
    from tests.mocks.scripted_agent import Script

    session, transport = _navigation_session()
    goal = {"x_m": 1.0, "y_m": 2.0, "yaw_rad": 0.0}
    script = Script(tmp_path, ("navigate_to_pose", goal))
    script.config.modules.tracing.enabled = False

    async def decide(*args, **kwargs):
        if relocalize and not script.requests:
            transport.epoch += 1
        return await script.invoke(*args, **kwargs)

    script.config.model._client.invoke = decide
    with session:
        run_robot_task(session, "navigate", script.config)
    goals = [c for c in transport.commands if c["cmd"] == "navigate_to_pose"]
    expected = [] if relocalize else [(1.0, 1)]
    assert [(c["x_m"], c["localization_epoch"]) for c in goals] == expected


@pytest.mark.parametrize("replacement", ["valid", "failed", "stale", "empty", "unlocalized"])
def test_fastagent_replans_after_relocalization_without_reusing_old_goal(tmp_path, monkeypatch, replacement):
    from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_fast_task
    from jiuwensymbiosis.agent.fast import PlanResult
    from jiuwensymbiosis.agent.mock_model import build_mock_model
    from tests.mocks.scripted_agent import stub_fast_plan

    session, transport = _navigation_session()
    config = RobotAgentConfig(
        model_spec=ModelSpec(),
        workspace=str(tmp_path),
        model=build_mock_model(),
        execution={"fastagent": {"max_replans": 1}},
    )
    plan = stub_fast_plan(monkeypatch)

    def choose_goal(*args, **kwargs):
        if replacement == "unlocalized":
            transport.loc_state = "lost" if plan.call_count == 1 else "localized"
        if plan.call_count == 1 or replacement == "stale":
            # Relocalization while the model is planning must invalidate that snapshot.
            transport.epoch += 1
        elif replacement == "failed":
            raise RuntimeError("no replacement")
        elif replacement == "empty":
            return PlanResult(sequence=[], tier="action")
        params = {"x_m": float(plan.call_count), "y_m": 2.0, "yaw_rad": 0.0}
        return PlanResult(sequence=[{"op": "navigate_to_pose", "params": params}], tier="action")

    plan.side_effect = choose_goal
    with session:
        result = run_fast_task(session, "navigate", config)
    assert plan.call_count == 2
    goals = [c for c in transport.commands if c["cmd"] == "navigate_to_pose"]
    if replacement == "valid":
        assert result["ok"], result
        assert [(c["x_m"], c["localization_epoch"]) for c in goals] == [(2.0, 2)]
    else:
        assert not result["ok"]
        assert not goals


@pytest.mark.parametrize("failure", ["unlocalized", "timeout", "malformed"])
def test_stepagent_failed_preparation_keeps_dialogue_and_blocks_goals(tmp_path, monkeypatch, failure):
    from jiuwensymbiosis.agent import run_robot_task
    from tests.mocks.scripted_agent import Script

    session, transport = _navigation_session()
    goal = {"x_m": 1.0, "y_m": 2.0, "yaw_rad": 0.0}
    script = Script(tmp_path, ("navigate_to_pose", goal))
    script.config.modules.tracing.enabled = False
    with session:
        session.api.prepare_navigation()
        with monkeypatch.context() as patch:
            if failure == "unlocalized":
                patch.setattr(transport, "loc_state", "lost")
            elif failure == "malformed":
                patch.setattr(transport, "_loc_dict", lambda: {})
            else:

                def timeout(*args, **kwargs):
                    raise TimeoutError("no status")

                patch.setattr(transport, "request", timeout)
            result = run_robot_task(session, "navigate", script.config)
            assert result["output"] == "done"
            assert "missing_navigation_plan" in str(script.requests)
        session.env.get_observation()
        assert session.api.navigate_to_pose(1, 2, 0)["reason"] == "missing_navigation_plan"
        assert not any(c["cmd"] == "navigate_to_pose" for c in transport.commands)
        retry = Script(tmp_path, ("navigate_to_pose", goal))
        retry.config.modules.tracing.enabled = False
        run_robot_task(session, "navigate again", retry.config)
        assert sum(c["cmd"] == "navigate_to_pose" for c in transport.commands) == 1


@pytest.mark.parametrize("state", ["new", "closed", "lost"])
async def test_stream_keeps_dialogue_without_opening_a_worker(tmp_path, monkeypatch, state):
    from jiuwensymbiosis.agent import build_robot_agent
    from jiuwensymbiosis.agent.mock_model import AssistantMessageChunk
    from tests.mocks.scripted_agent import Script

    session, transport = _navigation_session()
    if state != "new":
        session.connect()
        transport.loc_state = "lost"
    if state == "closed":
        session.disconnect()
    transport.commands.clear()
    script = Script(tmp_path)
    script.config.modules.tracing.enabled = False

    async def chunks(messages, **kwargs):
        script.requests.append(messages)
        yield AssistantMessageChunk(content="done")

    monkeypatch.setattr(script.config.model._client, "stream", chunks)
    agent = build_robot_agent(session, script.config)
    try:
        async for _ in agent.stream({"query": "hello"}):
            pass
        assert script.requests
        expected = ["status"] if state == "lost" else []
        assert [c["cmd"] for c in transport.commands] == expected
    finally:
        await agent.close()
        session.disconnect()


def test_fastagent_status_outage_returns_a_failed_step(tmp_path, monkeypatch):
    from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_fast_task
    from jiuwensymbiosis.agent.fast import PlanResult
    from jiuwensymbiosis.agent.mock_model import build_mock_model
    from tests.mocks.scripted_agent import stub_fast_plan

    session, transport = _navigation_session()
    config = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), model=build_mock_model())
    plan = stub_fast_plan(monkeypatch)
    original = transport.request

    def no_status(payload, **kwargs):
        if payload["cmd"] == "status":
            raise TimeoutError("status unavailable")
        return original(payload, **kwargs)

    def choose_goal(*args, **kwargs):
        monkeypatch.setattr(transport, "request", no_status)
        goal = {"x_m": 1.0, "y_m": 2.0, "yaw_rad": 0.0}
        return PlanResult(sequence=[{"op": "navigate_to_pose", "params": goal}], tier="action")

    plan.side_effect = choose_goal
    with session:
        result = run_fast_task(session, "navigate", config)
    assert not result["ok"]
    assert not result["steps"][0]["ok"]
    assert "status unavailable" in result["steps"][0]["reason"]
    assert not any(c["cmd"] == "navigate_to_pose" for c in transport.commands)


def test_navigation_plan_drift_only_reports_changes_and_propagates_cancellation(monkeypatch):
    from jiuwensymbiosis.agent.cancel import RunCancelled
    from jiuwensymbiosis.agent.fast.runner import _navigation_drift

    session, transport = _navigation_session()
    assert _navigation_drift(object()) is None
    assert session.env.navigation_plan_drift() is None
    assert not transport.commands
    with session:
        session.api.prepare_navigation()
        assert session.env.navigation_plan_drift() is None
        transport.epoch += 1
        assert "localization_epoch_changed" in _navigation_drift(session)

        def cancelled():
            raise RunCancelled()

        monkeypatch.setattr(session.env, "get_localization_status", cancelled)
        with pytest.raises(RunCancelled):
            _navigation_drift(session)

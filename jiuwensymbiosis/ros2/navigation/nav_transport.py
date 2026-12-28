# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-writer transport for the standalone Nav2 worker."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from jiuwensymbiosis._cancel_context import current_cancel_token
from jiuwensymbiosis.motion.navigation.map_binding import MapBinding
from jiuwensymbiosis.ros2.contracts import DEFAULT_FASTDDS_PROFILE, Nav2Endpoints, private_spool
from jiuwensymbiosis.ros2.worker import ResidentWorker, read_line, worker_path

REQUIRED_NAV_SOURCE = "ros2_nav2"


def build_system_ros2_env(
    *,
    ros_distro: str = "jazzy",
    ros_root: Path = Path("/opt/ros"),
    ros_domain_id: int | None = None,
    fastdds_profiles_file: Path | str | None = None,
) -> dict[str, str]:
    """Build a clean system-Python ROS 2 environment free of Conda ``PYTHONPATH`` pollution."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", ros_distro):
        raise ValueError(f"Invalid ros_distro: {ros_distro!r}")
    env_profile = os.environ.get("FASTDDS_DEFAULT_PROFILES_FILE") or os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE")
    resolved_fastdds = (
        Path(fastdds_profiles_file)
        if fastdds_profiles_file is not None
        else (Path(env_profile) if env_profile else DEFAULT_FASTDDS_PROFILE)
    )
    env = dict(os.environ)
    for key in (
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "CONDA_SHLVL",
        "PYTHONPATH",
        "PYTHONHOME",
        "SNAP",
        "SNAP_COMMON",
        "SNAP_USER_COMMON",
        "SNAP_DATA",
        "SNAP_USER_DATA",
    ):
        env.pop(key, None)
    # Use the ROS binary distribution directly. Custom overlays can supply
    # their own environment via env_overrides without executing a shell.
    prefix = ros_root / ros_distro
    if prefix.is_dir():
        env["ROS_VERSION"] = "2"
        env["ROS_PYTHON_VERSION"] = "3"
        env["ROS_DISTRO"] = ros_distro
        prefixes = [str(prefix), *env.get("AMENT_PREFIX_PATH", "").split(os.pathsep)]
        env["AMENT_PREFIX_PATH"] = os.pathsep.join(dict.fromkeys(filter(None, prefixes)))
        env["PATH"] = os.pathsep.join((str(prefix / "bin"), env.get("PATH", os.defpath)))
        lib = prefix / "lib"
        python_paths = sorted(lib.glob("python3.*/site-packages"))
        python_paths.extend(sorted((prefix / "local/lib").glob("python3.*/dist-packages")))
        if python_paths:
            env["PYTHONPATH"] = os.pathsep.join(map(str, python_paths))
        libraries = [str(lib), *map(str, sorted(lib.glob("*-linux-gnu")))]
        previous = env.get("LD_LIBRARY_PATH")
        if previous:
            libraries.append(previous)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
    if resolved_fastdds.is_file():
        profile = str(resolved_fastdds.resolve())
        env["FASTRTPS_DEFAULT_PROFILES_FILE"] = profile
        env["FASTDDS_DEFAULT_PROFILES_FILE"] = profile
        env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    if ros_domain_id is not None:
        env["ROS_DOMAIN_ID"] = str(int(ros_domain_id))
    return env


@runtime_checkable
class Ros2NavTransport(Protocol):
    """Transport boundary between the host environment and ROS 2 worker."""

    def connect(self) -> None:
        """Start the worker and verify its readiness."""

    def disconnect(self) -> None:
        """Release the worker or raise on an unconfirmed shutdown."""

    def request(self, payload: dict[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
        """Send one command and return its reply within the timeout."""
        ...


@dataclass
class _Flight:
    interrupted: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    reply: dict[str, Any] | None = None


class SubprocessRos2NavTransport:
    """Production transport driving ``ros2/navigation/nav_client_worker.py`` under ``/usr/bin/python3``."""

    def __init__(
        self,
        map_binding: MapBinding,
        *,
        ros2_python: str = "/usr/bin/python3",
        map_reference_yaml: Path | None = None,
        use_sim_time: bool = True,
        spool_dir: Path | str | None = None,
        env_overrides: dict[str, str] | None = None,
        endpoints: Nav2Endpoints | None = None,
    ) -> None:
        self.map_binding = map_binding
        self.ros2_python = ros2_python
        self.map_reference_yaml = map_reference_yaml
        self.use_sim_time = use_sim_time
        self.endpoints = endpoints or Nav2Endpoints()
        self._spool_parent = Path(spool_dir) if spool_dir is not None else None
        self._spool: tempfile.TemporaryDirectory[str] | None = None
        self._env_overrides = build_system_ros2_env()
        self._env_overrides.update(env_overrides or {})
        self._worker = ResidentWorker(
            self._make_cmd,
            label="[Ros2Nav2]",
            retry_after_write=False,
            env_fn=lambda _cmd: self._env_overrides,
            read_reply=self._read_reply,
        )
        self._req_lock = threading.Lock()
        self._state = threading.Lock()
        self._flight: _Flight | None = None
        self._closed = False

    @property
    def spool_dir(self) -> Path:
        if self._spool is None:
            if self._spool_parent is not None:
                self._spool_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                private_spool(self._spool_parent)
            self._spool = tempfile.TemporaryDirectory(prefix="jiuwen_nav2_", dir=self._spool_parent)
        return private_spool(Path(self._spool.name))

    def _make_cmd(self) -> list[str]:
        script = worker_path("jiuwensymbiosis.ros2.navigation.nav_client_worker")
        cmd = [
            self.ros2_python,
            str(script),
            "--serve",
            "--scene-id",
            self.map_binding.scene_id,
            "--source-run-id",
            self.map_binding.source_run_id,
            "--map-fingerprint",
            self.map_binding.map_fingerprint,
            "--map-frame",
            self.map_binding.map_frame,
            "--spool-dir",
            str(self.spool_dir),
        ]
        for key, value in asdict(self.endpoints).items():
            cmd.extend(["--" + key.replace("_", "-"), value])
        if self.map_reference_yaml is not None:
            cmd.extend(["--map-reference-yaml", str(self.map_reference_yaml.resolve())])
        if self.use_sim_time:
            cmd.append("--use-sim-time")
        return cmd

    def connect(self) -> None:
        with self._state:
            self._closed = False
        try:
            reply = self.request({"cmd": "ping"}, timeout_s=15.0)
            if reply.get("ok") is not True:
                raise RuntimeError(f"ROS 2 Nav2 worker ping failed: {reply}")
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        with self._state:
            self._closed = True
            if self._flight is not None:
                self._flight.interrupted.set()
        with self._req_lock:
            self._worker.stop()
            if self._spool is not None:
                self._spool.cleanup()
                self._spool = None

    def _read_reply(self, proc: subprocess.Popen[str], timeout_s: float) -> str | None:
        # Called only by the same thread that wrote and flushed the command.
        # Cancellation callbacks signal this request, never write the pipe.
        flight = self._flight
        if flight is None:
            return read_line(proc, timeout_s)
        deadline = time.monotonic() + timeout_s
        token = current_cancel_token()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            if flight.interrupted.is_set() or (token is not None and token.is_set()):
                if proc.stdin is None:
                    raise BrokenPipeError("Nav2 worker lost its command channel")
                proc.stdin.write('{"cmd":"cancel_inflight"}\n')
                proc.stdin.flush()
                return read_line(proc, min(left, 12.0))
            line = read_line(proc, min(left, 0.05))
            if line is not None:
                return line

    def cancel_inflight(self, *, wait_s: float = 12.0) -> dict[str, Any] | None:
        with self._state:
            flight = self._flight
            if flight is None:
                return None
            flight.interrupted.set()
        if not flight.finished.wait(timeout=wait_s) or flight.reply is None:
            return {"ok": False, "settled": False, "stop_confirmation": "unknown", "source": REQUIRED_NAV_SOURCE}
        reply = flight.reply
        terminal = reply.get("nav2_terminal_status")
        confirmed = terminal in {"SUCCEEDED", "CANCELED", "ABORTED"} and reply.get("stop_confirmation") == "measured"
        return {**reply, "ok": confirmed and reply.get("settled") is True}

    def request(self, payload: dict[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
        cmd = payload.get("cmd")
        if cmd == "cancel":
            result = self.cancel_inflight(wait_s=timeout_s)
            if result is not None:
                return result
        flight = _Flight() if cmd in ("navigate_to_pose", "rotate_base") else None
        with self._req_lock:
            with self._state:
                if self._closed:
                    raise RuntimeError("Nav2 transport is closed")
                self._flight = flight
            unregister = None
            try:
                if flight is not None:
                    token = current_cancel_token()
                    register = getattr(token, "on_cancel", None)
                    if callable(register):
                        unregister = register(flight.interrupted.set)
                    if token is not None:
                        token.raise_if_set()
                response = self._worker.request_json(
                    json.dumps(payload, allow_nan=False),
                    timeout_s=timeout_s,
                    bad_output_reason="nav_worker_invalid_json",
                )
                if response is None or "source" not in response:
                    response = {
                        "ok": False,
                        "goal_reached": False,
                        "settled": False,
                        "stop_confirmation": "unknown",
                        "reason": "nav_worker_unavailable",
                        "source": REQUIRED_NAV_SOURCE,
                        "nav2_terminal_status": "WORKER_UNAVAILABLE",
                        "settled_stamp_ns": 0,
                    }
                if flight is not None:
                    flight.reply = response
                return response
            finally:
                if unregister is not None:
                    unregister()
                with self._state:
                    self._flight = None
                    if flight is not None:
                        flight.finished.set()

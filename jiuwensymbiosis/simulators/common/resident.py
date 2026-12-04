"""A GUI lease on a per-user simulator service; detaching keeps the world alive."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from jiuwensymbiosis.simulators.common.preview import _worker_environment
from jiuwensymbiosis.simulators.common.resident_transport import (
    MAX_REQUEST,
    MAX_RESPONSE,
    PROTOCOL,
    receive_message,
    runtime_fingerprint,
    send_message,
)
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)
_STOPPING = {"state": "stopping", "message": "正在释放仿真后台资源…"}


class ResidentPreview:
    """Attach explicitly; status never starts a service or replaces its selected world."""

    def __init__(self, *, state_dir: Path | None = None) -> None:
        self.state_dir = (state_dir or Path.home() / ".jiuwensymbiosis" / "genesis-preview").resolve()
        self.path = self.state_dir / "service.sock"
        self._client_id = uuid.uuid4().hex
        self._attached = False
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._stopping = False
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._state: dict[str, Any] = {"state": "stopped", "message": "仿真后台未连接"}
        self._fingerprint = runtime_fingerprint()

    def _rpc(self, method: str, *, timeout: float = 5, cancelled: threading.Event | None = None, **params: Any) -> Any:
        if cancelled is not None and cancelled.is_set():
            raise RuntimeError("任务已取消。")
        if method not in {"ping", "attach", "detach", "stop"} and not self._attached:
            raise RuntimeError("仿真客户端连接已失效，请重新连接。")
        request_id = uuid.uuid4().hex
        sent_cancel = False

        def poll() -> None:
            nonlocal sent_cancel
            if cancelled is not None and cancelled.is_set() and not sent_cancel:
                reply = self._object("cancel_request", request_id=request_id)
                sent_cancel = reply.get("cancelled") is True

        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(3)
                connection.connect(str(self.path))
                send_message(
                    connection,
                    {"method": method, "client_id": self._client_id, "id": request_id, "params": params},
                    limit=MAX_REQUEST,
                )
                reply = receive_message(connection, limit=MAX_RESPONSE, timeout=timeout, poll=poll)
        except OSError as exc:
            raise RuntimeError("仿真后台连接中断，请重新连接；运行中的任务不会自动重试。") from exc
        if not reply.get("ok"):
            error = {"ValueError": ValueError, "TimeoutError": TimeoutError}.get(reply.get("error"), RuntimeError)
            raise error(reply.get("message", "仿真后台请求失败"))
        return reply["result"]

    def _object(self, method: str, **params: Any) -> dict:
        result = self._rpc(method, **params)
        if not isinstance(result, dict):
            raise RuntimeError("仿真后台返回了无效的对象响应。")
        return result

    def _ping(self) -> dict | None:
        try:
            return self._object("ping", timeout=1)
        except (RuntimeError, TimeoutError):
            return None

    def _ensure_service(self) -> None:
        if sys.platform not in {"linux", "darwin"}:
            raise RuntimeError("仿真后台支持 Linux 或 macOS。")
        if len(os.fsencode(self.path)) >= (104 if sys.platform == "darwin" else 108):
            raise ValueError("Genesis state directory is too long for a Unix socket")
        import fcntl

        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.state_dir / "launch.lock").open("a") as launch:
            fcntl.flock(launch, fcntl.LOCK_EX)
            health = self._ping()
            if health is None:
                # An unresponsive live owner is not a stale socket. Never spawn a
                # duplicate GPU owner or terminate a process by a stored PID.
                with (self.state_dir / "service.lock").open("a") as ownership:
                    try:
                        fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise RuntimeError("仿真后台仍持有资源，但未响应。请检查后台日志。") from exc
                with (self.state_dir / "resident.log").open("ab") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "jiuwensymbiosis.simulators.common.resident_server",
                            "--state-dir",
                            str(self.state_dir),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        cwd=self.state_dir,
                        env=_worker_environment(),
                        start_new_session=True,
                    )
                deadline = time.monotonic() + 15
                while health is None and time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("仿真后台启动失败，请检查 resident.log。")
                    time.sleep(0.1)
                    health = self._ping()
                if health is None:
                    raise TimeoutError("仿真后台未及时响应，请检查 resident.log。")
            if health.get("protocol") != PROTOCOL or health.get("fingerprint") != self._fingerprint:
                raise RuntimeError("仿真后台版本与当前 GUI 不一致，请释放后台资源后重启。")

    def _attach(self, *, launch: bool = False) -> None:
        with self._lock:
            if self._attached:
                return
            if launch:
                self._ensure_service()
            else:
                health = self._ping()
                if health is None:
                    raise RuntimeError("仿真后台未运行或未响应，请检查后台状态。")
                if health.get("protocol") != PROTOCOL or health.get("fingerprint") != self._fingerprint:
                    raise RuntimeError("仿真后台版本与当前客户端不一致。")
            self._client_id = uuid.uuid4().hex
            self._rpc("attach")
            with self._state_lock:
                self._heartbeat_stop = threading.Event()
                self._attached = True
            self._heartbeat_thread = threading.Thread(target=self._heartbeat, daemon=True)
            self._heartbeat_thread.start()

    def _heartbeat(self) -> None:
        stop = self._heartbeat_stop
        while not stop.wait(1):
            try:
                self._rpc("heartbeat", timeout=2)
            except (RuntimeError, TimeoutError) as exc:
                with self._lock, self._state_lock:
                    if self._heartbeat_stop is stop and not stop.is_set():
                        self._attached = False
                        self._state = {"state": "failed", "message": str(exc)}
                return  # Lost ownership is terminal for existing work.

    def status(self) -> dict:
        with self._state_lock:
            if self._stopping:
                return _STOPPING.copy()
            if not self._attached:
                return self._state.copy()
            lease = self._heartbeat_stop
        try:
            observed = self._object("status")
        except (RuntimeError, TimeoutError) as exc:
            observed = {"state": "failed", "message": str(exc)}
        with self._state_lock:
            if self._stopping:
                return _STOPPING.copy()
            # A read may finish after release or after a new service was attached.
            if self._attached and self._heartbeat_stop is lease:
                self._state = observed
            return self._state.copy()

    def connect(self) -> dict:
        """Attach to an existing backend without launching or configuring it."""
        self._attach()
        return self.status()

    def start(self) -> dict:
        with self._lock:
            with self._state_lock:
                if self._attached and (self._heartbeat_thread is None or not self._heartbeat_thread.is_alive()):
                    self._heartbeat_stop.set()
                    self._attached = False
            try:
                self._attach(launch=True)
                return self._object("start", timeout=15)
            except (RuntimeError, TimeoutError, ValueError) as exc:
                with self._state_lock:
                    self._state = {"state": "failed", "message": str(exc)}
                raise

    def close(self) -> dict:
        """Detach this GUI, cancelling its work without releasing the GPU world."""
        with self._lock:
            if not self._attached:
                return {"detached": True}
            result = self._object("detach", timeout=20)
            with self._state_lock:
                self._heartbeat_stop.set()
                self._attached = False
            if not result["detached"]:
                raise RuntimeError(result["error"])
            return result

    def stop(self) -> dict:
        """Explicit user operation: release the shared backend and all GPU resources."""
        import fcntl

        with self._lock:
            if not self._attached and self._ping() is None:
                raise RuntimeError("仿真后台未运行或未响应，请检查后台状态。")
            with self._state_lock:
                self._stopping = True
            try:
                with (self.state_dir / "launch.lock").open("a") as launch:
                    fcntl.flock(launch, fcntl.LOCK_EX)
                    result = self._stop_service()
                    with self._state_lock:
                        self._heartbeat_stop.set()
                        self._attached = False
                    self._wait_for_listener_release()
                with self._state_lock:
                    self._state = result
                return result
            except (RuntimeError, OSError) as exc:
                with self._state_lock:
                    self._state = {"state": "failed", "message": str(exc)}
                raise
            finally:
                with self._state_lock:
                    self._stopping = False

    def _stop_service(self) -> dict:
        if self._attached:
            return self._object("stop", timeout=20)
        # Register only for shutdown. A failed stop must not grant normal access
        # to a resident with an incompatible runtime fingerprint.
        self._client_id = uuid.uuid4().hex
        self._rpc("attach")
        try:
            return self._object("stop", timeout=20)
        except Exception:
            try:
                self._rpc("detach", timeout=20)
            except (OSError, RuntimeError, ValueError):
                logger.warning("Could not release the shutdown client", exc_info=True)
            raise

    def _wait_for_listener_release(self) -> None:
        """Confirm the service exited while its launch lock excludes a replacement."""
        import fcntl

        # The stop reply is sent before the listener closes and unlocks ownership.
        deadline = time.monotonic() + 3
        with (self.state_dir / "service.lock").open("a") as ownership:
            while True:
                try:
                    fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("仿真后台未及时释放监听资源，请检查 resident.log。") from exc
                    time.sleep(0.05)

    def configure(self, **options: Any) -> dict:
        self._attach(launch=True)
        return self._object("configure", timeout=20, **options)

    def reset_scene(self) -> dict:
        return self._object("reset_scene", timeout=20)

    def latest_frame(self) -> dict | None:
        if not self._attached or self._stopping:
            return None
        response = self._object("poll")
        frame = response["frame"]
        if frame is not None and not isinstance(frame, dict):
            raise RuntimeError("仿真后台返回了无效的视频响应。")
        return frame

    def acknowledge_frame(self, sequence: int) -> None:
        self._rpc("acknowledge_frame", sequence=sequence)

    def request_keyframe(self) -> None:
        self._rpc("request_keyframe")

    def set_streaming(self, enabled: bool) -> None:
        if self._attached:
            self._rpc("set_streaming", enabled=enabled)

    def camera_command(self, action: str, **values: float) -> dict:
        return self._object("camera_command", action=action, **values)

    def select(
        self, *, action: str, u: float, v: float, scene_instance_id: str, config_revision: int, camera_revision: int
    ) -> dict:
        return self._object(
            "select",
            timeout=12,
            action=action,
            u=u,
            v=v,
            scene_instance_id=scene_instance_id,
            config_revision=config_revision,
            camera_revision=camera_revision,
        )

    def base_command(self, **values: Any) -> dict:
        return self._object("base_command", **values)

    def capture_image(
        self, camera_name: str = "observer", *, cancelled: threading.Event | None = None, **options: Any
    ) -> dict:
        return self._object("capture_image", camera_name=camera_name, timeout=15, cancelled=cancelled, **options)

    def policy_action(self, owner: str, kind: str, *, cancelled: threading.Event | None = None, **options: Any) -> dict:
        from ..mujoco.policy_actions import action_wait_s

        return self._object(
            "policy_action", owner=owner, kind=kind, timeout=action_wait_s(kind) + 15, cancelled=cancelled, **options
        )

    def query_scene(self, operation: str, params: dict, *, cancelled: threading.Event | None = None) -> dict:
        return self._object("query_scene", operation=operation, params=params, timeout=65, cancelled=cancelled)

    def acquire_motion(self) -> str:
        owner = self._rpc("acquire_motion")
        if not isinstance(owner, str):
            raise RuntimeError("仿真后台返回了无效的控制权响应。")
        return owner

    def release_motion(self, owner: str) -> None:
        self._rpc("release_motion", owner=owner, timeout=15)

    def cancel_motion(self, owner: str, request_id: str | None = None) -> None:
        self._rpc("cancel_motion", owner=owner, request_id=request_id)

    def motion_state(self, owner: str) -> dict:
        return self._object("motion_state", owner=owner)

    def navigate_relative(
        self, owner: str, dx: float, dy: float, dyaw: float, *, cancelled: threading.Event | None = None
    ) -> dict:
        return self._object("navigate_relative", owner=owner, dx=dx, dy=dy, dyaw=dyaw, timeout=110, cancelled=cancelled)

    def move_arm(
        self, owner: str, *, targets=None, poses=None, group=None, speed=1.0, effector=None, opened=None, cancelled=None
    ) -> dict:
        return self._object(
            "move_arm",
            owner=owner,
            targets=targets,
            poses=poses,
            group=group,
            speed=speed,
            effector=effector,
            opened=opened,
            timeout=190,
            cancelled=cancelled,
        )

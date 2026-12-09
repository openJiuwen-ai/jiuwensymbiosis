"""One WebRTC viewer lease over a GUI-owned preview; optional media imports are lazy."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from fractions import Fraction
from functools import partial
from typing import Any

from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.common.resident import ResidentPreview
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)


class StreamError(Exception):
    """A recoverable media/lifecycle error that the viewer can display."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


def make_video_track(preview: SimulationPreview | ResidentPreview) -> Any:
    """Create a track without importing any simulator SDK into the GUI process."""
    from aiortc import VideoStreamTrack
    from aiortc.mediastreams import MediaStreamError
    from av import Packet

    class PreviewTrack(VideoStreamTrack):
        def __init__(self) -> None:
            super().__init__()
            self.sequence = -1
            self.epoch: float | None = None
            self.keyframes = 0
            self.waiting_keyframe = False
            self.keyframe_requested = False

        def request_keyframe(self):
            self.keyframe_requested = True

        async def recv(self):
            await asyncio.sleep(0)
            while self.readyState == "live":
                if self.keyframe_requested:
                    self.keyframe_requested = False
                    await asyncio.to_thread(preview.request_keyframe)
                sample = await asyncio.to_thread(preview.latest_frame)
                status = await asyncio.to_thread(preview.status)
                state = status["state"]
                if state in {"starting", "reconfiguring", "resetting"}:
                    await asyncio.sleep(0.01)
                    continue
                if state != "ready":
                    raise MediaStreamError
                if sample is not None and sample["sequence"] != self.sequence:
                    self.sequence = sample["sequence"]
                    identity = status.get("scene", {}).get("instance_id")
                    mismatched = (
                        sample.get("scene_instance_id") != identity
                        or sample.get("config_revision") != status.get("config_revision")
                        or sample.get("stream_epoch") != status.get("stream_epoch")
                    )
                    if identity and mismatched:
                        await asyncio.to_thread(preview.acknowledge_frame, self.sequence)
                        await asyncio.to_thread(preview.request_keyframe)
                        self.waiting_keyframe = True
                        continue
                    if time.monotonic() - sample["captured_at"] >= 2:
                        await asyncio.to_thread(preview.request_keyframe)
                        self.waiting_keyframe = True
                    if self.waiting_keyframe:
                        if not sample.get("keyframe") or time.monotonic() - sample["captured_at"] >= 2:
                            await asyncio.to_thread(preview.acknowledge_frame, self.sequence)
                            await asyncio.sleep(0)
                            continue
                        self.waiting_keyframe = False
                    if self.epoch is None:
                        self.epoch = sample["captured_at"]
                    frame = Packet(sample["h264"])
                    self.keyframes += bool(sample.get("keyframe"))
                    await asyncio.to_thread(preview.acknowledge_frame, self.sequence)
                    frame.pts = round((sample["captured_at"] - self.epoch) * 90000)
                    frame.time_base = Fraction(1, 90000)
                    return frame
                await asyncio.sleep(0.001)
            raise MediaStreamError

    return PreviewTrack()


class PreviewStream:
    """Own signaling, a single viewer and cleanup, independently of the scene lifetime."""

    def __init__(self, preview: SimulationPreview | ResidentPreview | None = None) -> None:
        self.preview = preview or ResidentPreview()
        self._lock = asyncio.Lock()
        self._peer: Any = None
        self._track: Any = None
        self._session: str | None = None
        self._session_worker: str | None = None
        self._manual_cancel: threading.Event | None = None
        self._watchdog: asyncio.Task | None = None
        self._last_seen = 0.0
        self._offered_at = 0.0

    def status(self) -> dict[str, Any]:
        status = {**self.preview.status(), "connection": self._peer.connectionState if self._peer else "closed"}
        if self._track is not None:
            status["media"] = {"source_epoch": self._track.epoch, "keyframes": self._track.keyframes}
        return status

    async def start(self, options: dict | None = None) -> dict[str, Any]:
        async with self._lock:
            configured = await self._configure(options) if options is not None else {}
            if configured.get("worker_restarted"):
                return configured
            return await asyncio.to_thread(self.preview.start)

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            await self._retire_peer()
            return await asyncio.to_thread(self.preview.stop)

    async def close(self) -> None:
        """GUI shutdown releases this viewer and client lease; the resident world remains."""
        async with self._lock:
            try:
                await self._close_peer()
            finally:
                await asyncio.to_thread(self.preview.close)

    async def reset_scene(self) -> dict:
        async with self._lock:
            try:
                return await asyncio.to_thread(self.preview.reset_scene)
            except (ValueError, RuntimeError, TimeoutError) as exc:
                raise StreamError(str(exc), 409) from exc

    async def configure(self, options: dict) -> dict[str, Any]:
        """Hot configuration keeps the peer. A replaced encoder needs a new offer."""
        async with self._lock:
            return await self._configure(options)

    async def _configure(self, options: dict) -> dict[str, Any]:
        try:
            width, height = map(int, options["resolution"].split("x"))
            result = await asyncio.to_thread(
                self.preview.configure,
                width=width,
                height=height,
                fps=options["fps"],
                scene_id=options.get("scene_id", "demo"),
                backend=options.get("backend", "genesis"),
                robot_mode=options.get("robot_mode", "inspection"),
                robot_id=options.get("robot_id", ""),
                render_quality=options.get("render_quality", "reference"),
                camera_name=options.get("camera_name", "observer"),
            )
        except (ValueError, RuntimeError, TimeoutError) as exc:
            raise StreamError(str(exc), 409) from exc
        if result.get("worker_restarted") and self._peer is not None:
            await self._retire_peer()
        return result

    async def _retire_peer(self) -> None:
        try:
            await self._close_peer()
        except Exception:
            # The session has been revoked. Report media errors independently of the backend operation.
            logger.warning("Failed to clean up the revoked video session", exc_info=True)

    async def offer(self, sdp: str) -> dict[str, str]:
        """Answer a browser receive-only offer; release failed negotiations immediately."""
        async with self._lock:
            status = await asyncio.to_thread(self.preview.status)
            if status["state"] != "ready":
                raise StreamError("请先启动 Genesis，等待后台就绪。")
            if self._peer is not None:
                if self._session_worker == status["worker_id"]:
                    raise StreamError("已有视频连接，请先断开原窗口；关闭窗口后最多等待 20 秒。")
                await self._retire_peer()
            from aiortc import RTCConfiguration, RTCPeerConnection, RTCRtpSender, RTCSessionDescription

            peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            session = uuid.uuid4().hex
            self._peer, self._session, self._session_worker = peer, session, status["worker_id"]
            self._last_seen = self._offered_at = time.monotonic()
            succeeded = False

            @peer.on("connectionstatechange")
            async def state_changed() -> None:
                if peer.connectionState in {"failed", "closed", "disconnected"}:
                    await self.disconnect(session)

            try:
                async with asyncio.timeout(12):
                    from aiortc.sdp import SessionDescription

                    remote = SessionDescription.parse(sdp)
                    if sum(m.kind == "video" for m in remote.media) != 1:
                        raise StreamError("连接请求必须包含一个视频通道。", 400)
                    codecs = [c for c in RTCRtpSender.getCapabilities("video").codecs if c.mimeType == "video/H264"]
                    peer.addTransceiver("video", direction="sendonly").setCodecPreferences(codecs)
                    # Preferences must precede remote negotiation; applying them after
                    # setRemoteDescription leaves VP8 selected in aiortc 1.15.
                    await peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
                    self._track = make_video_track(self.preview)
                    sender = peer.addTrack(self._track)
                    # aiortc 1.15's pre-encoded Packet path ignores its keyframe flag.
                    # No public PLI/FIR callback exists in the pinned version; bridge
                    # this sender only. The real CPU WebRTC test exercises RTCP PLI.
                    # pylint: disable=protected-access
                    sender._send_keyframe = self._track.request_keyframe  # type: ignore[method-assign]  # noqa: SLF001
                    # pylint: enable=protected-access
                    answer = SessionDescription.parse((await peer.createAnswer()).sdp)
                    for media in answer.media:
                        for codec in media.rtp.codecs:
                            if codec.mimeType == "video/H264":
                                if codec.parameters.get("level-asymmetry-allowed") != "1":
                                    raise StreamError("客户端必须支持 H264 level-asymmetry。", 400)
                                # Baseline level 5.1 covers 1080p120. Do not advertise
                                # aiortc's software default (3.1) for the NVENC stream.
                                profile = str(codec.parameters["profile-level-id"])
                                codec.parameters["profile-level-id"] = profile[:4] + "33"
                    await peer.setLocalDescription(RTCSessionDescription(sdp=str(answer), type="answer"))
                await asyncio.to_thread(self.preview.set_streaming, True)
                current = await asyncio.to_thread(self.preview.status)
                if current.get("worker_id") != status["worker_id"]:
                    raise StreamError("仿真后台已切换，请重新协商视频。")
                self._watchdog = asyncio.create_task(self._watch(session, status["worker_id"]))
                succeeded = True
                return {
                    "sdp": peer.localDescription.sdp,
                    "type": "answer",
                    "session_id": session,
                    "worker_id": status["worker_id"],
                }
            except StreamError:
                raise
            except Exception as exc:
                logger.warning("Genesis WebRTC negotiation failed: %s", exc)
                raise StreamError("视频协商失败，请重新连接。", 400) from exc
            finally:
                if not succeeded:
                    await self._retire_peer()

    def heartbeat(self, session: str) -> None:
        self._require_session(session)
        self._last_seen = time.monotonic()

    async def camera(self, session: str, action: str, **values: float) -> dict:
        async with self._lock:
            self._require_session(session)
            if self._peer.connectionState != "connected":
                raise StreamError("视频连接尚未建立。")
            try:
                return await asyncio.to_thread(self.preview.camera_command, action, **values)
            except (ValueError, RuntimeError, TimeoutError) as exc:
                raise StreamError(str(exc), 400) from exc

    async def select(self, session: str, **values) -> dict:
        async with self._lock:
            self._require_session(session)
            if self._peer.connectionState != "connected":
                raise StreamError("视频连接尚未建立。")
            try:
                return await asyncio.to_thread(self.preview.select, **values)
            except (ValueError, RuntimeError, TimeoutError) as exc:
                raise StreamError(str(exc), 400) from exc

    async def base_command(self, session: str, **values) -> dict:
        async with self._lock:
            self._require_session(session)
            if self._peer.connectionState != "connected":
                raise StreamError("视频连接尚未建立。")
            if self._manual_cancel is not None and all(values.get(axis) == 0 for axis in ("vx", "vy", "wz")):
                self._manual_cancel.set()
            try:
                return await asyncio.to_thread(partial(self.preview.base_command, **values))
            except (ValueError, RuntimeError, TimeoutError) as exc:
                raise StreamError(str(exc), 400) from exc

    async def policy_action(
        self, session: str, kind: str, params: dict, scene_instance_id: str, config_revision: int
    ) -> dict:
        from ..mujoco.policy_actions import validate_action

        try:
            params = validate_action(kind, params)
        except ValueError as exc:
            raise StreamError(str(exc), 400) from exc
        async with self._lock:
            self._require_session(session)
            if self._peer.connectionState != "connected" or self._manual_cancel is not None:
                raise StreamError("请连接视频并等待当前动作完成。")
            event = self._manual_cancel = threading.Event()

        def run():
            if event.is_set():
                raise RuntimeError("动作已取消。")
            owner = self.preview.acquire_motion()
            try:
                state = self.preview.motion_state(owner)
                if (state.get("scene", {}).get("instance_id"), state.get("config_revision")) != (
                    scene_instance_id,
                    config_revision,
                ):
                    raise ValueError("场景已切换，请等待新画面后操作。")
                return self.preview.policy_action(owner, kind, cancelled=event, **params)
            finally:
                self.preview.release_motion(owner)

        worker = asyncio.create_task(asyncio.to_thread(run))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            event.set()
            await asyncio.gather(worker, return_exceptions=True)
            raise
        except (ValueError, RuntimeError, TimeoutError) as exc:
            raise StreamError(str(exc), 409) from exc
        finally:
            event.set()
            if self._manual_cancel is event:
                self._manual_cancel = None

    def _require_session(self, session: str) -> None:
        if session != self._session or self._peer is None:
            raise StreamError("视频会话已结束，请重新连接。")

    async def disconnect(self, session: str) -> None:
        """An old page's late disconnect must never close its replacement connection."""
        async with self._lock:
            if session == self._session:
                await self._retire_peer()

    async def _watch(self, session: str, worker_id: str) -> None:
        while session == self._session:
            await asyncio.sleep(2)
            status = await asyncio.to_thread(self.preview.status)
            viewer_expired = time.monotonic() - self._last_seen > 20 or (
                self._peer is not None
                and self._peer.connectionState != "connected"
                and time.monotonic() - self._offered_at > 15
            )
            preview_stale = (
                status.get("worker_id") != worker_id
                or status["state"] not in {"ready", "reconfiguring", "resetting"}
                or (status["state"] == "ready" and status.get("frame_age_ms", 0) > 10000)
                or status.get("switch_elapsed_s", 0) > 180
            )
            if viewer_expired or preview_stale:
                logger.info("Closing stale Genesis viewer")
                await self.disconnect(session)
                return

    async def _close_peer(self) -> None:
        if self._manual_cancel is not None:
            self._manual_cancel.set()
        peer, track, watcher = self._peer, self._track, self._watchdog
        self._peer = self._track = self._watchdog = self._session = self._session_worker = None
        async with contextlib.AsyncExitStack() as cleanup:
            # Attempt every release even when an earlier resident or media call fails.
            if peer is not None:
                cleanup.push_async_callback(peer.close)
            if track is not None:
                cleanup.callback(track.stop)
            cleanup.push_async_callback(asyncio.to_thread, self.preview.set_streaming, False)
            if watcher is not None and watcher is not asyncio.current_task():
                watcher.cancel()
                await asyncio.wait({watcher})
                if not watcher.cancelled():
                    watcher.result()

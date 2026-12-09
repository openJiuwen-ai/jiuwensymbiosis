"""Local HTTP controls and browser resources without Genesis or a GPU."""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from jiuwensymbiosis.simulators.common.camera import OrbitCamera
from jiuwensymbiosis.simulators.common.stream import PreviewStream
from jiuwensymbiosis.simulators.common.web.routes import install_simulation_routes


class CpuPreview:
    def __init__(self):
        self.state = "stopped"
        self.streaming = False
        self.camera = OrbitCamera()
        self.sequence = 0
        self.starts = self.stops = 0
        self.encoder = None
        self.keyframe_requests = 0
        self.last_frame = 0
        self.configuration = {}

    def configure(self, **values):
        self.configuration = values
        return self.status()

    def status(self):
        return {"state": self.state}

    def start(self):
        self.starts += 1
        self.state = "ready"
        return self.status()

    def stop(self):
        self.stops += 1
        self.state = "stopped"
        return self.status()

    def close(self):
        self.detached = True

    def reset_scene(self):
        self.resets = getattr(self, "resets", 0) + 1
        return {"state": "ready", "reset_result": {"complete": True}}

    def set_streaming(self, enabled):
        if enabled:
            self.encoder = None
        self.streaming = enabled

    def camera_command(self, action, **values):
        self.camera = self.camera.command(action, **values)
        return {"accepted_revision": self.camera.revision}

    def acknowledge_frame(self, sequence):
        pass

    def request_keyframe(self):
        self.keyframe_requests += 1

    def latest_frame(self):
        from fractions import Fraction

        import av
        import numpy as np

        if time.monotonic() - self.last_frame < 1 / 60:
            return None
        self.last_frame = time.monotonic()

        if self.encoder is None:
            self.encoder = av.CodecContext.create("libx264", "w")
            self.encoder.width = self.encoder.height = 64
            self.encoder.pix_fmt = "yuv420p"
            self.encoder.time_base = Fraction(1, 60)
            self.encoder.options = {"tune": "zerolatency", "crf": "20"}
        self.sequence += 1
        frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), self.sequence % 255, dtype=np.uint8), format="rgb24")
        frame.pts = self.sequence
        return {
            "h264": b"".join(bytes(p) for p in self.encoder.encode(frame)),
            "sequence": self.sequence,
            "captured_at": time.monotonic(),
        }


@pytest.fixture
def client():
    app = FastAPI()
    backend = CpuPreview()
    service = install_simulation_routes(app, PreviewStream(backend))
    with TestClient(app, base_url="http://127.0.0.1:8770", client=("127.0.0.1", 12345)) as client:
        yield client, backend, service


def headers(action):
    return {"Origin": "http://127.0.0.1:8770", "X-Genesis-Action": action}


@pytest.mark.parametrize("action", ["start", "configure"])
def test_configure_denial_is_a_conflict_on_either_route(client, action, monkeypatch):
    http, backend, _ = client

    def busy(**_values):
        raise RuntimeError("motion owner active")

    monkeypatch.setattr(backend, "configure", busy)
    response = http.post(
        f"/simulation/backend/{action}",
        json={},
        headers={"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": action},
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "motion owner active"
    assert backend.starts == 0


@pytest.mark.parametrize("failed_resource", ["track", "peer"])
def test_configure_returns_committed_restart_on_media_cleanup_error(client, monkeypatch, failed_resource):
    from unittest.mock import AsyncMock, Mock

    http, backend, service = client
    result = {"state": "starting", "worker_restarted": True}
    monkeypatch.setattr(backend, "configure", Mock(return_value=result))
    track = service._track = Mock()
    peer = service._peer = AsyncMock()
    service._session = "old-session"
    cleanup = track.stop if failed_resource == "track" else peer.close
    cleanup.side_effect = LookupError("old media resource already removed")

    response = http.post(
        "/simulation/backend/configure",
        headers={"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": "configure"},
        json={"backend": "mujoco"},
    )
    assert response.status_code == 200
    assert response.json() == result
    assert service.status()["connection"] == "closed"
    track.stop.assert_called_once_with()
    peer.close.assert_awaited_once_with()


def test_canonical_routes_accept_the_player_header_and_preserve_engine(client):
    http, backend, _ = client
    response = http.post(
        "/simulation/backend/start",
        headers={"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": "start"},
        json={"backend": "mujoco"},
    )
    assert response.status_code == 200
    assert backend.configuration["backend"] == "mujoco"
    source = http.get("/simulation/assets/viewer.js").text
    assert "'X-Simulation-Action': action" in source
    assert http.get("/simulation/backend").json() == http.get("/genesis/backend").json()


def test_library_routes_use_independent_index_and_accept_asset_ids(client, tmp_path, monkeypatch):
    import yaml

    from jiuwensymbiosis.simulators.assets import build_index, load_config
    from jiuwensymbiosis.simulators.assets import index as asset_index
    from jiuwensymbiosis.simulators.common.web import routes

    monkeypatch.setattr(routes.sys, "platform", "linux")

    http, backend, _ = client
    source = tmp_path / "assets/background/room/one/background.usda"
    source.parent.mkdir(parents=True)
    source.touch()
    config = tmp_path / "library.yaml"
    config.write_text(
        yaml.safe_dump(
            {"index": "index.sqlite", "roots": [{"id": "geniesim", "scanner": "geniesim", "path": "assets"}]}
        )
    )
    monkeypatch.setattr(asset_index, "DEFAULT_INDEX_PATH", tmp_path / "index.sqlite")
    assert http.get("/genesis/library").status_code == 409
    build_index(load_config(config))
    config.unlink()
    response = http.get("/genesis/library", params={"query": "room/one", "limit": 1})
    assert response.status_code == 200
    assert response.json()["total"] == 1
    identifier = response.json()["items"][0]["id"]
    assert http.get("/genesis/scenes").json()[1]["id"] == identifier
    response = http.post("/genesis/backend/start", headers=headers("start"), json={"scene_id": identifier})
    assert response.status_code == 200
    assert backend.configuration["scene_id"] == identifier
    assert http.get("/genesis/library?limit=1001").status_code == 422


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_scene_selector_keeps_native_robots_and_hides_unsupported_mac_assets(client, monkeypatch, platform):
    from jiuwensymbiosis.simulators.common.web import routes

    entries = [{"id": "demo"}] + [
        {"id": mode, "preview_mode": mode} for mode in ("urdf", "static_usd", "jumper", "microduck")
    ]
    monkeypatch.setattr(routes, "scene_catalog", lambda: entries)
    monkeypatch.setattr(routes.sys, "platform", platform)
    expected = ["demo", "jumper", "microduck"] if platform == "darwin" else [entry["id"] for entry in entries]
    assert [entry["id"] for entry in client[0].get("/genesis/scenes").json()] == expected


@pytest.mark.parametrize(
    "path,action,body",
    [
        ("backend/start", "start", {}),
        ("backend/stop", "stop", {}),
        ("backend/configure", "configure", {"fps": 30}),
        ("offer", "offer", {"type": "offer", "sdp": "v=0"}),
        ("camera", "camera", {"session_id": "a" * 32, "action": "reset"}),
        ("disconnect", "disconnect", {"session_id": "a" * 32}),
        ("heartbeat", "heartbeat", {"session_id": "a" * 32}),
        (
            "selection",
            "selection",
            {
                "session_id": "a" * 32,
                "action": "pick",
                "u": 0.5,
                "v": 0.5,
                "scene_instance_id": "b" * 32,
                "config_revision": 0,
                "camera_revision": 0,
            },
        ),
    ],
)
@pytest.mark.parametrize("origin", [None, "http://evil.example", "https://127.0.0.1:8770"])
def test_cross_origin_actions_are_rejected_before_side_effects(client, path, action, body, origin):
    http, backend, _ = client
    request_headers = headers(action)
    if origin is None:
        request_headers.pop("Origin")
    else:
        request_headers["Origin"] = origin
    assert http.post(f"/genesis/{path}", headers=request_headers, json=body).status_code == 403
    assert backend.starts == backend.stops == 0


@pytest.mark.parametrize("host,peer", [("127.0.0.1", "192.168.1.5"), ("evil.example", "127.0.0.1")])
def test_rebinding_or_remote_peer_cannot_start(host, peer):
    app = FastAPI()
    backend = CpuPreview()
    install_simulation_routes(app, PreviewStream(backend))
    http = TestClient(app, base_url=f"http://{host}", client=(peer, 12345))
    assert (
        http.post(
            "/genesis/backend/start", headers={"Origin": f"http://{host}", "X-Genesis-Action": "start"}
        ).status_code
        == 403
    )
    assert backend.starts == 0


def test_assets_status_and_local_lifecycle(client):
    http, backend, _ = client
    assert http.get("/genesis/backend").json()["state"] == "stopped"
    response = http.get("/genesis/viewer")
    assert response.status_code == 200
    assert "frame-ancestors 'self'" in response.headers["content-security-policy"]
    assert http.get("/genesis/assets/viewer.js").status_code == 200
    assert http.get("/genesis/assets/../../pyproject.toml").status_code == 404
    assert http.post("/genesis/backend/start", headers=headers("start")).json()["state"] == "ready"
    assert http.post("/genesis/backend/stop", headers=headers("stop")).json()["state"] == "stopped"
    assert backend.starts == backend.stops == 1


@pytest.mark.parametrize("value", [1.01, -1.01, "NaN", True])
@pytest.mark.parametrize("field", ["dx", "forward", "strafe", "lift"])
def test_invalid_camera_commands_are_rejected(client, value, field):
    http, _, _ = client
    assert (
        http.post(
            "/genesis/camera", headers=headers("camera"), json={"session_id": "a" * 32, "action": "fly", field: value}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "field,value",
    [("u", -0.01), ("v", 1.01), ("u", True), ("v", "NaN"), ("camera_revision", True), ("scene_instance_id", "bad")],
)
def test_selection_rejects_invalid_pixel_and_view_identity(client, field, value):
    http, _, _ = client
    body = {
        "session_id": "a" * 32,
        "action": "pick",
        "u": 0.5,
        "v": 0.5,
        "scene_instance_id": "b" * 32,
        "config_revision": 0,
        "camera_revision": 0,
        field: value,
    }
    assert http.post("/genesis/selection", headers=headers("selection"), json=body).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"resolution": "7680x4320"},
        {"fps": 120},
        {"fps": 1000},
        {"fps": True},
        {"spp": 1},
        {"render_quality": "balanced"},
        {"render_quality": "high"},
        {"render_quality": "fast"},
    ],
)
def test_start_rejects_unsupported_quality(client, body):
    http, backend, _ = client
    assert http.post("/genesis/backend/start", headers=headers("start"), json=body).status_code == 422
    assert backend.starts == 0


def test_running_configuration_route_preserves_backend(client):
    http, backend, _ = client
    http.post("/genesis/backend/start", headers=headers("start"))
    response = http.post(
        "/genesis/backend/configure", headers=headers("configure"), json={"resolution": "1920x1080", "fps": 30}
    )
    assert response.status_code == 200
    assert backend.configuration == {
        "backend": "genesis",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "scene_id": "demo",
        "robot_mode": "inspection",
        "robot_id": "",
        "render_quality": "reference",
        "camera_name": "observer",
    }
    assert backend.starts == 1 and backend.stops == 0

    assert http.post("/genesis/backend/configure", headers=headers("configure"), json={"fps": 120}).status_code == 422


def test_base_route_requires_local_origin_live_session_and_finite_values(client):
    from types import SimpleNamespace

    http, backend, service = client
    body = {"session_id": "a" * 32, "scene_instance_id": "b" * 32, "config_revision": 0, "vx": 0.15}
    assert http.post("/genesis/base", json=body).status_code == 403
    assert http.post("/genesis/base", headers=headers("base"), json=body).status_code == 409
    calls = []
    backend.base_command = lambda **kw: calls.append(kw) or {"queued_id": "c" * 32}
    service._session = body["session_id"]
    service._peer = SimpleNamespace(connectionState="connected")
    try:
        for invalid in (True, "nan", None):
            assert http.post("/genesis/base", headers=headers("base"), json={**body, "vx": invalid}).status_code == 422
        assert calls == []
        response = http.post("/genesis/base", headers=headers("base"), json=body)
        assert response.status_code == 200
        assert calls == [{"vx": 0.15, "vy": 0, "wz": 0, "scene_instance_id": "b" * 32, "config_revision": 0}]
        response = http.post("/genesis/base", headers=headers("base"), json={**body, "vx": 0.4, "wz": 1.5})
        assert response.status_code == 200
        assert calls[-1]["vx"] == 0.4 and calls[-1]["wz"] == 1.5
        service._peer.connectionState = "disconnected"
        assert http.post("/genesis/base", headers=headers("base"), json=body).status_code == 409
    finally:
        service._peer = service._session = None


def test_policy_route_validates_params_and_holds_the_scene_lease(client):
    from types import SimpleNamespace
    from unittest.mock import Mock

    http, backend, service = client
    scene = "b" * 32
    body = {
        "session_id": "a" * 32,
        "scene_instance_id": scene,
        "config_revision": 3,
        "kind": "roulade",
        "params": {"repetitions": 2},
    }
    headers = {"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": "policy"}
    backend.acquire_motion = Mock(return_value="owner")
    backend.release_motion = Mock()
    backend.motion_state = Mock(return_value={"scene": {"instance_id": scene}, "config_revision": 3})
    backend.policy_action = Mock(return_value={"ok": True, "settled": True})
    assert http.post("/simulation/policy", json=body).status_code == 403
    assert http.post("/simulation/policy", headers=headers, json=body).status_code == 409
    service._session = body["session_id"]
    service._peer = SimpleNamespace(connectionState="connected")
    try:
        for params in ({"repetitions": 0}, {"repetitions": True}, {"repetitions": 2.4}, {"other": 2}):
            assert http.post("/simulation/policy", headers=headers, json={**body, "params": params}).status_code == 400
        backend.acquire_motion.assert_not_called()
        assert http.post("/simulation/policy", headers=headers, json={**body, "config_revision": 2}).status_code == 409
        backend.policy_action.assert_not_called()
        backend.release_motion.assert_called_once_with("owner")
        response = http.post("/simulation/policy", headers=headers, json=body)
        assert response.json() == {"ok": True, "settled": True}
        assert backend.policy_action.call_args.args == ("owner", "roulade")
        assert backend.policy_action.call_args.kwargs["repetitions"] == 2
        assert backend.release_motion.call_count == 2
    finally:
        service._peer = service._session = None


@pytest.mark.parametrize("quality", ["reference"])
def test_indoor_background_and_robot_ids_reach_backend_together(client, quality):
    http, backend, _ = client
    room = "library://geniesim/background/home/home_0/background"
    robot = "library://spiritai/moz1/moz1_omni_gripper_double_narrow"
    response = http.post(
        "/genesis/backend/start",
        headers=headers("start"),
        json={"scene_id": room, "robot_id": robot, "robot_mode": "moz1_wheels", "render_quality": quality},
    )
    assert response.status_code == 200
    assert backend.configuration["scene_id"] == room
    assert backend.configuration["robot_id"] == robot
    assert backend.configuration["render_quality"] == quality
    assert backend.configuration["robot_mode"] == "moz1_wheels"
    assert (
        http.post(
            "/genesis/backend/configure", headers=headers("configure"), json={"robot_id": "/tmp/robot.urdf"}
        ).status_code
        == 422
    )


@pytest.mark.parametrize("name", ["viewer.js", "viewer.css", "workbench.css", "metrics.mjs", "navigation.mjs"])
def test_local_assets_revalidate_including_not_modified_responses(client, name):
    http, _, _ = client
    url = f"/genesis/assets/{name}"
    response = http.get(url)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    cached = http.get(url, headers={"If-None-Match": response.headers["etag"]})
    assert cached.status_code == 304
    assert cached.headers["cache-control"] == "no-cache"


def test_viewer_entrypoints_use_current_content_fingerprints(client):
    from hashlib import sha256

    from jiuwensymbiosis.simulators.common.web.routes import _ASSETS

    http, _, _ = client
    response = http.get("/genesis/viewer")
    assert response.headers["cache-control"] == "no-store"
    for name in ("viewer.js", "viewer.css"):
        version = sha256((_ASSETS / name).read_bytes()).hexdigest()[:16]
        assert f'/simulation/assets/{name}?v={version}"' in response.text


def test_named_camera_capture_returns_pixels_and_calibration_without_video(client, monkeypatch):
    import json

    http, backend, _ = client

    def capture(name):
        assert name == "head_cam"
        return {
            "jpeg": b"pixels",
            "camera_name": name,
            "step": 42,
            "camera": {"K": [[400, 0, 320], [0, 400, 240], [0, 0, 1]]},
        }

    monkeypatch.setattr(backend, "capture_image", capture, raising=False)
    body = {"camera_name": "head_cam"}
    assert http.post("/genesis/capture", json=body).status_code == 403
    response = http.post("/genesis/capture", headers=headers("capture"), json=body)
    assert response.status_code == 200 and response.content == b"pixels"
    assert json.loads(response.headers["X-Genesis-Camera"])["step"] == 42
    assert response.headers["Cache-Control"] == "no-store"
    assert http.post("/genesis/capture", headers=headers("capture"), json={"camera_name": "../bad"}).status_code == 422


def test_reset_endpoint_requires_local_action_header(client):
    http, preview, _ = client
    assert http.post("/genesis/backend/reset").status_code == 403
    response = http.post("/genesis/backend/reset", headers=headers("reset"))
    assert response.status_code == 200 and response.json()["reset_result"]["complete"]
    assert preview.resets == 1


@pytest.mark.parametrize("action", ["start", "configure", "stop"])
def test_backend_timeout_returns_recoverable_error(client, monkeypatch, action):
    http, backend, _ = client

    def timeout(**kwargs):
        raise TimeoutError("backend unavailable")

    monkeypatch.setattr(backend, action, timeout)
    response = http.post(f"/genesis/backend/{action}", headers=headers(action), json={})
    assert response.status_code == 409
    assert response.json()["detail"] == "backend unavailable"


@pytest.mark.parametrize("failed_resource", ["streaming", "track", "peer"])
def test_stop_releases_backend_after_media_cleanup_error(client, monkeypatch, failed_resource):
    from unittest.mock import AsyncMock, Mock

    http, backend, service = client
    backend.start()
    streaming = Mock()
    monkeypatch.setattr(backend, "set_streaming", streaming)
    track = service._track = Mock()
    peer = service._peer = AsyncMock()
    cleanup = {"streaming": streaming, "track": track.stop, "peer": peer.close}
    cleanup[failed_resource].side_effect = LookupError("media resource gone")
    response = http.post(
        "/simulation/backend/stop", headers={"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": "stop"}
    )
    assert response.status_code == 200
    assert response.json() == {"state": "stopped"} and backend.stops == 1
    streaming.assert_called_once_with(False)
    track.stop.assert_called_once_with()
    peer.close.assert_awaited_once_with()


def test_backend_stop_failure_survives_media_cleanup_error(client, monkeypatch):
    from unittest.mock import Mock

    http, backend, service = client
    service._track = Mock()
    service._track.stop.side_effect = LookupError("track gone")
    monkeypatch.setattr(backend, "stop", Mock(side_effect=RuntimeError("worker still running")))
    response = http.post(
        "/simulation/backend/stop", headers={"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": "stop"}
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "worker still running"


def test_disconnect_acknowledges_revoked_session_after_media_cleanup_error(client):
    from unittest.mock import AsyncMock

    http, backend, service = client
    backend.start()
    session = service._session = "a" * 32
    peer = service._peer = AsyncMock()
    peer.close.side_effect = OSError("peer already gone")
    response = http.post(
        "/simulation/disconnect",
        headers={"Origin": "http://127.0.0.1:8770", "X-Simulation-Action": "disconnect"},
        json={"session_id": session},
    )
    assert response.status_code == 200
    assert response.json() == {"disconnected": True}
    assert service.status()["connection"] == "closed"
    assert backend.state == "ready" and backend.stops == 0
    peer.close.assert_awaited_once_with()

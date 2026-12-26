"""Exercise transport ownership with synthetic paths, no drivers or network calls."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.adapters.so101.session import build_so101_session
from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.instruments import InstrumentConfig
from jiuwensymbiosis.instruments.direct.providers import MappedAdapterProvider
from jiuwensymbiosis.instruments.execution.executor import InstrumentExecutor
from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
from jiuwensymbiosis.instruments.session import resource_keys
from jiuwensymbiosis.runtime.resources import ResourceBusyError, ResourceManager
from tests.unit_tests.instruments.direct.test_contracts_mapping import config


def deployment(endpoint, identity="fixture", transport="serial_line"):
    installation = config(str(endpoint), transport=transport)
    installation["devices"][0]["physical_device_id"] = identity
    return {"instrument": {"access": "direct", "installation": installation}}


def keys(*args, **kwargs):
    return resource_keys(InstrumentConfig.from_dict(deployment(*args, **kwargs)))


def test_so101_and_instrument_share_canonical_port_in_both_directions(tmp_path):
    target = tmp_path / "port"
    target.touch()
    alias = tmp_path / "alias"
    alias.symlink_to(target)
    robot = ResourceManager(tmp_path / "locks")
    instruments = InstrumentResources(tmp_path / "locks")
    robot_keys = build_so101_session.resource_keys(SimpleNamespace(port=str(target)))
    instrument_keys = keys(alias)
    assert robot_keys == (f"serial:{target}",)
    assert instrument_keys == ("physical:fixture", *robot_keys)
    lease = instruments.acquire(instrument_keys)
    try:
        with pytest.raises(ResourceBusyError):
            robot.acquire(robot_keys)
        with pytest.raises(ResourceBusyError):
            instruments.acquire(keys(target, "different-id"))
        with pytest.raises(ResourceBusyError):
            instruments.acquire(keys(tmp_path / "different-port"))
        assert {r["resource"] for r in robot.records()} == set(instrument_keys)
    finally:
        instruments.finish(lease, CleanupReport())
    robot_lease = robot.acquire(robot_keys)
    try:
        with pytest.raises(ResourceBusyError):
            instruments.acquire(instrument_keys)
        # The first lock (physical identity) must roll back if the port is busy.
        assert instruments.records() == []
        other = instruments.acquire(keys(tmp_path / "different-port"))
        instruments.finish(other, CleanupReport())
    finally:
        robot.finish(robot_lease, CleanupReport())


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("http://LOCALHOST.:8001", "https://[::1]:8001"),
        ("http://localhost", "http://127.0.0.1:80"),
        ("https://LAB.EXAMPLE.", "https://lab.example:443/"),
    ],
)
def test_gateway_aliases_serialize_but_different_port_is_available(tmp_path, first, second):
    owner = InstrumentResources(tmp_path)
    peer = InstrumentResources(tmp_path)
    lease = owner.acquire(keys(first, "one", "http_json"))
    try:
        with pytest.raises(ResourceBusyError):
            peer.acquire(keys(second, "two", "http_json"))
        other = peer.acquire(keys("http://localhost:8002", "two", "http_json"))
        peer.finish(other, CleanupReport())
    finally:
        owner.finish(lease, CleanupReport())
    retry = peer.acquire(keys(second, "two", "http_json"))
    peer.finish(retry, CleanupReport())


def test_duplicate_serial_ownership_rejected_but_shared_gateway_locked_once(tmp_path):
    for data in (deployment(tmp_path / "port"), deployment("http://localhost", "fixture", "http_json")):
        profiles = data["instrument"]["installation"]["devices"]
        other = deepcopy(profiles[0])
        other.update(device_id="other", physical_device_id="other")
        profiles.append(other)
        cfg = InstrumentConfig.from_dict(data)
        if "port" in other["connection"]:
            with pytest.raises(ValueError, match="same serial"):
                resource_keys(cfg)
        else:
            assert resource_keys(cfg) == ("physical:fixture", "physical:other", "tcp:loopback:80")


def test_changed_port_rejected_before_adapter_creation(tmp_path, monkeypatch):
    path = tmp_path / "deployment.json"
    port = tmp_path / "port"
    from jiuwensymbiosis.instruments.common.naming import tool_name

    data = deployment(port)
    read = tool_name("controller", "controller_read")
    data["instrument"]["permissions"] = {"local": [read]}
    path.write_text(json.dumps(data))
    monkeypatch.setattr(MappedAdapterProvider, "create_adapter", lambda *_: pytest.fail("unexpected connection"))
    with InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks") as executor:
        binding = executor.prepare_binding(path)
        port.symlink_to(tmp_path / "another-port")
        job = executor.submit_actions(binding.binding_id, "changed-port", [{"op": read}])
        final = executor.wait_for_job(job["job_id"], 2)
        assert final["result"]["error_type"] == "PermissionError"
        assert final["cleanup"]["released"] and executor.resources.records() == []


@pytest.mark.parametrize("identity", [" meter", "meter ", "   ", "meter\n"])
def test_invalid_physical_identity_rejected_before_connection(tmp_path, identity):
    with pytest.raises(ValueError):
        keys(tmp_path / "fake-port", identity)


def two_devices(tmp_path):
    from jiuwensymbiosis.instruments.common.naming import tool_name

    data = deployment(tmp_path / "A", "first")
    devices = data["instrument"]["installation"]["devices"]
    other = deepcopy(devices[0])
    other.update(device_id="second", physical_device_id="second")
    other["connection"]["port"] = str(tmp_path / "B")
    devices.append(other)
    names = [tool_name(d["device_id"], "controller_read") for d in devices]
    data["instrument"]["permissions"] = {"local": names}
    path = tmp_path / "devices.json"
    path.write_text(json.dumps(data))
    return path, names


def test_unused_device_independent_but_two_device_plan_atomic(tmp_path, monkeypatch):
    from tests.unit_tests.instruments.direct.test_session import Hardware

    path, names = two_devices(tmp_path)
    root = tmp_path / "locks"
    robot = ResourceManager(root)
    created = []

    def create(self, profile, registry):
        created.append(profile["device_id"])
        return Hardware()

    monkeypatch.setattr(MappedAdapterProvider, "create_adapter", create)
    with InstrumentExecutor(tmp_path, resource_directory=root) as executor:
        binding = executor.prepare_binding(path)
        lease = robot.acquire((f"serial:{tmp_path / 'B'}",))
        try:
            job = executor.submit_actions(binding.binding_id, "one", [{"op": names[0]}])
            assert executor.wait_for_job(job["job_id"], 3)["phase"] == "succeeded"
            assert created == ["controller"]
            with pytest.raises(ResourceBusyError):
                executor.submit_actions(binding.binding_id, "both", [{"op": name} for name in names])
            assert created == ["controller"]
            assert not executor.resources.records()
        finally:
            robot.finish(lease, CleanupReport())
        job = executor.submit_actions(binding.binding_id, "both", [{"op": name} for name in names])
        assert executor.wait_for_job(job["job_id"], 3)["phase"] == "succeeded"
        assert created == ["controller", "controller", "second"]


@pytest.mark.parametrize("stage", ["after_connect", "wrong_fd", "during_open", "replaced_inode"])
def test_serial_identity_change_never_writes(tmp_path, monkeypatch, stage):
    pytest.importorskip("serial")
    from unittest.mock import Mock

    from jiuwensymbiosis.instruments.direct.session import InstrumentSession

    path, names = two_devices(tmp_path)
    a, b = tmp_path / "A", tmp_path / "B"
    a.touch()
    b.touch()
    root = tmp_path / "locks"
    robot = ResourceManager(root)
    connect = InstrumentSession.connect

    def redirect():
        a.unlink()
        a.symlink_to(b)

    def switch(session):
        connect(session)
        if stage == "after_connect":
            redirect()
        if stage == "replaced_inode":
            a.rename(tmp_path / "old")
            a.touch()

    monkeypatch.setattr(InstrumentSession, "connect", switch)
    port = Mock()
    with a.open() as first, b.open() as second, InstrumentExecutor(tmp_path, resource_directory=root) as executor:

        def fake_open(*args, **kwargs):
            if stage == "during_open":
                import os

                redirect()
                if hasattr(os, "O_PATH"):
                    assert os.path.samefile(args[0], first.fileno())
            port.fileno.return_value = (second if stage == "wrong_fd" else first).fileno()
            return port

        opener = Mock(side_effect=fake_open)
        monkeypatch.setattr("serial.Serial", opener)
        binding = executor.prepare_binding(path)
        lease = robot.acquire((f"serial:{b}",))
        try:
            job = executor.submit_actions(binding.binding_id, "swap", [{"op": names[0]}])
            final = executor.wait_for_job(job["job_id"], 3)
            assert final["phase"] == "incomplete" and final["cleanup"]["released"]
            (record,) = executor.list_invocations(job["job_id"])
            assert record["status"] == "failed" and record["completion_evidence"]["dispatch_started"] is False
            if stage in {"after_connect", "replaced_inode"}:
                opener.assert_not_called()
            else:
                port.close.assert_called_once()
            port.write.assert_not_called()
            assert [r["operation_id"] for r in robot.records()] == [lease.operation_id]
        finally:
            robot.finish(lease, CleanupReport())


def test_robot_can_acquire_unused_endpoint_while_instrument_blocked(tmp_path, monkeypatch):
    from tests.unit_tests.instruments.direct.test_session import Hardware

    path, names = two_devices(tmp_path)
    root = tmp_path / "locks"
    robot = ResourceManager(root)
    hardware = Hardware()

    def lost_response(*args):
        raise TimeoutError("unknown device state")

    monkeypatch.setattr(hardware, "start", lost_response)
    monkeypatch.setattr(MappedAdapterProvider, "create_adapter", lambda *_: hardware)
    with InstrumentExecutor(tmp_path, resource_directory=root) as executor:
        binding = executor.prepare_binding(path)
        job = executor.submit_actions(binding.binding_id, "lost", [{"op": names[0]}])
        assert executor.wait_for_job(job["job_id"], 3)["phase"] == "blocked"
        assert {r["resource"] for r in robot.records()} == {"physical:first", f"serial:{tmp_path / 'A'}"}
        lease = robot.acquire((f"serial:{tmp_path / 'B'}",))
        try:
            (record,) = executor.list_invocations(job["job_id"])
            executor.reconcile_invocation(
                record["invocation_id"],
                status="failed",
                completion_evidence={"fixture_idle": True},
                cleanup_report=CleanupReport(),
            )
            assert [r["operation_id"] for r in robot.records()] == [lease.operation_id]
        finally:
            robot.finish(lease, CleanupReport())

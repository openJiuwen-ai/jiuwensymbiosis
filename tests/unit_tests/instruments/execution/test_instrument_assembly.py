"""Instrument execution against synthetic hardware."""

from __future__ import annotations

from jiuwensymbiosis.instruments.common.naming import tool_name
from tests.unit_tests.instruments.direct.test_contracts_mapping import config
from tests.unit_tests.instruments.direct.test_session import host as host


def deployment():
    installation = config()
    installation["devices"][0]["physical_device_id"] = "synthetic-meter-001"
    names = [tool_name("controller", name) for name in installation["devices"][0]["operation_ids"]]
    return {
        "instrument": {"access": "direct", "installation": installation, "permissions": {"local": names}},
    }, names


def test_unapproved_later_step_prevents_first_write(host):
    executor, binding, hardware, names, _ = host
    steps = [{"op": names[0], "params": {"level": 2}}, {"op": "not_allowed"}]
    job = executor.submit_actions(binding.binding_id, "denied-plan", steps)
    final = executor.wait_for_job(job["job_id"], 5)
    assert final["result"]["error_type"] == "PermissionError"
    assert not hardware.calls
    assert final["cleanup"]["released"]


def test_uncertain_first_step_blocks_follow_up_and_replay(host, monkeypatch):
    executor, binding, hardware, names, _ = host
    calls = []

    def no_reply(action, parameters):
        calls.append(action)
        raise TimeoutError("lost acknowledgement")

    monkeypatch.setattr(hardware, "start", no_reply)
    steps = [{"op": names[0], "params": {"level": 2}}, {"op": names[1]}]
    job = executor.submit_actions(binding.binding_id, "lost", steps)
    final = executor.wait_for_job(job["job_id"], 5)
    assert final["phase"] == "blocked"
    assert not final["cleanup"]["released"]
    assert executor.submit_actions(binding.binding_id, "lost", steps)["job_id"] == job["job_id"]
    assert len(calls) == 1


def test_examples_parse_without_connections():
    from pathlib import Path

    from jiuwensymbiosis.instruments.session import prepare_binding

    root = Path(__file__).resolve().parents[4]
    for access in ("direct", "mcp"):
        path = root / "configs" / "instruments" / f"{access}.example.yaml"
        assert prepare_binding(path).binding_id == prepare_binding(path).binding_id

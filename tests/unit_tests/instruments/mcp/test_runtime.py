"""MCP instrument sessions use the real InstrumentExecutor store and its admission."""

import json
from dataclasses import asdict, replace

import pytest

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.instruments.common.naming import tool_name
from jiuwensymbiosis.instruments.execution.executor import InstrumentExecutor
from jiuwensymbiosis.instruments.mcp.config import RemoteSemantics, RemoteToolPolicy
from tests.unit_tests.instruments.mcp.test_client import remote_config


def binding_for(runtime, cfg, tmp_path):
    data = asdict(cfg)
    data["headers_env"] = dict(data["headers_env"])
    path = tmp_path / "remote.json"
    path.write_text(json.dumps({"instrument": {"access": "mcp", **data}}))
    return runtime.prepare_binding(path)


@pytest.mark.parametrize("transport", ["stdio", "streamable_http"])
def test_remote_numeric_result_is_kept_with_protocol_scope(tmp_path, transport):
    with remote_config(tmp_path, transport) as (cfg, _):
        cfg = replace(cfg, tools=(*cfg.tools, RemoteToolPolicy("echo_temperature", read_only=True)))
        runtime = InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks")
        try:
            binding = binding_for(runtime, cfg, tmp_path)
            job = runtime.submit_actions(
                binding.binding_id,
                "read-task",
                [
                    {"op": tool_name(cfg.physical_device_id, "read_temperature"), "params": {}, "bind": "measurement"},
                    {
                        "op": tool_name(cfg.physical_device_id, "echo_temperature"),
                        "params": {"temperature_c": "measurement.structuredContent.temperature_c"},
                    },
                ],
            )
            final = runtime.wait_for_job(job["job_id"], 10)
            assert final["phase"] == "succeeded", final
            invocation, echoed = runtime.list_invocations(job["job_id"])
            assert echoed["result"]["structuredContent"] == {"temperature_c": 20}
            assert invocation["result"]["structuredContent"] == {"temperature_c": 20}
            assert invocation["scope"] == "response"
            assert invocation["device_binding"] == {
                "physical_device_id": cfg.physical_device_id,
                "authority": cfg.authority,
            }
            assert "physical" not in invocation["completion_evidence"]
            assert runtime.get_runtime_state()["busy"] is False
        finally:
            runtime.close()
            runtime.store.close()


def test_remote_handle_and_physical_evidence_are_owned_by_remote_server(tmp_path):
    with remote_config(tmp_path, "stdio", tool="start") as (cfg, counter):
        semantics = RemoteSemantics(
            request_key_parameter="request_key",
            handle_field="job_id",
            status_field="phase",
            query_tool="query",
            stop_tool="stop",
            completion_scope="physical",
            evidence_field="evidence",
            evidence_equals={"sensor_stopped": True},
        )
        cfg = replace(cfg, tools=(replace(cfg.tools[0], semantics=semantics),))
        runtime = InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks")
        try:
            binding = binding_for(runtime, cfg, tmp_path)
            steps = [
                {"op": tool_name(cfg.physical_device_id, "start"), "params": {}, "request_key": "stable-device-request"}
            ]
            job = runtime.submit_actions(binding.binding_id, "long-job", steps)
            final = runtime.wait_for_job(job["job_id"], 10)
            assert final["phase"] == "succeeded", final
            (invocation,) = runtime.list_invocations(job["job_id"])
            assert invocation["remote_handle"] == "remote-job-7"
            assert invocation["scope"] == "physical"
            assert invocation["completion_evidence"]["remote_evidence"] == {"sensor_stopped": True}
            assert json.loads(counter.read_text())["arguments"]["request_key"] == "stable-device-request"
            duplicate = runtime.submit_actions(binding.binding_id, "new-job", steps)
            final_duplicate = runtime.wait_for_job(duplicate["job_id"], 10)
            assert final_duplicate["phase"] == "succeeded", final_duplicate
            assert len(counter.read_text().splitlines()) == 1
            revised = replace(
                cfg,
                tools=(
                    replace(
                        cfg.tools[0], semantics=replace(semantics, completion_scope="response", evidence_field=None)
                    ),
                ),
            )
            revised_binding = binding_for(runtime, revised, tmp_path)
            changed = runtime.submit_actions(revised_binding.binding_id, "changed-contract", steps)
            assert runtime.wait_for_job(changed["job_id"], 10)["phase"] != "succeeded"
            assert len(counter.read_text().splitlines()) == 1
        finally:
            runtime.close()
            runtime.store.close()


def test_remote_timeout_persists_unknown_without_resending(tmp_path):
    with remote_config(tmp_path, "stdio", tool="write_timeout", timeout_s=2.0) as (cfg, counter):
        runtime = InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks")
        job = None
        try:
            binding = binding_for(runtime, cfg, tmp_path)
            steps = [
                {"op": tool_name(cfg.physical_device_id, "write_timeout"), "params": {}, "request_key": "same-write"}
            ]
            job = runtime.submit_actions(binding.binding_id, "uncertain", steps)
            final = runtime.wait_for_job(job["job_id"], 10)
            assert final["phase"] == "blocked", final
            (invocation,) = runtime.list_invocations(job["job_id"])
            assert invocation["status"] == "unknown"
            assert not final["cleanup"]["released"]
            assert len(counter.read_text().splitlines()) == 1
            duplicate = runtime.submit_actions(binding.binding_id, "uncertain", steps)
            assert duplicate["job_id"] == job["job_id"]
            assert len(counter.read_text().splitlines()) == 1
        finally:
            if job is not None:
                for invocation in runtime.list_invocations(job["job_id"]):
                    if invocation["status"] == "unknown":
                        # This test owns the software-only subprocess; disconnect
                        # terminated it. This is not a hardware reconciliation.
                        runtime.reconcile_invocation(
                            invocation["invocation_id"],
                            status="failed",
                            completion_evidence={"software_fixture_exited": True},
                            cleanup_report=CleanupReport(),
                        )
            runtime.close()
            runtime.store.close()


def test_remote_widened_input_schema_rejected_before_dispatch(tmp_path):
    with remote_config(tmp_path, "stdio", tool="start") as (cfg, counter):
        cfg = replace(cfg, tools=(replace(cfg.tools[0], input_schema_sha256="f" * 64),))
        runtime = InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks")
        try:
            binding = binding_for(runtime, cfg, tmp_path)
            submitted = runtime.submit_actions(
                binding.binding_id,
                "unreviewed-schema",
                [{"op": tool_name(cfg.physical_device_id, "start"), "params": {}}],
            )
            job = runtime.wait_for_job(submitted["job_id"], 10)
            assert job["phase"] != "succeeded"
            assert not counter.exists()
            assert runtime.list_invocations(job["job_id"]) == []
            assert job["cleanup"]["released"]
        finally:
            runtime.close()
            runtime.store.close()


def test_write_requires_review_and_remote_schemas_cannot_fetch_urls():
    from jiuwensymbiosis.instruments.mcp.session import _validate_remote_schema

    with pytest.raises(ValueError, match="deployer-reviewed"):
        RemoteToolPolicy("unreviewed_write")
    for schema in ({"$ref": "file:///etc/passwd"}, {"$id": "https://example.invalid/schema", "$ref": "#/$defs/value"}):
        with pytest.raises(ValueError, match="local definitions"):
            _validate_remote_schema(schema)


@pytest.mark.parametrize("evidence", [{"sensor_stopped": False}, {"sensor_stopped": 1}, {"other": True}, {}, None])
@pytest.mark.parametrize("is_error", [False, True])
def test_physical_completion_requires_exact_reviewed_evidence(evidence, is_error):
    from jiuwensymbiosis.instruments.mcp.config import InstrumentMCPConfig
    from jiuwensymbiosis.instruments.mcp.session import InstrumentMCPSession

    semantics = RemoteSemantics(
        completion_scope="physical", evidence_field="evidence", evidence_equals={"sensor_stopped": True}
    )
    policy = RemoteToolPolicy("read", read_only=True, semantics=semantics)
    config = InstrumentMCPConfig("serial42", "hostA", "streamable_http", (policy,), url="http://localhost:1/mcp")
    session = InstrumentMCPSession(config)
    raw = {"content": [], "isError": is_error, "structuredContent": {"phase": "succeeded", "evidence": evidence}}
    outcome = session._outcome(raw, policy, "owner-job")
    assert outcome.status == "unknown"
    assert outcome.scope == "response"
    assert outcome.remote_handle == "owner-job"
    assert outcome.result == raw


def test_physical_predicate_is_required_and_frozen():
    with pytest.raises(ValueError, match="evidence_equals"):
        RemoteSemantics(completion_scope="physical", evidence_field="evidence")
    source = {"sensor_stopped": True}
    semantics = RemoteSemantics(completion_scope="physical", evidence_field="evidence", evidence_equals=source)
    source["sensor_stopped"] = False
    assert semantics.evidence_equals == (("sensor_stopped", True),)


@pytest.mark.parametrize("transport", ["stdio", "streamable_http"])
@pytest.mark.parametrize(
    "phase,is_error,stopped,expected",
    [
        ("failed", False, False, "unknown"),
        ("cancelled", False, False, "unknown"),
        ("running", True, False, "unknown"),
        ("failed", True, False, "unknown"),
        ("succeeded", True, True, "unknown"),
        ("failed", False, True, "failed"),
        ("cancelled", False, True, "failed"),
        ("failed", True, True, "failed"),
    ],
)
def test_remote_failure_and_error_require_reviewed_physical_stop_evidence(
    tmp_path, transport, phase, is_error, stopped, expected
):
    with remote_config(tmp_path, transport, tool="terminal_result") as (cfg, counter):
        semantics = RemoteSemantics(
            handle_field="job_id",
            status_field="phase",
            query_tool="query",
            completion_scope="physical",
            evidence_field="evidence",
            evidence_equals={"sensor_stopped": True},
        )
        cfg = replace(cfg, tools=(replace(cfg.tools[0], semantics=semantics),))
        runtime = InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks")
        try:
            binding = binding_for(runtime, cfg, tmp_path)
            job = runtime.submit_actions(
                binding.binding_id,
                "remote-terminal",
                [
                    {
                        "op": tool_name(cfg.physical_device_id, "terminal_result"),
                        "params": {"phase": phase, "stopped": stopped, "is_error": is_error},
                    }
                ],
            )
            final = runtime.wait_for_job(job["job_id"], 10)
            (record,) = runtime.list_invocations(job["job_id"])
            assert record["status"] == expected, final
            assert record["remote_handle"] == "remote-job-7"
            assert record["result"]["isError"] is is_error
            assert record["result"]["structuredContent"]["evidence"] == {"sensor_stopped": stopped}
            assert final["cleanup"]["released"] is (expected == "failed")
            assert bool(runtime.resources.records()) is (expected == "unknown")
            assert len(counter.read_text().splitlines()) == 1
            if expected == "failed":
                assert record["scope"] == "physical"
                assert record["completion_evidence"]["remote_evidence"] == {"sensor_stopped": True}
            else:
                assert final["phase"] == "blocked"
        finally:
            for record in runtime.store.list_invocations():
                if record["status"] == "unknown":
                    runtime.reconcile_invocation(
                        record["invocation_id"],
                        status="failed",
                        completion_evidence={"owned_software_fixture_has_no_physical_work": True},
                        cleanup_report=CleanupReport(),
                    )
            runtime.close()
            runtime.store.close()


@pytest.mark.parametrize("transport", ["stdio", "streamable_http"])
@pytest.mark.parametrize("stage", ["dispatch", "query"])
def test_remote_output_schema_failure_keeps_full_result_and_handle_for_reconciliation(tmp_path, transport, stage):
    tool = "malformed_result" if stage == "dispatch" else "start"
    with remote_config(tmp_path, transport, tool=tool) as (cfg, counter):
        semantics = RemoteSemantics(
            request_key_parameter="request_key" if stage == "query" else None,
            handle_field="job_id",
            status_field="phase",
            query_tool="query_bad",
            completion_scope="physical",
            evidence_field="evidence",
            evidence_equals={"sensor_stopped": True},
        )
        cfg = replace(cfg, tools=(replace(cfg.tools[0], semantics=semantics),))
        runtime = InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks")
        try:
            binding = binding_for(runtime, cfg, tmp_path)
            job = runtime.submit_actions(
                binding.binding_id, "bad-output", [{"op": tool_name(cfg.physical_device_id, tool), "params": {}}]
            )
            final = runtime.wait_for_job(job["job_id"], 10)
            (record,) = runtime.list_invocations(job["job_id"])
            assert final["phase"] == "blocked", final
            assert not final["cleanup"]["released"] and runtime.resources.records()
            assert record["status"] == "unknown"
            assert record["remote_handle"] == "remote-job-7"
            raw = record["result"]
            assert raw["structuredContent"] == {
                "job_id": "remote-job-7",
                "phase": 123,
                "evidence": {"sensor_stopped": False},
            }
            assert [item["text"] for item in raw["content"]] == ["receipt", "details"]
            assert raw["_meta"] == {"remote_fact": "kept"} and raw["isError"] is False
            assert record["completion_evidence"]["output_schema_valid"] is False
            calls = [json.loads(line)["name"] for line in counter.read_text().splitlines()]
            assert calls == (["malformed_result"] if stage == "dispatch" else ["start", "query_bad"])
        finally:
            for record in runtime.store.list_invocations():
                if record["status"] == "unknown":
                    runtime.reconcile_invocation(
                        record["invocation_id"],
                        status="failed",
                        completion_evidence={"owned_software_fixture_has_no_physical_work": True},
                        cleanup_report=CleanupReport(),
                    )
            runtime.close()
            runtime.store.close()


@pytest.mark.parametrize(("expected", "received"), [("A", "B"), ("A", None), (1, True)])
def test_foreign_or_missing_job_cannot_prove_physical_completion(expected, received):
    from jiuwensymbiosis.instruments.mcp.config import InstrumentMCPConfig
    from jiuwensymbiosis.instruments.mcp.session import InstrumentMCPSession

    semantics = RemoteSemantics(
        handle_field="job_id",
        status_field="phase",
        query_tool="query",
        completion_scope="physical",
        evidence_field="evidence",
        evidence_equals={"stopped": True},
    )
    policy = RemoteToolPolicy("write", input_schema_sha256="a" * 64, semantics=semantics)
    session = InstrumentMCPSession(
        InstrumentMCPConfig("meter", "host", "streamable_http", (policy,), url="http://localhost:1/mcp")
    )
    raw = {"structuredContent": {"job_id": received, "phase": "succeeded", "evidence": {"stopped": True}}}
    outcome = session._outcome(raw, policy, expected)
    assert outcome.status == "unknown" and outcome.scope == "response"
    assert outcome.remote_handle == expected and type(outcome.remote_handle) is type(expected)
    assert outcome.result == raw and outcome.completion_evidence["handle_mismatch"]


def test_foreign_query_blocks_sequence_without_transferring_handle(tmp_path, monkeypatch):
    from jiuwensymbiosis.instruments.mcp.client import MCPConnection

    original = MCPConnection.call_tool
    calls = []

    def wrong_job(connection, name, *args, **kwargs):
        calls.append(name)
        result = original(connection, name, *args, **kwargs)
        if name == "query":
            result["structuredContent"].update(job_id="foreign-job", phase="succeeded")
        return result

    monkeypatch.setattr(MCPConnection, "call_tool", wrong_job)
    with remote_config(tmp_path, "stdio", tool="start") as (cfg, _):
        semantics = RemoteSemantics(
            request_key_parameter="request_key",
            handle_field="job_id",
            status_field="phase",
            query_tool="query",
            stop_tool="stop",
            completion_scope="physical",
            evidence_field="evidence",
            evidence_equals={"sensor_stopped": True},
        )
        cfg = replace(cfg, tools=(replace(cfg.tools[0], semantics=semantics),))
        with InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks") as executor:
            binding = binding_for(executor, cfg, tmp_path)
            step = {"op": tool_name(cfg.physical_device_id, "start"), "params": {}}
            job = executor.submit_actions(binding.binding_id, "foreign-response", [step, step])
            final = executor.wait_for_job(job["job_id"], 10)
            assert final["phase"] == "blocked" and not final["cleanup"]["released"]
            (record,) = executor.list_invocations(job["job_id"])
            assert record["status"] == "unknown" and record["remote_handle"] == "remote-job-7"
            assert record["result"]["structuredContent"]["job_id"] == "foreign-job"
            assert calls == ["start", "query"]
            executor.reconcile_invocation(
                record["invocation_id"],
                status="failed",
                completion_evidence={"fixture_exited": True},
                cleanup_report=CleanupReport(),
            )


@pytest.mark.parametrize(
    ("phase", "expected"),
    [("incomplete", "failed"), ("blocked", "unknown"), ("unknown", "unknown"), ("running", "pending")],
)
def test_exported_phase_cannot_poll_forever(phase, expected):
    from jiuwensymbiosis.instruments.mcp.config import InstrumentMCPConfig
    from jiuwensymbiosis.instruments.mcp.session import InstrumentMCPSession

    semantics = RemoteSemantics(handle_field="job_id", status_field="phase", query_tool="query")
    policy = RemoteToolPolicy("read", read_only=True, semantics=semantics)
    config = InstrumentMCPConfig("serial42", "hostA", "streamable_http", (policy,), url="http://localhost:1/mcp")
    raw = {"structuredContent": {"phase": phase, "job_id": "owned"}}
    outcome = InstrumentMCPSession(config)._outcome(raw, policy, "owned")
    assert outcome.status == expected and outcome.remote_handle == "owned"


@pytest.mark.parametrize("released", [True, False])
def test_remote_requires_active_matching_lease(tmp_path, released):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.instruments.mcp.config import resource_keys
    from jiuwensymbiosis.instruments.mcp.session import InstrumentMCPSession

    with remote_config(tmp_path, "stdio") as (config, _):
        connection = Mock(connected=False)
        session = InstrumentMCPSession(config, connection=connection)
        lease = SimpleNamespace(released=released, resources=resource_keys(config) if released else ("unrelated",))
        session.bind_execution(SimpleNamespace(lease=lease))
        with pytest.raises(RuntimeError, match="lease"):
            session.connect()
        connection.connect.assert_not_called()


@pytest.mark.parametrize("stop_failed", [False, True])
def test_cancel_pending_remote_stops_once_and_requires_confirmation(tmp_path, monkeypatch, stop_failed):
    import threading

    from jiuwensymbiosis.instruments.mcp.client import MCPConnection

    original = MCPConnection.call_tool
    dispatched = threading.Event()
    resume = threading.Event()
    stops = []

    def controlled(self, name, arguments, **kwargs):
        if name == "stop":
            stops.append(arguments)
            if stop_failed:
                return {"isError": True}
        result = original(self, name, arguments, **kwargs)
        if name == "start":
            dispatched.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(MCPConnection, "call_tool", controlled)
    with remote_config(tmp_path, "stdio", tool="start") as (cfg, _):
        semantics = RemoteSemantics(
            request_key_parameter="request_key",
            handle_field="job_id",
            status_field="phase",
            query_tool="query",
            stop_tool="stop",
        )
        cfg = replace(cfg, tools=(replace(cfg.tools[0], semantics=semantics),))
        with InstrumentExecutor(tmp_path / "work", resource_directory=tmp_path / "locks") as runtime:
            binding = binding_for(runtime, cfg, tmp_path)
            job = runtime.submit_actions(
                binding.binding_id, "stop", [{"op": tool_name(cfg.physical_device_id, "start"), "params": {}}]
            )
            try:
                assert dispatched.wait(10)
                runtime.cancel(job["job_id"])
            finally:
                resume.set()
            final = runtime.wait_for_job(job["job_id"], 10)
            (record,) = runtime.list_invocations(job["job_id"])
            assert stops == [{"job_id": "remote-job-7"}]
            assert record["stop_requested"]
            assert final["cleanup"]["released"] is not stop_failed
            assert record["status"] == ("unknown" if stop_failed else "succeeded")
            if stop_failed:
                runtime.reconcile_invocation(
                    record["invocation_id"],
                    status="failed",
                    completion_evidence={"fixture_idle": True},
                    cleanup_report=CleanupReport(),
                )


@pytest.mark.parametrize("field", ["success_values", "failure_values"])
@pytest.mark.parametrize("status", ["unknown", "blocked"])
def test_reserved_values_never_configurable(field, status):
    with pytest.raises(ValueError, match="reserved"):
        RemoteSemantics(**{field: (status,)})


@pytest.mark.parametrize(("name", "principal"), [("unlisted", "local"), ("read_temperature", "denied")])
def test_mcp_permission_denied_before_reservation(tmp_path, monkeypatch, name, principal):
    from jiuwensymbiosis.instruments.mcp.client import MCPConnection

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected admission or connection")

    with (
        remote_config(tmp_path, "stdio") as (cfg, _),
        InstrumentExecutor(tmp_path, resource_directory=tmp_path / "locks") as executor,
    ):
        binding = binding_for(executor, cfg, tmp_path)
        monkeypatch.setattr(executor.resources, "acquire", forbidden)
        monkeypatch.setattr(MCPConnection, "connect", forbidden)
        job = executor.submit_actions(
            binding.binding_id, "denied", [{"op": tool_name(cfg.physical_device_id, name)}], principal=principal
        )
        assert job["phase"] == "incomplete" and job["result"]["error_type"] == "PermissionError"

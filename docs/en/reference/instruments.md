# Standalone instruments

> Category: Reference.

Install with `python -m pip install -e ".[instruments]"`. Robot installations do not require this extra. Inspect a trusted deployment offline before enabling execution.

```bash
python -m jiuwensymbiosis.instruments --config configs/instruments/direct.example.yaml
python -m jiuwensymbiosis.instruments --config configs/instruments/mcp.example.yaml
```

## Deployment

Set `instrument.access` explicitly. Omit robot adapter selectors.

- `direct` requires an installation with device IDs, unique stable physical IDs, drivers, connection settings and action contracts. Permissions map principals to qualified tools and default to an empty mapping. Start from [the direct example](../../../configs/instruments/direct.example.yaml).
- `mcp` requires authority, physical_device_id, transport and a nonempty tool allowlist. Use command and optional args for stdio, or url and optional headers_env for streamable_http. The timeout defaults to 30 seconds and must be positive and at most 600 seconds. Tools default to principal local and read_only false. Writes require a reviewed input_schema_sha256. See [the MCP example](../../../configs/instruments/mcp.example.yaml).

## Execution and recovery

Adding `--execute steps.json --workspace DIR --request-id ID` connects to equipment. Each step supplies op and optional params, bind and request_key. The executor checks all tool permissions before dispatch and resolves parameters and state per step. Keep stable request keys for retries. The instrument evidence store is `instruments/jobs.sqlite3` under the workspace.

Direct plans reserve all required devices and endpoints together before connecting. Unused devices remain available unless they share a required resource. Serial bindings capture the resolved path and device node identity. Linux uses O_PATH and /proc/self/fd to pin the node before opening. The driver checks the open descriptor before writing. Verify the physical device and reload the deployment if a node was missing or replaced.

All cooperating hosts must use the same resource directory and consistent device identities. Physical IDs, canonical serial paths and TCP endpoints share root locks and durable JSON records with robot admission. A crashed owner blocks the same key. Global busy or blocked state can reflect an instrument even while unrelated hardware remains available. Delegated MCP records stay in the instruments subdirectory. The remote owner controls physical hardware.

The executor commits a reserving job before publishing hardware records and commits running before allowing a connection. Startup can release a partial reservation only after confirming owner exit, no invocations, the original resource directory and matching reservation identities. Older records without a job require operator review. Repair of previously orphaned successful jobs requires matching original success and cleanup events, completed calls and no remaining reservations.

Stop old services and start the instrument executor to migrate private hardware records before enabling robot access. Verify unresolved operations first. Keep the original absolute database path and root authority records during migration. Never delete records to bypass a block. After independent confirmation of physical stop and cleanup, trusted operators can reconcile unknown calls with reconcile_invocation or confirm outstanding cleanup with reconcile_cleanup. A protocol response or stop request alone cannot prove physical completion.

The standalone MCP server runs via `python -m jiuwensymbiosis.instruments.serving.mcp --help`. Use a trusted authenticator for HTTP. For asynchronous jobs configure handle_field, status_field and query_tool together. By default incomplete indicates failure, while blocked and unknown retain uncertainty.

For tests install `.[dev,instruments]` with pip available for wheel installation and run `python -m pytest tests/unit_tests/instruments`. These tests use software fixtures. See the [Chinese reference](../../zh/reference/instruments.md) for additional examples.

## Migration and output

Remove robot selectors. Move legacy instruments and instrument_permissions to instrument.installation and instrument.permissions for direct access. Move instrument_mcp settings under instrument for MCP access. Set access explicitly. The old fields are rejected.

Direct actions use closed parameter schemas and enumerated strings. Supply configuration_evidence for configured devices. Use limits for range and step, protocol for state, serial_line for serial access and POST for HTTP writes. Guards run before dispatch. Completion observations stay separate from the original result validated by output_schema. External references are forbidden. Use protocol_response_verified as the completion rule.

RemoteSemantics accepts either request_key_parameter or request_key_meta for deduplication. The handle_parameter defaults to job_id. Custom success_values and failure_values must be disjoint.

MCP defaults to succeeded for success and failed, cancelled or incomplete for failure. The reserved values blocked and unknown indicate uncertainty. Physical completion requires evidence_field and a nonempty evidence_equals predicate. The default scope is response. Use headers_env for environment-backed headers.

The CLI emits one ASCII-escaped JSON line on stdout and sends diagnostics to stderr. A failed write or flush returns a nonzero exit status. Check the request ID before retrying an action.

Automatic repair of previously orphaned successful jobs requires paired run_finished and cleanup events. Intermediate snapshots with only a finished event still require trusted cleanup confirmation before restoring a verified success.

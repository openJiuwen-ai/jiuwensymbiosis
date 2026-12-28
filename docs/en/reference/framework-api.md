# Agent and Framework API Reference

> Category: Reference. The [Chinese source](../../zh/reference/framework-api.md) is authoritative. This page is based on
> the public exports and function signatures of `jiuwensymbiosis/__init__.py` and `jiuwensymbiosis/agent/`.

This page summarizes the stable Agent construction, configuration, Session, and task-running interfaces.

## Imports

Common entry points are available from the root package:

```python
from jiuwensymbiosis import (
    ModelSpec,
    RobotSession,
    build_model,
    build_robot_agent,
    build_robot_agent_config,
    run_fast_task,
    run_robot_task,
)
from jiuwensymbiosis.agent import RobotAgentConfig
```

The root package re-exports Core’s `AgentRail`, `Tool`, `ToolCard`, and `LocalFunction` alongside the local `ToolOutput` contract.
`jiuwensymbiosis.agent.abstractions` also exports `force_finish_requested`, `is_streaming_invocation`, `model_response_text`, `write_stream_chunk` and `tool_calls_run_one_at_a_time`. These helpers are reserved for trusted in-process hosts such as the workbench conversation. See [Add a GUI plugin](../how-to/add-gui.md#execute-tasks-through-the-shared-runtime).
Python Core (`openjiuwen==0.1.17`) is the default. To use Rust Core, install the `openjiuwen-py` wheel built from `agent-core-rust/crates/ffi/py` for your Python and platform, then set `SYMBIOSIS_CORE_BACKEND=rust` before import. See [Switch between Python Core and Rust Core](../how-to/switch-agent-core.md).

## Single-robot calls and compatibility

Star imports from `jiuwensymbiosis.agent` now expose `RobotSession`, `RobotAgentConfig`, `ModelSpec`, `build_model`, both builders and both task entry points. Import other legacy names explicitly. The `create_deep_agent` alias uses the single-robot factory. Skill discovery supports read-only `auto_list`. `list_skill(query)` lists all eligible skills and `skill_tool` reads the original text on demand.

- Use `run_robot_task` for one task. For chat, reuse the agent and `conversation_id` across turns and call `await agent.close()` after the last turn. Callers own any Core session they pass explicitly.
- Each agent has its own tool registrations. Create a separate tool instance per agent when mutable business state must be isolated.
- Tool arguments must be complete JSON objects. The guard rejects truncated arguments and implicit retries. The model may submit a corrected call in a later turn.
- Synchronous actions without a cancellation token stay on the calling thread. The event loop cannot interrupt a blocking call. Runtime and the workbench supply cancellation tokens and retain hardware leases until outstanding work ends, including after a timeout.
- `jiuwensymbiosis.agent.cancel` exports the read-only `CancellationSignal` protocol. `current_cancel_token()` returns the bound signal or `None`. Cooperative operations can call `is_set()` or `raise_if_set()`. Hosts that request cancellation should keep the original `CancelToken` and call its `set()` method.
- Each process selects `python` or `rust` once at import time, trimming whitespace and ignoring case. An unset variable selects Python. Empty and unknown values raise an error. Missing or incompatible Rust bindings fail at import without falling back to Python.

The `{{conversation_id}}` field in a custom system prompt uses the caller's business ID. The agent assigns a private storage key to sessions it creates. Fastagent runs callbacks and tool calls on one event loop per task. Keep loop-bound objects within that task.

With a `CancelToken`, fastagent checks for cancellation during parsing, perception and planning, including before each new detection. It can stop waiting for a model request. The caller’s event loop cancels pending `BEFORE_INVOKE` hooks, tools and tool callbacks. Once cancellation handlers finish, the task attempts `AFTER_INVOKE`, `post_run` and `close` in order. These cleanup steps run independently of the token. A synchronous driver may still be running. Keep the hardware lease until `session.cleanup_report().pending_work` is empty, then call `disconnect()` and confirm `released`.

`RobotReActAgent` and `create_agent` live in the internal `jiuwensymbiosis.agent.harness` module. Applications should use `from jiuwensymbiosis.agent import build_robot_agent`.

Trace writes are best effort. Check the logs for write or serialization warnings even when the task succeeds. If a trace is still pending after agent close, the session holding it makes one last save attempt on disconnect. A persistent write failure releases the reference and leaves `cleanup_report()` unchanged. If an exception escapes the previous trace's `close()` during an agent rebuild, construction stops and the session retains the old trace for cleanup on disconnect.

## `ModelSpec`

```python
ModelSpec(
    provider="OpenAI",
    api_base="http://127.0.0.1:8110/v1",
    api_key="EMPTY",
    model_name="Qwen/Qwen3-VL-32B-Instruct",
    temperature=0.3,
    max_tokens=2048,
    verify_ssl=False,
    extra_request_kwargs={},
)
```

`build_model(spec=None)` creates the openjiuwen `Model` from that configuration. `api_base` should end at the API root and must not include
`/chat/completions`.

## `RobotAgentConfig`

See [Complete Agent Configuration Reference](agent-config.md) for every field, default and dependency.

| Group | Fields and important defaults |
| --- | --- |
| Execution | `execution.mode="fastagent"`; step settings under `execution.stepagent`, tracking under `execution.fastagent.tracking` |
| Model | Python injection: `model=None`, `model_spec=None`; step prompt under `execution.stepagent.system_prompt` |
| Modules | `modules.skills/safety/recovery/visual_feedback/diagnosis/tracing`, each with an `enabled` switch |
| Extension | `extra_tools=None`, `extra_rails=None`, `workspace=None`, `strict_capabilities=False` |
| Logging | `logging.level="INFO"`, `logging.dir="./logs"`, `logging.motion_dir=None` |

`RobotAgentConfig.from_dict(data, overrides=...)` parses the YAML `agent:` mapping with recursive explicit overrides and type validation.
Only grouped fields are accepted; `to_dict()` emits the same structure. Old fields raise errors.

Both stepagent builders reject `execution.stepagent.parallel_tool_calls=True` if the environment
declares any `motion.*`, `grasp.*` or `manipulation.*` capability or if `modules.tracing.enabled` is true.

Fastagent defaults enable skills/safety/recovery and disable visual_feedback/diagnosis/tracing.
The fast path needs an explicit `model_spec`; the action dispatcher is registered regardless of the skills switch.

## `RobotSession`

```python
RobotSession(
    env,
    api,
    name="robot",
    sidecar_starters=[],
    extra_globals={},
    strict_capabilities=False,
    environment="unknown",
)
```

The keyword-only `environment` accepts `hardware`, `simulation`, `mock` or `unknown` (default). To query entity truth, custom sessions must explicitly pass `simulation` or `mock` and satisfy the Env capability and authorization requirements.

| Method | Purpose |
| --- | --- |
| `connect()` | Idempotently open registered resources, start optional owned local processes, and connect Env |
| `disconnect()` | Flush tracing, disconnect Env, and close owned clients and local processes |
| `globals_provider()` | Return `env`, `api`, `np`, and extra globals for the code tool |
| `describe()` | Return robot name and Env/Api/effective capabilities |
| `attach_trace_rail(rail)` | Register a TraceRail. Agent close handles cleanup. Session disconnect makes a final attempt to save pending traces. |

The internal `sidecar_starters` interface also registers client contexts and cleanup callbacks.
In detection mode `local`, Session starts/stops a managed local subprocess (sidecar).
In `remote`, it closes only its HTTP client and never stops the external server, including a manually started localhost server.

Prefer context management:

```python
with session:
    result = run_robot_task(session, "pick the red box", config)
```

When `strict_capabilities=True`, Api capabilities missing from the Env cause connection failure. Env-only capabilities
remain a warning because they describe hardware that has no exposed Api tool.

## Agent construction and execution

Agent construction:

```python
build_robot_agent(session, config=None) -> Any

build_robot_agent_config(
    session,
    *,
    config=None,
    name=None,
    description=None,
) -> Any
```

`build_robot_agent()` returns a `RobotReActAgent` that wraps Core’s `ReActAgent`. Direct callers should use `await agent.close()` in a `finally` block to unregister the instance’s tools and rails.
`build_robot_agent_config()` returns the local `SubAgentConfig` data class with the subset of `RobotAgentConfig` described below. Multi-robot delegation is pending.

Both builders use stepagent defaults when `config` is omitted. Explicit configurations must set `execution.mode="stepagent"`.
`RobotAgentConfig()` defaults to fastagent, so passing it directly raises `ValueError` before constructing models or tools.
Builders preserve supplied module switches without recomputing defaults. Use `run_robot_task` for mode-based dispatch.

### Multi-robot sub-agent configuration scope

`build_robot_agent_config` builds tools from `execution.stepagent.mode` and `extra_tools`, configures the model, iteration limit and parallel
setting, and attaches capability-gated SafetyRail, RecoveryRail, VisualFeedbackRail and `extra_rails`.
`modules.skills.enabled=True` adds `RobotControlTool`, but does not automatically attach `SkillUseRail`.

This function currently does not generate a default system prompt, resolve or create a workspace, configure logging,
attach TraceRail/DiagnosisRail, or propagate `config.strict_capabilities` to the Session. It passes `execution.stepagent.system_prompt`
unchanged to `SubAgentConfig` (default `None`). The caller constructing the top-level Agent must configure those features
when needed. Enable strict capability checks through `RobotSession(strict_capabilities=True)` or the Session attribute
before connecting. Setting the sub-agent's `modules.tracing.enabled` or `modules.diagnosis.enabled` fields alone does not enable those features.

Task execution:

```python
run_robot_task(
    session,
    query,
    config=None,
    *,
    conversation_id=None,
    cancel_token=None,
    outcome=None,
) -> Any

run_fast_task(
    session,
    query,
    config,
    *,
    conversation_id=None,
    cancel_token=None,
    outcome=None,
) -> dict
```

Both task runners close the agent on exit. Core manages each `stepagent` task context by conversation ID. `fastagent` creates and closes a separate Core Session for each task. The caller or Runtime owns the hardware connection through `RobotSession`.

- `run_robot_task` picks the ordinary Agent or the fast path according to `config.execution.mode`.
- `run_fast_task` requires explicit configuration. It returns `ok=False` for a missing `model_spec` or a `RuntimeError` caught during planning. Invalid modes, agent construction failures and initialization errors can raise exceptions.
- Both entry points use an explicit `cancel_token` for one task and restore the host binding on exit. Omitting the argument or passing `None` inherits `session.cancel_token`. While the session has an active task or pending work, starting another task raises `RuntimeError` and `disconnect()` defers cleanup. Leave the session token unchanged during the run.

The caller owns Session connection; use `with session:` to guarantee cleanup.

### Task outcomes and Runtime

Both entry points accept an optional `outcome: Mapping[str, object]`. Pass the inner mapping such as `{"requires": ["body.home"]}`. Omitting it preserves the original result. See [Check the final state of a task](../how-to/check-task-outcomes.md) for the schema, scope and supported environments.

A normal result with requested checks includes an `outcome` (`TaskOutcome`). Cancellation can instead return `stopped` or raise a cancellation exception.

| Field | Meaning |
|---|---|
| `run_id`, `environment` | Invocation identifier and session environment |
| `execution_ok` | Executor status. `None` if execution did not start or its status is unknown |
| `status`, `task_success` | `passed`, `failed` or `insufficient_evidence`. Only successful execution with every check passed sets `task_success` to true |
| `checks` | Each `Check` carries `check`, `status`, `source`, `expected` and `actual`. Additional fields may include `code`, `reason`, effector, sample time or snapshot identifiers |

`Runtime.submit_task(binding_id, request_id, query, *, agent_options=None, outcome=None)` accepts the same inner mapping. Runtime sets `outcome_requested=True` on the outer result. If cleanup fails or release remains unconfirmed, Runtime records `blocked` and keeps the resources reserved. Once release is confirmed, a host failure yields `failed` and a stopped task yields `cancelled`. When checks were requested, `succeeded` requires successful execution and a valid `passed` verdict. Other normal returns, including failed checks, insufficient evidence and a missing verdict, yield `incomplete`.

Runtime checks the sanitized verdict against the original conditions before publication. A missing check or a changed target cannot yield `succeeded`. The public `normalize_result` function validates incoming mappings independently.

### Minimal fast-path configuration

This assumes an adapter has constructed `session` and the model service is available. The caller still owns connection:

```python
config = RobotAgentConfig(
    execution={"mode": "fastagent"},
    model_spec=ModelSpec(
        api_base="http://127.0.0.1:8110/v1",
        api_key="EMPTY",
        model_name="Qwen/Qwen3-VL-32B-Instruct",
    ),
)
with session:
    result = run_robot_task(session, "pick the red box", config)
```

Fast-path task parsing and planning read the HTTP endpoint parameters directly from `model_spec`.
Providing only `config.model` returns `{"ok": False, "reason": "no_model_spec", ...}`. When injecting a custom or offline
model through `model` alone, select `execution.mode="stepagent"`. Setting `modules.skills.enabled=False` selects
action composition directly without disabling ordinary action execution.

Workspace resolution:

For the single-robot builder `build_robot_agent`, workspace selection follows:

1. explicit configuration;
2. `JIUWENSYMBIOSIS_WORKSPACE`;
3. `~/.jiuwensymbiosis/settings.json`;
4. `~/.jiuwensymbiosis/<session-name>_workspace/`.

Tracing and other run artifacts resolve paths from the selected workspace unless their own output directory is set.

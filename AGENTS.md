# AGENTS.md

## Scope & Instruction Priority

JiuwenSymbiosis runs single-robot tasks with a shared action vocabulary.
Follow system, tool and user instructions, then this file, then local guidance.
Check code, exports, tests and examples first. Scope edits tightly. Report doc mismatches.
[pyproject.toml](pyproject.toml) defines tooling. [CLAUDE.md](CLAUDE.md) imports this file.
See [safety, testing and style rules](.claude/rules/) and [skills](.claude/skills/).

## Critical Rules

### Proxy Hygiene

Call `clear_proxy_env()` from `jiuwensymbiosis.utils.proxy` **before** `import openjiuwen`
to protect local inference. Keep cleanup in `tests/unit_tests/conftest.py` and
`tests/gui/workbench/conftest.py`. Keep `tests/conftest.py` lazy for launcher tests.

### Generated Results

Use `outputs/<topic>/` for reports, benchmarks and evidence, including examples and environment
variables. Never create root `output/`. Use `tmp/` or system temp for scratch files.
Preserve runtime workspace, trace, log and calibration paths.

### Logging

Use `get_logger(__name__)` from `jiuwensymbiosis.utils.logging` and stable entry-point names.
Configure centrally. Preserve root and foreign handlers. Change upstream levels only on request.
Log progress at INFO and plans, arguments, results and servo ticks at DEBUG. Keep credentials out of logs and traces.

## Development & Verification

[Make](Makefile) uses Conda environment `jiuwensymbiosis`. Set `CONDA_ENV=` to use PATH.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/unit_tests/agent/test_builder.py
make test-core    # same as make test, no hardware, GPU or GUI
make test-gui     # requires .[dev,gui] for workbench tests
make check        # staged Python files, or COMMITS=N for recent commits
python scripts/check_docs.py
```

- Read Ruff and mypy output even on success. Bare pytest and `make test-all` include
  integration tests requiring devices, GPUs or services. Report skips and verification limits.
- Python Core is the default. Set `SYMBIOSIS_CORE_BACKEND` before import. Each process loads
  one backend or fails. Run [shared tests](CONTRIBUTING.md#双-core-共享行为测试) in separate Python and Rust Core processes.
- Run [validation](scripts/validate_adapter.py) and [smoke checks](scripts/smoke_test_adapter.py)
  with `--module jiuwensymbiosis.adapters.<name>`. Stubs can skip actions or accept serializable failures.
  Only Piper supports offline stepagent `--mock`. `jiuwensymbiosis-state` connects to hardware.
- Keep [robot configs](configs/README.md) in `configs/robots/<body>/`. Select verified
  `calibration/` files explicitly relative to the local YAML. Preserve shipped baselines.

## Architecture Invariants

Links, `scripts/` and `tests/` are repo-relative. Package paths start in `jiuwensymbiosis/`.

- Declare each action once as an `ActionSpec` in `api/actions.py`. Bind explicit
  `@implements(SPEC)` methods per body. `ToolMeta` holds the spec and signature-derived schema.
  Use `api/defaults.py` for shared behavior.
  Keep script-only calibration, bring-up and debug routines outside the vocabulary.
- Gate ordinary tools, skills and planning on `api.capabilities ∩ env.effective_capabilities`.
  Fall back to `env.capabilities` only if the effective set is missing or `None`.
  For tracking, check effective Env capabilities, the tracking switch and servo binding.
- `planner_only=True` filters the planning index and standalone stepagent tools.
  `RobotControlTool` can still dispatch admitted actions with `planner_visible=False`.
  Reject malformed tool arguments and implicit retries before dispatch.
- Actions and skills declare preconditions and effects. Observations override belief.
  Missing state is unknown. Invalidate affected facts before dispatch, record effects only on success
  and keep caches consistent with `ExecutionMemory`, including in loops. Check remote frame age.
  Never turn inference errors into empty detections.
- Use `run_robot_task` for mode dispatch. Direct agent builders require stepagent mode.
  Fastagent composes skills or actions and retains `robot_control` even with skills disabled.
  Stepagent skill tools are read-only. A named top-level `track_detect` can trigger a home
  and scan before the first fastagent step.

## Safety & Lifecycle

- Unwrap `robot_control` before checks. Direct API calls and code inside `InProcessCodeTool` can bypass rails.
  Validate each servo target before dispatch. Keep driver limits and manual and calibration checks.
- `SafetyRail` derives its watch set from the union of declared Env and API capabilities
  plus always-watched actions. Explicit `watch_tools` replaces it. Reuse the same resolved
  `move_direction` target for validation and motion. Reject unreadable poses on that path.
- Never invent limits. `None` skips a range check. Reject malformed or non-finite limits.
  A missing `joint_limits` key skips that joint's range check. Preserve type and finite checks.
- Standard workbench chat adds `StepReachRail` via `extra_rails` to cap Cartesian tip displacement
  per call. A refusal blocks subsequent motion, grasp and manipulation calls in the same invocation.
- Distinguish dispatch, arrival and measured stop. In both modes, `stop_confirmation="unknown"`
  or an Env/driver `_stop_unconfirmed` latch blocks automatic release and homing.
  When tracing, `RecoveryRail` reports a detected latch as `locked_unknown_stop`.
- Bind Nav2 goals to the planned map and localization epoch. Replan after relocalization.
  After an unknown stop, require fresh measured stop evidence via `cancel_navigation()` before resuming Nav2.
- `RecoveryRail` skips cancellations and pre-dispatch refusals. Preserve held payloads on motion
  failure. Avoid duplicate recovery. Honor the recovery switch for fastagent retreat.
  Fastagent needs grasp evidence for `payload.held` unless the body opts into `trust_command_grasp`.
- Resynchronize hand-guiding targets before restoring torque. Publish calibration only after
  ACCEPT and a successful reload through the adapter. Never promote a candidate by hand.
- Use admitted sessions for hardware. Call `config.prepare_session(session)` before connecting.
  `RobotSession` owns its clients and explicitly enabled local sidecars. Leave external servers running, even on localhost.
  Propagate cleanup errors and retain failed handles.
  Raise `HardwareCleanupError` if a constructor cannot confirm rollback.
- After direct `build_robot_agent` use, `await agent.close()` in `finally`.
  Hosts own hardware and any Core sessions they supply. Use a `CancelToken`
  for interruptible synchronous actions. Cancellation cannot recall sent commands. Keep the lease
  until pending work ends and disconnection is confirmed, even after a storage fault.
  A dropped browser connection does not release the arm.

## Dependency Boundaries

- Keep optional [instruments](docs/en/reference/instruments.md) outside robot adapter discovery and execution.
- Keep `contracts.py` and `limits.py` free of project and third-party dependencies.
  `api/` may use `motion/` and `perception/`. Neither may import `api/`.
  Implement only the driver protocols in `env/protocol.py` that match the body.
- Keep `simulators/common/` importable without Genesis, MuJoCo or Torch. Select backends via
  `simulators/common/runtime.py`. Keep `simulators/common/protocol.py` standard-library only.
  Genesis and MuJoCo backends must not import each other.
- Keep robot names and gains out of generic Genesis model preparation and admission.
  Put examples in `configs/simulators/collision/`. Reject unverifiable models.
- Calibration may import core. Core must never import calibration. Workbench loads it lazily.
- GUI code lives in `jiuwensymbiosis_gui/`. `jiuwensymbiosis/gui/` is a compatibility shim.
  Workbench runs use Runtime jobs. Chat holds a maintenance lease and shares cleanup and log
  capture via `jiuwensymbiosis.runtime` exports.
  Check input, settings, Runtime availability and device binding before idle chat yields.
  Recheck availability at submission.

## Task Routing

Read the guide. Edit `docs/zh/` (authoritative) first, then sync `docs/en/` and both [indexes](docs/README.md).

| Task | Start here | Implementation or check |
| --- | --- | --- |
| Switch Core | [Backends](docs/en/how-to/switch-agent-core.md) | `agent/abstractions.py` |
| Core benchmarks and bundles | [Benchmark](scripts/benchmark_agent_core.py), [bundle](scripts/build_ohos_core_bundle.sh) | [Required OHOS checks](scripts/ohos-bundle-notices.md) |
| Actions and capabilities | [Robot API](docs/en/reference/robot-api.md) | `env/base.py`, `api/decorators.py` |
| Port hardware | [Guide](docs/en/how-to/port-hardware-adapter.md), [contracts](docs/en/reference/adapter-reference.md) | `scripts/new_adapter` |
| Planning and safety | [Architecture](docs/en/explanation/architecture.md) | `agent/fast/`, `rails/`, `tools/` |
| Settings and sessions | [Config](docs/en/reference/agent-config.md), [API](docs/en/reference/framework-api.md) | `agent/`, `runtime/` |
| Actions, skills and canary | [CLI](docs/en/reference/cli.md) | `introspect.py`, `skills/` |
| Nav2 and motion feedback | [Navigation](docs/en/reference/adapter-reference.md#motion-feedback-and-known-map-navigation) | `adapters/nav2/`, `ros2/` |
| GUI and chat | [Plugin](docs/en/how-to/add-gui.md), [workbench](docs/en/how-to/configure-gui.md) | `tests/gui/` |
| Calibration | [Hand-eye calibration](docs/en/how-to/calibrate-hand-eye.md) | `calibration/adapters/` |
| Inference | [Clients](docs/en/how-to/remote-inference.md), [servers](deploy/inference/README.md) | `perception/`, `voice/` |
| Logging and replay | [Logging](docs/en/how-to/configure-logging.md), [traces](docs/en/reference/tracing.md) | `utils/logging.py`, `agent/trace.py` |
| Simulation | [Backends](docs/en/how-to/simulation-guide.md), [model admission](docs/en/how-to/audit-robot-models.md) | `simulators/` |
| Spatial evidence | [Spatial memory](docs/en/how-to/spatial-memory.md) | `tests/unit_tests/spatial_memory/` |

## Maintaining This File

Update only for shared invariants, common workflows or routes. Keep schemas, defaults,
capability lists and CLI details in code and docs. Aim for 120–150 lines and 8–10 KiB.
[Tests](tests/unit_tests/test_agents_md.py) enforce a 12 KiB cap and check relative links.

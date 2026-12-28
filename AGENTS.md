# AGENTS.md

Shared instructions for AI coding assistants working in `jiuwensymbiosis`.
Keep this file cross-tool (Cursor / Copilot / Claude all read it). Prefer
nearby code and tests over assumptions.

`pyproject.toml` is the canonical source of truth for Python/tooling
settings. `CLAUDE.md` imports this file (`@AGENTS.md`) and adds
Claude-specific pointers only.

## Project Overview

JiuwenSymbiosis is an embodied agent framework built on `openjiuwen` for robotics. It provides hardware-agnostic tools and safety policies for single-robot tasks. Multi-robot delegation is pending. The core design principle is **a shared action vocabulary (ActionSpec) + capability gating**: a single codebase adapts to different robot form factors (6-DoF arm, mobile dual-arm, suction cup, gripper) through one contract per action and per-body `@implements` bindings — the generator starts a new adapter with six Python files and one YAML config.

Python Core (`openjiuwen==0.1.17`) is the default. To run Rust Core, install compatible `openjiuwen-py` bindings from `agent-core-rust/crates/ffi/py` separately and set `SYMBIOSIS_CORE_BACKEND=rust` before import. Each process loads one backend and fails if it is unavailable. Run the shared behavior tests once per backend. See [Switch between Python Core and Rust Core](docs/en/how-to/switch-agent-core.md) ([中文](docs/zh/how-to/switch-agent-core.md)).

## Build & Test Commands

For offline measurements, see [the Core benchmark](scripts/benchmark_agent_core.py). Before sharing an [OHOS bundle](scripts/build_ohos_core_bundle.sh), follow the [notice and archive checks](scripts/ohos-bundle-notices.md).

```bash
# One-stop entry points (see Makefile); defaults to conda env "jiuwensymbiosis",
# override with `make check CONDA_ENV=` to use plain PATH.
make check        # ruff format --check + ruff check + mypy on staged files (mypy advisory)
make fix          # ruff format + ruff check --fix on staged files
make test-core    # pytest tests/unit_tests/ (core; no hardware/GPU)
make test-gui     # pytest tests/gui/ (GUI extras required; no hardware/GPU)
make test         # test-core (requires only .[dev])
make test-all     # pytest (incl. GUI + integration; requires their dependencies)
# Use COMMITS=N to check files changed in the last N commits instead of staged.

# Install in editable mode
pip install -e ".[dev]"                                    # core + test deps
pip install -e ".[dev,gui]"                               # tests for GUI pages and components
pip install -e ".[remote]"                                # HTTP vision/speech clients, no model runtime
pip install -e ".[remote,camera,voice-io]"                 # optional host camera/audio capture and playback
pip install -e ".[vision-server]"                         # optional local/remote vision server; choose Torch wheels for host
pip install -e ".[speech-server,voice-local]"             # optional FunASR server; ChatTTS uses chattts-server
pip install -e ".[full]" --extra-index-url https://download.pytorch.org/whl/cu130  # + vision/GPU deps
pip install -e ".[so101]"                                  # + SO-101 / LeRobot (Python 3.12)
#   [so101] can combine with [full]/[vision-server] (Pillow 13); [genesis] needs a separate
#   environment because it pins NumPy 2.3.5 while LeRobot 0.7 requires NumPy<2.3.
pip install -e ".[piper]"                                  # + piper hardware SDK
pip install -e ".[reach]"                                  # + pinocchio: URDF reachability judge (Piper urdf_path)
pip install -e ".[gui]"                                    # + 图形界面 (NiceGUI, 浏览器模式)

# Run tests (make test defaults to core; GUI tests are selected explicitly)
pytest tests/unit_tests/                                   # core/domain tests (no hardware/GPU)
pytest tests/gui/                                          # GUI tests (install .[dev,gui]; no hardware)
pytest -m integration                                      # integration tests (needs hardware/GPU)
pytest tests/unit_tests/agent/test_builder.py              # single test file
pytest -k "test_capabilities"                              # filter by test name

# Run the shared Core behavior tests in fresh processes with both backends installed.
(
    set -e
    for backend in python rust; do
        SYMBIOSIS_CORE_BACKEND="$backend" python -m pytest -q \
            tests/unit_tests/agent/test_core_behavior_contracts.py \
            tests/unit_tests/agent/test_abstractions.py \
            tests/unit_tests/scripts/test_mock_piper_motion.py
    done
)

# Validate a hardware adapter
python scripts/validate_adapter.py --module jiuwensymbiosis.adapters.my_robot

# Run a task (generic runner; robot = --config's adapter: field, task = --query).
# Piper --mock uses stepagent without hardware or a real LLM. Other adapters exit 2 before binding.
python examples/run_task.py --config configs/piper/piper.yaml --mock --query "<任务>"
# CLI entry point (after pip install)
jiuwensymbiosis-run --config configs/piper/piper.yaml --mock --query "<任务>"

# Add --outcome PATH to a single text task to request final checks.
# See docs/en/how-to/check-task-outcomes.md for file syntax and evidence requirements.

# Introspection — the machine-readable view a planner / coding agent reads
# instead of adapter source or SKILL.md prose (see the architecture guide's two-tier planning section, docs/zh/explanation/architecture.md)
jiuwensymbiosis-actions --vocabulary [--json]                       # the SHARED action vocabulary (no robot)
jiuwensymbiosis-actions --config configs/cruzr/cruzr.yaml [--json]  # that vocabulary, gated to one body
jiuwensymbiosis-skills  [--json]                                    # skill library + contracts
jiuwensymbiosis-skills  --recall "task" [--recall-k N] [--config YAML] [--json]  # lexical shortlist; k defaults to execution.fastagent.recall.k
jiuwensymbiosis-state   --config configs/cruzr/cruzr.yaml [--json]  # live world state (connects!)

# CAN links: scan lists links read-only; Piper decoding requires raw SocketCAN access.
# If denied, check the host or container policy (including CAP_NET_RAW if required).
# On an authorized host with a trusted system installation, retry with sudo jiuwensymbiosis-can scan.
# rules writes only its --output FILE and prints the sudo install command, never runs it
jiuwensymbiosis-can scan [--json]
jiuwensymbiosis-can rules --output FILE     # udev rule keeping hand-given link names by adapter serial

# Skill canary — promotion gate, no model.
# Exit 0 pass, 2 a gate failed, 1 usage. Invalid UTF-8 is a gate failure (2).
jiuwensymbiosis-canary SKILL_DIR_OR_SKILL.md [--capabilities cap1,cap2] [--special-ops op1,op2] [--allow-builtin] [--json]
#   Directory frontmatter `name` is strip()-ed, then compared to the resolved directory name.
#   Relative SKILL.md and `.` resolve before that comparison.
#   requires / provides / invalidates / capabilities must be lists when present.
#   invalidates_locations must be a bool when present ("false" is not a bool).
#   Contract fields: requires / provides / invalidates / invalidates_locations.
#   A broken JSON fence fails contract and reparse unless a later fence yields the workflow.
#   Declared capabilities are an independent requires-any gate. A workflow adds an all-of
#   gate on the actions' capabilities. Both must pass. An empty frontmatter list does not
#   hide close_gripper. track_detect adds motion.servo and vision.detection to that all-of
#   gate, and is unavailable when the robot has vision.eye_to_hand. Eye-to-hand bodies can
#   only use track_grasp, which also adds vision.eye_to_hand and requires grasp.parallel or
#   grasp.suction. The caps gate is necessary only: servo binding and the tracking switch
#   cannot be inferred from capabilities.
#   loop.detect must use an ordinary action. Capabilities and preconditions cover both
#   the detector and the body. Only effects guaranteed on every exit count as provides.
#   Payload preconditions apply to the effectors that need them. Canary rejects
#   payload.clear together with payload.held or payload.stowed on the same effector.
#   --special-ops authorizes track_detect / track_grasp at the top level and in loop bodies.
#   A workflow using only those ops skips the four-field contract comparison.
#   Reparse checks its schema only. Ordinary steps in a mixed workflow
#   are still compared on requires / provides / invalidates /
#   invalidates_locations. Without the flag, special ops fail both gates. An unknown
#   --special-ops value is a usage error.
#   --json prints {"ok", "checks"} on stdout; usage errors go to stderr.

# Run the existing workbench through the unified GUI launcher
jiuwensymbiosis-gui --list-guis
jiuwensymbiosis-gui --gui workbench --config configs/piper/piper.yaml
python -m jiuwensymbiosis_gui --gui workbench
#   The launcher defaults to workbench. Install its UI dependencies with .[gui];
#   another installed plugin supplies and documents its own dependencies in this
#   Python environment. `python -m jiuwensymbiosis.gui` is a temporary shim.
#   Opens the browser at 127.0.0.1:8770 by default. Workbench uses NiceGUI browser
#   mode (never native=True, so no pywebview/WebKitGTK).
#   Its dependency preflight is jiuwensymbiosis_gui/workbench/preflight.py.
#   「工具」 page hosts task-agnostic tools: 感知测试 (click-to-reproject),
#   手眼标定 (the four-step calibration wizard; needs pip install -e ".[calib]"),
#   and 硬件控制 (release torque, hand-pose the arm, restore — gated on the driver
#   implementing HandGuidingDriver; see "Hand Guiding" below).
#   「运行」 page has 回到起始位: after a run, drive the arm back to the joints it
#   was at when that run connected.
#   「对话」 page (ChatEngine) keeps one session connected under one maintenance
#   lease owned by AppHost. Standard chat runs each sentence as a stepagent tool turn
#   with skills off and StepReachRail capped by gui.chat_max_step_mm. Piper's opt-in
#   「实时指令」 mode requires calibrated wrist RGB-D, a detector, an image-capable model,
#   and an external Jev decision service. It uses ServoBinding for per-target safety checks
#   and shared recovery. Configure it in the top-level live block. Ending either mode,
#   leaving the page, an idle yield to a run or a Tools-page tool, or quitting releases the arm; a dropped
#   browser connection does not, and a reopened page re-attaches (the last page to attach
#   shows it; earlier pages stop taking input but, like any open page, can still end it).
#   A documented controlled exception to Runtime single tasks (docs/*/how-to/add-gui.md);
#   it shares runtime/log_capture.py and runtime/session_cleanup.py with the worker, and
#   imports them through the jiuwensymbiosis.runtime package exports.

# Hand-eye calibration CLI (same workflows the GUI wizard drives)
jiuwensymbiosis-calibrate-hand-eye --config <runtime.yaml> --collect-poses tmp/wp.npz
jiuwensymbiosis-calibrate-hand-eye --config <runtime.yaml> --auto tmp/wp.npz --dry-run
jiuwensymbiosis-calibrate-hand-eye --replay <stations.npz> [--config <runtime.yaml>]
#   Exit codes: 0 published (or dry-run OK), 1 error, 2 preflight, 3 REVIEW/candidate.

# Lint / format / type-check (tools not installed by default; install: pip install ruff mypy)
ruff format .           # format (Black-compatible drop-in)
ruff check .            # lint; ruff check --fix . to auto-fix
mypy jiuwensymbiosis/
```

## Robot model admission

`simulators/genesis/robot_model.py`, `collision_preparation.py` and `collision_audit.py`
provide body-independent preparation and fail-closed loaded-model admission. Keep robot policy examples
in `configs/simulators/collision/`; do not add body names or gains to the generic modules.
See [model admission](docs/en/how-to/audit-robot-models.md) for supported assets and evidence lifecycle.

## Generated Results

Use `outputs/<topic>/` for generated reports, benchmark results, and retained acceptance artifacts.
Command examples and evidence-directory environment variables must use `outputs/`; do not create
a repository-root `output/` directory. Put disposable intermediate files in `tmp/` or the system
temporary directory. Existing runtime workspace, trace, log, and calibration paths keep their
own documented contracts.

## Critical: Proxy Hygiene

`clear_proxy_env()` (defined in `jiuwensymbiosis/utils/proxy.py`, exported from `jiuwensymbiosis.utils` and `jiuwensymbiosis`) **must** be called before `import openjiuwen`. HTTP proxy env vars cause `httpx` to require `socksio` and route localhost through proxy, breaking local vLLM/detection calls. Core and workbench test-suite conftests perform proxy cleanup; root `tests/conftest.py` keeps shared fixtures lazy for the launcher suite.

## Centralised Logging

`jiuwensymbiosis.utils.logging` provides one choke point for all logging:

- `configure_logging(level="INFO", *, log_dir=None, openjiuwen_level=None)` — idempotent setup on `jiuwensymbiosis` and `jiuwensymbiosis_gui`, sharing one stderr handler and one optional rotating `<log_dir>/jiuwensymbiosis.log` (5 MB / 3 backups). Both namespace roots have `propagate=False`; logger and handler thresholds enforce Symbiosis severity. Root level/handlers and foreign handlers remain untouched. Collectors (including pytest `caplog`) attach directly to the framework namespaces. File preparation failure preserves prior policy; old-file cleanup errors are reported after the new configuration is active and retried on the next call. An explicit upstream level configures the selected Core, including the Rust binding’s managed `openjiuwen_py.managed.*` loggers. The separate console fallback only covers the plain `openjiuwen.*` namespace; omitted/null settings leave them untouched.
- `RobotAgentConfig.logging.configure()` applies both levels; official hosts call it before connection/planning via `prepare_session`, with builder/fast-runner fallbacks. `logging.level` defaults to INFO; `logging.openjiuwen_level` defaults to None: omission/null preserves current upstream policy, including host configuration or a prior explicit override. Importing the package does not apply an upstream logging policy. An explicit level controls upstream console and files together, after entry-point configuration; NOTSET is an explicit level, not a request to leave upstream untouched. `_openjiuwen_logging.py` forwards to `agent/logging_bridge.py`, which uses only public `get_log_config_snapshot()` / `configure_log_config()` APIs, unifying logger and sink levels while preserving backend, formats, destinations and rotation. A changed upstream configuration may reopen its files; identical settings skip the reset. Later explicit upstream configuration wins until an explicit upstream level is reapplied through Symbiosis. The former console-only `openjiuwen_console_level` field is no longer accepted.
- `get_logger(name=None)` is a thin alias over `logging.getLogger`; new code should use it. Existing `logging.getLogger(__name__)` inside either framework namespace already reaches the shared handlers; business code must not invoke handlers directly or configure root. Standalone entry points use stable namespace names instead of `__main__`. Calibration loggers use `jiuwensymbiosis.calibration.*`, task CLI uses `jiuwensymbiosis.cli.run_task`. Context, full plans, tool parameters/results and servo ticks belong at DEBUG; INFO carries progress summaries. CLI `--debug` only changes Symbiosis verbosity. CLI checks for a missing query before initializing logging; adapter import failures still reach the configured log file. Successful fastagent results without text produce a stdout step-count summary; voice commands print/speak it once. Compatibility notes are in the [English logging guide](docs/en/how-to/configure-logging.md#compatibility-and-migration) and [Chinese logging guide](docs/zh/how-to/configure-logging.md#兼容性与迁移).
- Piper `commands.log` has its own shared DEBUG FileHandler, released by the last owning driver on close. It restores its logger-level override without overwriting subsequent external changes; failed cleanup is retained for retry. The driver must not reconfigure root. `JIUWEN_PIPER_CMD_LOG=0` also detaches an existing command handler; directory comes from `agent.logging.motion_dir` (default `./jiuwen_motion_log`).
- `TraceLogHandler` forwards WARNING+ from `modules.tracing.capture_loggers` (default `["jiuwensymbiosis"]`) into the active execution trace. Trace console summaries use normal logging; structured trace payloads remain independent of text-log verbosity.

## Architecture: Layered Capability-Gated Design

The [architecture guide](docs/en/explanation/architecture.md) groups the code by responsibility.

```
Orchestration     run_robot_task, Agent, plan_task, run_sequence
Lifecycle         RobotSession owns connections, clients and optional local processes
Action tools      build_robot_tools(api), RobotControlTool(api)
Implementation    ActionSpec, explicit @implements methods, api/defaults.py
Hardware          BaseRobotEnv (connect, disconnect, home, get_observation) and drivers
Planning inputs   SKILL.md, WorldState, ExecutionMemory, Reachability
```

Rails respond to invocation, tool and model events. Skills feed planning through the registry in fastagent and the read-only SkillUseRail in stepagent. InProcessCodeTool and tracking servo operations have separate execution paths.

The CLI calls `run_robot_task` directly. Hardware runs use an admitted session. Piper `--mock` uses an in-memory session. Workbench runs use Runtime jobs. Chat keeps a maintenance lease and a stepagent across sentences. Before asking idle chat to yield, the workbench checks the instruction, settings, Runtime availability and device binding. Submission checks availability again. A stop request signals cooperative cancellation. It cannot recall commands already sent. Wait for pending work and confirmed disconnection before reusing hardware, even after a storage fault.

For single text tasks, `run_robot_task`, `run_fast_task` and `Runtime.submit_task` accept the inner `outcome` mapping. The CLI file wraps it under `outcome`. For state checks the Env implements the optional `FinalStateProvider` protocol. After execution, recovery and callbacks finish, check cancellation, pending work and unresolved tool calls before setting `sampled_after`. Only accept `read_final_state` samples with `sampled_after < sampled_at <= now <= valid_until`. Action results and `ExecutionMemory` cannot certify final state. Entity checks require authorized simulation truth and an explicit mock or simulation session. Keep `execution_ok` separate from `task_success`. Workbench hosts can pass conditions programmatically. The built-in task page has no editor for them. See [task outcomes](docs/en/how-to/check-task-outcomes.md) ([中文](docs/zh/how-to/check-task-outcomes.md)).

### Key Architectural Patterns

**Shared Action Vocabulary**: an action's contract — name, capability gate, params, result shape, pre-conditions and effects — is declared **once** in `api/actions.py` as an `ActionSpec`; a body supplies only an *implementation* via `@implements(SPEC)`. So the same action name means the same thing on every robot, and a plan or SKILL.md written for one body is meaningful on the next. There is no second way in: bring-up, calibration and debug views are not actions — they are plain methods driven from `scripts/`. `jiuwensymbiosis-actions --vocabulary` prints the whole vocabulary; `--config <yaml>` prints the subset one body's capabilities admit.

**Capability Gating**: Action tools, skill discovery and ordinary action planning share `api.capabilities ∩ env.effective_capabilities`. Runner-owned tracking operations use the effective environment capabilities, tracking switch and servo binding. The environment adds derived capabilities to its declared set. The gate falls back to `env.capabilities` only if the effective set is missing or `None`. Api derives capabilities from the actions it implements, plus any `capability` class attr for a marker capability no action advertises (automatic). `build_robot_tools(api, env=env)` enforces the intersection — an action whose capability isn't in env simply doesn't become an LLM tool. The capability comes from the action's own `ActionSpec`, never from whichever class declares the method.

**Defaults & Components** (the mixin layer is gone): an action whose implementation is one line of delegation to an Env verb is a plain function in `api/defaults.py` that the adapter calls explicitly — `@implements(GOTO_XYZR)` then `return defaults.goto_xyzr(self, ...)` — so no base class is involved and the MRO stays flat. There is **no `api/components.py` and no held-component class** any more: the shared 3-D sensing and the base-approach loops are `api`-first functions in `perception/scene3d.py` (`locate_for_grasp` / `locate_for_place` / `analyze_scene`) and `motion/approach.py` (`search_target` / `approach_for_grasp` / `approach_for_place`), each resolving its own body hooks off the api it is handed (`detector_seg_fn`, `base_driver`, `grab_calibrated_frame`, …). The sensing *state* those loops read and write (`last_detection` / `last_surface`) lives on `BaseRobotApi` behind properties, and `api/memory.py`'s `ExecutionMemory` owns freshness across actions (an action that stales locations clears the cache through `invalidate_sensing_cache`). `Reachability` (`api/reachability.py`) is not an action provider at all — it is a planning-time judge the planner reads directly (`check_reachable` / `describe_reach`), gated by the *derived* capability `planning.reachability` (body holds a judge AND env ships the URDF). The vendor-specific vision work has no default and is implemented per adapter on top of `perception/vision.py` (`detect_and_centroid`, `apply_xy_correction`, `default_get_grasp_info_simple`, `default_pixel_to_base_xyz`). `open_access` / `close_access` live in `api/defaults.py` but are not successful forwarders: declaring `manipulation.access` declares a real open/close mechanism, and the generic default fails closed (`ok=False`, `reason="no mechanism"`) and opens nothing. The body must override it. The in-memory latch is only on the mock.

**One contract, one carrier, one decorator**: `ActionSpec` (declared in `api/decorators.py`, next to the carrier) is what an action IS; `ToolMeta` is what `@implements(SPEC)` pins to a method — that spec plus `input_params`, the call schema derived from *this body's* signature. `ToolMeta` **holds** its spec instead of copying it, so the contract fields exist in one place and a planner cannot read a different answer from the vocabulary. `build_robot_tools` walks the MRO, finds the decorated methods, binds them, and wraps them as openjiuwen `LocalFunction` tools.

The fastagent planning index and stepagent standalone action tools use `planner_only=True`. `RobotControlTool` indexes the broader capability-gated set, including actions with `planner_visible=False`. Keep script-only calibration and debug routines outside the action vocabulary.

**Planning Contract** (what makes a body plannable, not just callable): beyond the call schema, every action carries `returns` (result-field JSON Schema, auto-derived from a `TypedDict` return annotation), `requires` / `provides` / `invalidates` (robot self-state, over the closed vocabulary in `api/state.py:KNOWN_STATE_TOKENS`), and `produces_location` / `consumes_location` / `invalidates_locations` (per-referent location freshness — an action that moves the base stales every prior sensed position). `SkillSpec` + SKILL.md frontmatter carry the same fields, because **a skill is a compound action** and both planning tiers share one reasoning machine. The contract never encodes an order; it states pre-conditions and effects so a planner can *derive* one, and `parse_sequence` accepts any permutation whose pre-conditions hold. `WorldState.snapshot(session)` reports the same vocabulary at runtime (observation overrides belief; an absent token means *unknown*, never *false*). Full manual: the architecture guide's two-tier planning section (`docs/zh/explanation/architecture.md`).

**Tool strategies**
- `build_robot_tools(api)` — each `@implements` method becomes a separate LLM tool (good for few tools)
- `RobotControlTool(api)` — single `robot_control` entry point with `action`/`params` dispatch (good for SKILL.md workflows); always registered for fastagent, and registered for stepagent when `modules.skills.enabled=True`. Disabling skills in fastagent selects action composition without removing its action dispatcher.
- `InProcessCodeTool` — in-process Python execution (available in "code" and "hybrid" modes)

**Safety rails unwrap robot_control**: When RobotControlTool is used, rails transparently unpack `action`/`params` to apply safety checks on the actual motion command.

**RobotSession Lifecycle**: `RobotSession` is a context manager — `__enter__` calls `connect()` (Env + registered resources), `__exit__` calls `disconnect()`. Both are idempotent. The Session owns its HTTP clients and any explicitly enabled local subprocesses (sidecars); it never starts or stops externally managed inference servers, including manually started localhost services. The internal `sidecar_starters` name also covers client contexts and cleanup callbacks.

**Known Capabilities** (defined in `env/base.py:KNOWN_CAPABILITIES`):
- arm — `motion.cartesian`, `motion.joint`, `motion.tool_pose` (jointly planned tool poses), `motion.servo`, `motion.dual_arm` (two arms acting in coordination)
- mobile manipulator — `motion.base`, `motion.base_servo`, `motion.lift`, `motion.waist`, `motion.goal`
- end effector — `grasp.suction`, `grasp.parallel`, `grasp.paddle` (two flat plates clamping a face on each side)
- manipulation — `manipulation.access` (open or close a door, drawer, or lid). Declaring it declares a real mechanism; the generic default fails closed and must be overridden.
- sensing / planning — `vision.camera`, `vision.depth`, `vision.detection`, `vision.eye_to_hand`, `vision.search`, `planning.reachability`
- misc — `sorting.command`, `speech.tts`
- simulation — `simulation.truth` (explicit ground-truth snapshots; never sensor evidence)

### Safety & Auxiliary Rails

1. **SafetyRail** — Pre-motion boundary check, with the watch set **derived from declared capabilities** (plus a small always-watched set) rather than only hard-coded tool names: `motion.cartesian` → Z floor (`z_min_safe`) + XY workspace bounds on `goto_xyzr`/`goto_pose`/`move_direction` (relative `move_direction` is resolved to one absolute target from a single flange sample and `api.flange_to_tip`, then checked against the same envelope; that same target is handed to the action only through `defaults.move_direction` (or an explicit `resolved_target=`); an unreadable pose (including a converter or shape error) is refused; `flange_to_tip` defaults to an orientation-aware conversion of `tool_offset_mm` (local +Z into the base frame; a hanging tool with rx=180/ry=0 is still `z - tool_offset_mm`). `watch_tools`, when given, replaces the derived set entirely — an empty set watches nothing, and leaving `move_direction` out disables its rail-side absolute envelope check); `motion.joint` → joint soft limits on `move_joint(targets)` in the body’s `joint_units` and `move_named_joint(joint_name, position_rad)` in radians; `motion.base` → per-command translation/turn caps (`base_step_limits`) on `navigate_relative`/`rotate_base`/`drive_arc`; `motion.lift` → `lift_limits` on `set_lift_pose`; `motion.waist` → `waist_step_limit_rad` on `turn_waist`. Every envelope property defaults to `None` = **no range check** (type/finite checks still run); a non-`None` but malformed or non-finite value is refused (fail-closed), not degraded to a skip. Declaring a capability never invents a limit the hardware never stated. A present `joint_limits` mapping still skips any joint whose key is missing (URDF-derived maps only include joints that declared `<limit>`). When dispatched through the callback chain (`before_tool_call`), rejects with openjiuwen's `AbortError` (cause `SafetyViolationError`, still a `ValueError` subclass; per-failure message: missing or empty targets / wrong type / invalid name / non-finite / out of range) so the tool body is skipped and the LLM can self-correct; direct `validate_motion`/`validate_pose` callers receive the `SafetyViolationError` itself.
2. **RecoveryRail** — Checks failed motion, grasp and manipulation actions for recovery eligibility. Cancellation, pre-dispatch refusals and `stop_confirmation="unknown"` skip recovery. When enabled, recovery can release the effector and home the body. A confirmed payload suppresses release for a `motion` failure. Homing still runs unless home itself failed. Fastagent also has a failure retreat governed by the recovery switch.
3. **VisualFeedbackRail** — Captures a camera frame after every motion, grasp, or manipulation action, and injects it into agent context for VLM result verification.
4. **DiagnosisRail** — Online failure-feedback (Trace Feedback Loop P1): after a failed step, stages a compact diagnosis (current params + relevant recent history + system state) and flushes it into the next LLM turn via `before_model_call`; gated by `modules.diagnosis.enabled` (requires `modules.tracing.enabled`). Lives in `jiuwensymbiosis/rails/diagnosis.py`.
5. **SkillUseRail** — `agent/harness/skill_rail.py` provides read-only `list_skill` and `skill_tool` for stepagent with skills enabled. The builder registers `RobotControlTool` separately. The catalogue lists all eligible skills, and the model reads Markdown on demand. Fastagent reads the shared registry directly.

Direct callers of `build_robot_agent` own the agent until `await agent.close()` in a `finally` block after the last turn. The host owns the hardware session and any explicitly supplied Core session. Unexpected tool retries and malformed JSON are rejected before dispatch. A host that requires interruptible synchronous actions must provide a `CancelToken` and retain the hardware lease until pending work ends. Without a token, synchronous calls stay on the calling thread.

Note: `TraceRail` (see "Execution Trace & Replay" below) is another parallel rail that lives in `jiuwensymbiosis/agent/trace.py` — **not** under `rails/` — and is gated by `modules.tracing.enabled` rather than a safety flag.

Note: `StepReachRail` (`rails/step_reach.py`) caps how far one `goto_xyzr` / `goto_pose` / `move_direction` call may move the tip (350 mm by default; the workbench reads `gui.chat_max_step_mm`). It is exported from `rails/` but not attached by the builder: only standard workbench chat adds it through `extra_rails`, because conversational targets come from free text while card-task targets are taught. It complements SafetyRail (is this point legal?) by asking how far it is from the current pose. Joint-space motion (`move_joint`, `move_named_joint`) has no distance cap here; SafetyRail checks it against joint soft limits only when the body declares `joint_limits`. After a refusal the rail refuses every later call in the same invocation (in the chat, one sentence) to an action that moves the robot or what it holds (`motion` / `grasp` / `manipulation` ActionSpec tags), so a refused target cannot be split into shorter moves; `before_invoke` clears it.

Rails are enabled/disabled via `RobotAgentConfig` flags and gated by session capabilities (e.g., VisualFeedbackRail requires `vision.camera`; SafetyRail attaches when **any** of `motion.cartesian` / `motion.joint` / `motion.base` / `motion.lift` / `motion.waist` is present, so joint-only arms and gripperless mobile bodies both get a pre-check).

**Agent configuration** uses `execution`, `modules`, and `logging` blocks. Module switches are
`modules.{skills,safety,recovery,visual_feedback,diagnosis,tracing}.enabled`; fast tracking lives under
`execution.fastagent.tracking`. Lexical skill recall before Tier 1 lives under `execution.fastagent.recall`
(`enabled` default true, `k` default 8, `min_score` default 0.005). `enabled: false`, or a gated library no
larger than `k`, passes that library through whole. `k` must be an integer >= 1; `k <= 0` fails at load.
Only the grouped schema is accepted; old flat fields and Python aliases have been removed.
CLI, Runtime and workbench share defaults and merge explicit overrides by leaf. Fastagent defaults to skills on
and visual feedback off; stepagent defaults to skills off and visual feedback on. Diagnosis requires tracing;
diagnosis and visual feedback are stepagent-only at task dispatch. Recovery's switch also controls fast-runner
failure retreat. Apply `config.prepare_session(session)` before connecting for strict capabilities and motion logs.
`build_robot_agent` and `build_robot_agent_config` default to the stepagent profile when config is omitted;
explicit configs must set `execution.mode="stepagent"`. Passing `RobotAgentConfig()` (fastagent by default)
raises before building models or tools. Builders preserve explicit module switches; use `run_robot_task` for mode dispatch.
Full fields and mode restrictions: [Agent configuration](docs/zh/reference/agent-config.md).

### Two-Tier Autonomous Planning (`execution.mode: fastagent`)

`run_fast_task` tries `parse_task` and scene perception before `plan_task`. Failure to extract targets or perceive a scene can leave planning without scene information. `run_sequence` executes validated actions and loops without a model call per step.

- **Tier 1 — skill composition** (`compile_sequence`): given the world state and the capability-filtered skill library, pick the skills *and* expand their workflows in one successful compilation call. Intent parsing, corrections and re-planning can add model calls. Recall (`skills/recall.py`, one `RecallPolicy`) runs after the capability gate. The score is best-field skill-side coverage `|Q ∩ F| / |F|`, with default floor `min_score` 0.005 (not a percentage of the query). When more skills survive the gate than `execution.fastagent.recall.k` (default 8), `plan_task` keeps that lexical shortlist. A smaller gated library is passed through whole, including skills under the floor. `recall.enabled: false` disables the cut.
- **Tier 2 — action composition** (`compose_actions`): no SKILL.md at all — derive a sequence from the action contracts (`requires`/`provides`/location freshness) alone. It takes over on decidable conditions, never on the model's say-so: (1) nothing is offered to Tier 1 — the library is empty, the capability gate removed every skill, or recall kept nothing (those three reasons stay distinct), (2) Tier 1 returns an explicit empty array (it is instructed to when nothing fits), (3) Tier 1 exhausts its correction retries — which subsumes "the chosen skills' pre-conditions cannot hold from the current state", since `parse_sequence` rejects that expansion and feeds the reason back.
- **Sequence checks** (`agent/fast/sequence.py`) apply to ordinary actions and loop bodies. They check state, binding fields, location freshness and spatial qualifiers at entry and across iterations. A possibly empty loop cannot guarantee effects of its body.
- **Before the first step**, a named top-level `track_detect` can trigger one home attempt and a scan per distinct target to cache fallback positions. A standalone `track_grasp` does not trigger this scan. Ordinary dispatch invalidates stale locations before the call and records effects on success.
- **Runtime re-planning** checks for observations contradicting preconditions, including within loops. Unknown state alone does not trigger it. Each callback attempt consumes one unit of `max_replans`, including failures and empty results. Those retain the existing plan. Success replaces the remaining plan and clears old bindings, scan results and tracking retry targets. The planner and access checks use the refreshed scene. Replacement plans must still satisfy the original task's spatial `grounding` (`reference` and `relation`). Recall still scores the original request.

Distilling a successful Tier 2 sequence back into a SKILL.md is **not implemented**; today a new skill is authored by hand (see the architecture guide's two-tier planning section).

### Execution Trace & Replay

`TraceRail` (`jiuwensymbiosis/agent/trace.py`) records an `ExecutionTrace` when `modules.tracing.enabled` is set (default off). Stepagent emits invocation events through `agent.invoke()`. Fastagent opens the invocation after planning and validation, then closes the invocation, Core task session and Agent. The host owns hardware cleanup.

- Per tool-call step: `tool_name`, `input_params`, `output_summary`, `success`/`error`, `duration_s`, an `observation` snapshot (pose/joints/extra, no raw arrays), and an optional saved `frame_path`.
- Rail events pushed via the `TraceEventSink` interface: SafetyRail rejections, RecoveryRail recovery (with real `home_ok`/`released_ok`), VisualFeedbackRail frame injections.
- `WARNING`+ log lines from `modules.tracing.capture_loggers` (default `["jiuwensymbiosis"]`) captured via `TraceLogHandler` — no business-code changes.

On invoke completion, TraceRail writes `{run_token}.json` under `modules.tracing.dir` (default `<workspace>/traces`). The token includes the sanitized conversation ID, timestamp, microseconds and process ID. With `modules.tracing.save_frames=True`, the same token identifies the `frames/{run_token}/` subdirectory. The initial frame and saved step frames share `modules.tracing.max_frames`. The separate `modules.tracing.max_entries` limit caps the number of recorded steps.

`jiuwensymbiosis-replay <trace.json>` produces HTML by default. Add `--open` for a browser or `--text` for a terminal timeline. Visual feedback and tracing share the saved frame for a step. Set `modules.tracing.console=True` for live progress.

### Hardware Adapter Pattern

`scripts/new_adapter` generates six Python files under `jiuwensymbiosis/adapters/<name>/` and a separate `configs/<name>/default.yaml`.

1. `config.py` — `@dataclass` with `from_yaml()`/`from_dict()`
2. `lowlevel.py` — Driver implementing the **capability-sliced** Protocols in `env/protocol.py`: `RobotDriver` is only `close()`, and a body implements the slices matching what it declares — `CartesianDriver` / `JointDriver` / `NamedJointDriver` / `ServoDriver` / `BaseDriver` / `ContinuousBaseDriver` / `LifterDriver` / `WaistDriver` / `DualArmDriver` / `CameraDriver` / `SuctionDriver` / `GripperDriver` / `VisionDriver`. A mobile dual-arm body owes nothing to the single-arm Cartesian contract.
3. `env.py` — `BaseRobotEnv` subclass: `capabilities` frozenset, `connect`/`disconnect`/`home`/`get_observation`, expose `home_pose`/`tool_offset_mm` plus whichever SafetyRail envelopes the hardware can actually state (`z_min_safe`/`workspace_bounds`/`joint_limits`/`base_step_limits`/`lift_limits`/`waist_step_limit_rad`; each defaults to `None` = unchecked, a present `joint_limits` mapping also skips joints whose keys are missing, and a non-`None` but malformed or non-finite value is refused fail-closed rather than skipped), and `holding_payload` if the body can carry something
4. `api.py` — Subclasses `BaseRobotApi` (the mixin layer is gone); every action is an explicit `@implements(SPEC)` method, forwarding to `api/defaults.py` where the body adds nothing; overrides geometry-specific methods, implements vision methods. A body whose end effector has no measured grasp channel must declare `trust_command_grasp = True` here — under fastagent a close command alone does not establish `payload.held` and unknown evidence fails closed (grasp-evidence section of the adapter reference)
5. `__init__.py` — package exports
6. `session.py` — `make_builder(cfg_cls, env_cls, api_cls, ...)` one-liner; `api_kwargs_from_cfg` accepts a declarative list (`["cfg_attr"` or `"cfg_attr:api_kwarg"`, dotted paths OK) so same/near-named cfg→Api field mapping needs no hand-written extractor. `managed_detector=True` injects a Session-owned HTTP client; `make_detector_sidecar()` provides a managed local model subprocess only for `detector.mode: local`.
   For Runtime/official CLI admission, pass `resource_keys(cfg)` identifying the physical command endpoint. The builder exposes `.config_factory` and `.resource_keys`; common admission adds cameras and spawned detectors. An explicit `physical_device_id` supplements derived identities. Builders do not acquire locks themselves. Drivers/Env must propagate cleanup errors and retain failed handles; constructors with unconfirmed rollback raise `HardwareCleanupError` (`agent.lifecycle`).

Joint targets must be finite real numbers. Booleans and numeric strings are rejected before dispatch.
Indexed joint drivers pair `get_angles()` with `move_joint_blocking(q)`. Declare every joint once in `joint_names` in driver order. Partial commands and the legacy fallback to `joint_limits` keys both require complete finite readback.
Named drivers pair `get_joint_positions()` with `move_joints_blocking(targets)`. Cruzr requires fresh feedback to confirm arrival once a state stream has been observed. An open-loop result cannot confirm arrival. The `joint_ik` transport uses `read_arm_joints()` and `send_arm_joints()`.

The manual template includes `templates/xxx_adapter/config_template.yaml`. Optional calibration support belongs in `jiuwensymbiosis/calibration/adapters/<name>.py` with `CALIBRATION_ADAPTER_SPEC`.

Run `scripts/validate_adapter.py` for structural checks and `scripts/smoke_test_adapter.py --module <adapter>` for stub calls and JSON serialization. Actions without safe defaults can be skipped. Serializable business failures such as `ok=False` can pass smoke checks. Test the generator with `python -m pytest tests/integration/test_new_adapter.py`.

### Hand Guiding (release torque so a human can pose the arm)

`HandGuidingDriver` (`env/protocol.py`) is an **optional** driver protocol, sibling to
`SuctionDriver` / `GripperDriver`: `hand_guiding(*, include_end_effector=False)` returns a
context manager that drops torque on entry and restores it on exit. Restoring must
resynchronise the motion targets with where the human actually left the robot **before**
re-energising, or the servos snap back to the pre-release goal; failing that raises
`HandGuidingRecoveryError` (the one failure the operator has to react to physically).

`include_end_effector=False` releases the arm only — calibration teaching relies on it to keep
the board clamped in the gripper. `True` releases everything, so whatever it holds will drop.

Consumers probe support with `isinstance(env.low_level, HandGuidingDriver)`, never by body
name. `So101Env.hand_guiding()` is a convenience passthrough. Calibration's own
`ManualGuidance` / `GuidanceHold` ports (`calibration/domain/ports.py`) stay
calibration-owned and delegate down to this driver protocol — the Env deliberately does **not**
satisfy them (`tests/unit_tests/calibration/test_adapter_conformance.py`).

### Hand-Eye Calibration Subsystem

`jiuwensymbiosis/calibration/` is a layered, body-agnostic subsystem consumed by both the
CLI (`scripts/calibrate/`) and the workbench calibration wizard. Dependency direction is
one-way: calibration may import core, core must not import calibration (the core source
guard is `tests/unit_tests/calibration/test_dependency_direction.py`). The workbench lives
outside the core package and must keep calibration imports lazy; this is checked in
`tests/gui/workbench/components/test_import_boundaries.py`.

```
domain/       models · ports (hardware Protocols) · solver · quality · trajectory
workflows/    collect → execute → publication / replay / preflight / profile
artifacts/    self-describing waypoint + station archives; artifact publication
adapters/     per-body wrappers exposing CALIBRATION_ADAPTER_SPEC
integration/  adapter discovery (by naming convention) + reload-smoke validator
```

Three entry points, all headless (they log; they never print or prompt except through an
injectable `prompt_fn`): `collect_waypoints` / `execute_calibration` / `replay_calibration`.

**Publication is fail-closed**: only ACCEPT *plus* a reload smoke test through the adapter's
own runtime loader publishes a formal schema-2 artifact. Anything else lands in a
`.candidate.json` REVIEW report that the runtime loader will not load. Never hand-promote a
candidate — that bypasses both the quality gates and the loader round-trip.

Adding a body to calibration = one wrapper module under `calibration/adapters/` exposing
`CALIBRATION_ADAPTER_SPEC`, plus (for the workbench wizard) one entry in
`jiuwensymbiosis_gui/workbench/data/calibration_profiles.yaml` declaring its trajectory space
and calibration-time limit relaxations.

### Visual Perception Pipeline

Detection deployment is explicit in `perception/config.py`: `detector.mode` is `remote`,
`local`, or `disabled` (default). Remote mode calls the configured HTTP service and
never loads model weights or spawns a process. Local mode optionally starts
GroundingDINO + SAM2 through `perception/detector_sidecar.py`. Use “HTTP inference service”
for the service in general; “sidecar” means only the Session-owned local subprocess.
A manually started localhost server is externally managed and uses remote mode. Official adapter builders
inject one managed callable detector client per `RobotSession`; the session owns its
cleanup and any local process, never the external server. Maintenance with
`include_sidecars=False` registers only the detector client's cleanup (starters an adapter's
`decorate` adds, such as Piper's gripper stop on cancel, remain): no model startup, credentials
resolution or network call until an explicit inference request.

The body-agnostic `perception/` package provides `create_detector_client()`,
`vision.detect_and_centroid()`, `vision.apply_xy_correction()`, `object_geometry`
(mask → 3D extent), and `scene3d` (detect → centroid → project → correct → geometry).
The legacy `init_detector(url)` and old `api_servers` configuration remain migration
entry points. Inference failures carry stable error codes and must never become an
empty successful detection. Capture age is checked across remote inference.

Speech uses independent `voice.asr` and `voice.tts` backend settings: remote HTTP,
explicit optional FunASR/ChatTTS, or disabled/null defaults. Capture and playback stay
on the Agent host. This host need not be on the robot: hardware adapters keep their
serial/USB/CAN/ROS/HTTP links. Remote client extras do not require model Torch; the
optional SO-101 LeRobot dependency still does. See
[remote inference](docs/zh/how-to/remote-inference.md) and
[server deployment](deploy/inference/README.md). MCP is outside this implementation.

### Workspace Resolution

Direct Agent builds resolve the workspace in this order — explicit `workspace` arg > `$JIUWENSYMBIOSIS_WORKSPACE` env var > `~/.jiuwensymbiosis/settings.json` > `~/.jiuwensymbiosis/{session.name}_workspace/`

Runtime bindings and the workbench default to `~/.jiuwensymbiosis/gui_workspace/`. Each workspace stores jobs in `runtime/jobs.sqlite3` and previews in `runtime/frames/`. Optional execution traces use `traces/` unless overridden.

Spatial evidence CLI: `jiuwensymbiosis-memory --help` (scripts/spatial). Run `pytest tests/unit_tests/spatial_memory` for the evidence contracts and Genesis capture adapter.

## Source Tree Layout

```
jiuwensymbiosis/          # Main package
  agent/                  # RobotSession, build_robot_agent, RobotAgentConfig, ModelSpec,
                          #   mock_model.py (build_mock_model, --mock)
    fast/                 # Two-tier planner, sequence validator, runner
    harness/              # Local single-robot orchestration, skill rail and result contract
    abstractions.py       # Core backend bindings
    logging_bridge.py     # Upstream logging configuration
    outcome.py            # Collect final measurements and evaluate the requested checks
    truth_evidence.py     # Bind simulation scenes and read entities from one snapshot
  api/                    # BaseRobotApi, actions.py (shared ActionSpec vocabulary),
                          #   decorators.py (ActionSpec + ToolMeta), @implements,
                          #   defaults.py (generic forwarders and motion feedback), reachability.py (planning-time judge),
                          #   state.py (state vocabulary), memory.py (ExecutionMemory), world_state.py
    outcome_spec.py       # Parse final conditions and check evidence support
    outcome_result.py     # TaskOutcome and per-check results
  env/                    # BaseRobotEnv, MockArmEnv, KNOWN_CAPABILITIES, protocol.py (driver Protocols)
    final_state.py        # Optional FinalStateProvider and TruthReader protocols
    joints.py             # Joint target validation shared by SafetyRail, Env and adapters
  tools/                  # build_robot_tools, RobotControlTool, InProcessCodeTool
    dispatch.py           # Task-local action dispatch and recovery state
  rails/                  # SafetyRail, RecoveryRail, VisualFeedbackRail, DiagnosisRail, StepReachRail
  skills/                 # Built-in SKILL.md files, registry.py, gating.py and recall.py
  spatial/                # Immutable survey evidence, offline reconstruction and inspection
  perception/             # Body-agnostic vision: frame, calibration, object_geometry, scene3d
  motion/                 # Body-agnostic motion: base_goal, approach, diff_drive, dual_arm, lift
  kinematics/             # URDF chains, forward/inverse kinematics, reachability and self-collision
  ros2/                   # One-shot and persistent ROS 2 worker communication
  trace_feedback/         # Offline trace clustering, failure reports and skill patch proposals
  gui/                    # Legacy command shim forwarding to jiuwensymbiosis_gui
  simulators/             # MuJoCo OpenGL, Genesis Rasterizer and Nyx previews, assets, runtime and workers,
                          #   material repair/baking (rules declared per root in assets.yaml), occupancy export,
                          #   generic robot-model preparation and loaded-collision admission
    genesis/exploration/  # Head-camera RGB-D evidence capture
    common/protocol.py    # Parent/worker request/reply contract (standard library only)
    common/reconfigurator.py  # One preview switch: precheck, replace, commit or roll back
  adapters/
    piper/                # Piper 6-DoF reference adapter (6-DoF + gripper + wrist vision)
      arm_model.py        # Piper kinematics model
      can_probe.py        # Decode Piper CAN broadcasts for jiuwensymbiosis-can scan
    so101/                # SO-101 5-DoF arm (gripper + eye-to-hand camera)
    cruzr/                # Cruzr mobile dual-arm (base + lifter + waist + paddle grasp)
    _common/              # Shared adapter building blocks (builder, capability_spec, geometry,
                          #   joint_transport, kinematic_driver, kinematics, lerobot_backend,
                          #   socketcan: read-only SocketCAN discovery, link scan with an
                          #   injected decoder, udev naming rule)
  calibration/            # Body-agnostic hand-eye calibration subsystem (see above)
  runtime/
    bindings.py           # Immutable source-aware config and adapter resource identities
    admission.py          # Session admission and ownership checks
    jobs.py / worker.py   # Headless single-task submission, cancellation and cleanup
    session_cleanup.py    # Teardown protocol (wait for in-flight work, disconnect, retry) shared with the GUI chat
    log_capture.py        # Credential-redacting log capture with a bounded tail, shared with the GUI chat
    resources.py          # Local process/file-lock admission and conservative recovery records
    events.py / store.py / artifacts.py  # Facts, durable cursor reads and bounded previews
  serving/                # Vision and speech inference servers
  voice/                  # Voice loop: wake word, ASR, TTS (--voice in run_task)
  contracts.py            # Action result shapes + the spatial-relation set. Owned by no layer
                          #   (api/ promises them, perception/ + motion/ build them) and imports
                          #   nothing, so neither side depends on the other. Keep it dependency-free.
  limits.py               # Defaults a rail and a host form share (DEFAULT_MAX_STEP_MM), so reading one
                          #   loads no rail or openjiuwen. Dependency-free like contracts.py.
  _cancel_context.py      # Task-local cancellation signal shared by execution and recovery
  introspect.py           # Machine-readable actions / skills / state views (the CLI's backend)
  utils/                  # proxy hygiene (proxy.py), centralised logging (logging.py), geometry
jiuwensymbiosis_gui/      # GUI launcher, plugin contract, and existing workbench
  __main__.py / launcher.py / plugin.py / startup.py
  workbench/              # NiceGUI application, pages, engines, data, and assets
    chat_engine.py        # Conversation turns under a maintenance lease
    run_engine.py         # Runtime bindings, job submission and event polling
configs/{piper,so101,cruzr}/  # Per-body YAML; the top-level `adapter:` key picks the session builder
templates/xxx_adapter/    # Adapter skeleton for new hardware
tests/
  unit_tests/             # Core/domain tests; mirrors jiuwensymbiosis package structure
  gui/                    # Launcher and workbench GUI tests (requires .[gui] for page collection)
  mocks/                  # API, dual-arm, detector and scene test doubles
  integration/            # Offline generator tests and suites requiring hardware or a GPU
scripts/spatial/             # Capture, replay and inspect survey evidence
tests/unit_tests/spatial_memory/  # Evidence, reconstruction and capture contracts
scripts/validate_adapter.py  # Static compatibility checker for new adapters
scripts/smoke_test_adapter.py # Runtime calls with safe arguments and a stub driver
examples/                 # Runnable demo (run_task — generic runner)
docs/                     # Diátaxis docs: zh/en tutorial, how-to, reference, explanation
design/                   # Internal design and migration records
Makefile                  # check / fix / format / lint / type-check / test targets (conda env "jiuwensymbiosis" by default)
```

## Instruction Priority

- Follow system, tool, and user instructions first, then this file, then
  module-local docs.
- Before changing behavior, inspect the touched module, its exported
  surface in `__init__.py`, and nearby tests/examples.
- Prefer small, targeted diffs. Do not refactor unrelated areas
  opportunistically.

## More Detail

Topic-scoped rules (short, hard, path-gated) live in `.claude/rules/`;
deep reference manuals (longer, on-demand) live in `.claude/skills/`.
Both are listed in `CLAUDE.md` under "Rules & Skills Index".

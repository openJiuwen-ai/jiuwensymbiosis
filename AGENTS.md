# AGENTS.md

Shared instructions for AI coding assistants working in `jiuwensymbiosis`.
Keep this file cross-tool (Cursor / Copilot / Claude all read it). Prefer
nearby code and tests over assumptions.

`pyproject.toml` is the canonical source of truth for Python/tooling
settings. `CLAUDE.md` imports this file (`@AGENTS.md`) and adds
Claude-specific pointers only.

## Project Overview

JiuwenSymbiosis is an embodied agent framework built on `openjiuwen` for robotics. It provides hardware-agnostic tools, safety policies, and multi-agent collaboration. The core design principle is **a shared action vocabulary (ActionSpec) + capability gating**: a single codebase adapts to different robot form factors (6-DoF arm, mobile dual-arm, suction cup, gripper) through one contract per action and per-body `@implements` bindings — new hardware only needs a YAML config + 6 adapter files.

## Build & Test Commands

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
pip install -e ".[gui]"                                    # + 图形界面 (NiceGUI, 浏览器模式)

# Run tests (make test defaults to core; GUI tests are selected explicitly)
pytest tests/unit_tests/                                   # core/domain tests (no hardware/GPU)
pytest tests/gui/                                          # GUI tests (install .[dev,gui]; no hardware)
pytest -m integration                                      # integration tests (needs hardware/GPU)
pytest tests/unit_tests/agent/test_builder.py              # single test file
pytest -k "test_capabilities"                              # filter by test name

# Validate a hardware adapter
python scripts/validate_adapter.py --module jiuwensymbiosis.adapters.my_robot

# Run a task (generic runner; robot = --config's adapter: field, task = --query).
# mock mode: no hardware, no real LLM (piper only; implies --stepagent).
python examples/run_task.py --config configs/piper/piper.yaml --mock --query "<任务>"
# CLI entry point (after pip install)
jiuwensymbiosis-run --config configs/piper/piper.yaml --mock --query "<任务>"

# Introspection — the machine-readable view a planner / coding agent reads
# instead of adapter source or SKILL.md prose (see the architecture guide's two-tier planning section, docs/zh/explanation/architecture.md)
jiuwensymbiosis-actions --vocabulary [--json]                       # the SHARED action vocabulary (no robot)
jiuwensymbiosis-actions --config configs/cruzr/cruzr.yaml [--json]  # that vocabulary, gated to one body
jiuwensymbiosis-actions --mock-dual-arm [--json]                    # offline mock dual-arm contracts (no hardware)
jiuwensymbiosis-skills  [--json]                                    # skill library + contracts
jiuwensymbiosis-skills  --recall "task" [--recall-k N] [--config YAML] [--json]  # lexical shortlist; k defaults to execution.fastagent.recall.k
jiuwensymbiosis-state   --config configs/cruzr/cruzr.yaml [--json]  # live world state (connects!)
# `--mock-dual-arm` is a controlled exception for this one offline dual-arm body.
# It cannot be combined with `--config` or `--vocabulary`. Use it to read that
# body's action contracts when no hardware is attached; the command builds an
# in-memory session and does not connect it. If another offline body of this
# kind is added, fold the choice into a generic body selector. Do not add
# another boolean flag.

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
#   --special-ops authorizes track_detect / track_grasp. A workflow of only those ops skips
#   the four-field contract comparison and reparse schema-checks only. Ordinary steps in a
#   mixed workflow are still compared on requires / provides / invalidates /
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
#   lease owned by AppHost and runs each sentence as a stepagent turn (tool mode, skills
#   off, CHAT_PROMPT_TEMPLATE, StepReachRail capped by gui.chat_max_step_mm). Ending it,
#   leaving the page, an idle yield to a run, or quitting releases the arm; a dropped
#   browser connection does not, and a reopened page re-attaches (the last page to attach
#   shows it; earlier pages stop taking input). A documented controlled
#   exception to Runtime single tasks (docs/*/how-to/add-gui.md); it shares
#   runtime/log_capture.py and runtime/session_cleanup.py with the worker.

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

- `configure_logging(level="INFO", *, log_dir=None, openjiuwen_level=None)` — idempotent setup on `jiuwensymbiosis` and `jiuwensymbiosis_gui`, sharing one stderr handler and one optional rotating `<log_dir>/jiuwensymbiosis.log` (5 MB / 3 backups). Both namespace roots have `propagate=False`; logger and handler thresholds enforce Symbiosis severity. Root level/handlers and foreign handlers remain untouched. Collectors (including pytest `caplog`) attach directly to the framework namespaces. File preparation failure preserves prior policy; old-file cleanup errors are reported after the new configuration is active and retried on the next call. An explicit upstream level also configures the plain `openjiuwen.*` namespace and its separate console fallback; omitted/null settings leave them untouched.
- `RobotAgentConfig.logging.configure()` applies both levels; official hosts call it before connection/planning via `prepare_session`, with builder/fast-runner fallbacks. `logging.level` defaults to INFO; `logging.openjiuwen_level` defaults to None: omission/null preserves current upstream policy, including host configuration or a prior explicit override. Importing the package does not apply an upstream logging policy. An explicit level controls upstream console and files together, after entry-point configuration; NOTSET is an explicit level, not a request to leave upstream untouched. `_openjiuwen_logging.py` uses only public `get_log_config_snapshot()` / `configure_log_config()` APIs, unifying logger and sink levels while preserving backend, formats, destinations and rotation. A changed upstream configuration may reopen its files; identical settings skip the reset. Later explicit upstream configuration wins until an explicit upstream level is reapplied through Symbiosis. The former console-only `openjiuwen_console_level` field is no longer accepted.
- `get_logger(name=None)` is a thin alias over `logging.getLogger`; new code should use it. Existing `logging.getLogger(__name__)` inside either framework namespace already reaches the shared handlers; business code must not invoke handlers directly or configure root. Standalone entry points use stable namespace names instead of `__main__`. Calibration loggers use `jiuwensymbiosis.calibration.*`, task CLI uses `jiuwensymbiosis.cli.run_task`. Context, full plans, tool parameters/results and servo ticks belong at DEBUG; INFO carries progress summaries. CLI `--debug` only changes Symbiosis verbosity. CLI checks for a missing query before initializing logging; adapter import failures still reach the configured log file. Successful fastagent results without text produce a stdout step-count summary; voice commands print/speak it once. Compatibility notes are in the [English logging guide](docs/en/how-to/configure-logging.md#compatibility-and-migration) and [Chinese logging guide](docs/zh/how-to/configure-logging.md#兼容性与迁移).
- Piper `commands.log` has its own shared DEBUG FileHandler, released by the last owning driver on close. It restores its logger-level override without overwriting subsequent external changes; failed cleanup is retained for retry. The driver must not reconfigure root. `JIUWEN_PIPER_CMD_LOG=0` also detaches an existing command handler; directory comes from `agent.logging.motion_dir` (default `./jiuwen_motion_log`).
- `TraceLogHandler` forwards WARNING+ from `modules.tracing.capture_loggers` (default `["jiuwensymbiosis"]`) into the active execution trace. Trace console summaries use normal logging; structured trace payloads remain independent of text-log verbosity.

## Architecture: Layered Capability-Gated Design

The framework has 7 layers, with data flowing top-down for commands and bottom-up for observations:

```
Agent Layer       RobotSession + build_robot_agent() + RobotAgentConfig
Safety Rails      SafetyRail / RecoveryRail / VisualFeedbackRail / SkillUseRail (tool-call / model-call hooks); TraceRail (parallel, optional)
Tool Layer        build_robot_tools(api) | RobotControlTool(api) | InProcessCodeTool
Skill Layer       SKILL.md docs (visual_pick, visual_place, transport) — SkillUseRail (tool path) / plan_task (fast path)
API Layer         ActionSpec vocabulary (api/actions.py) + mixins implementing it (@implements)
Env Layer         BaseRobotEnv — the hardware contract (connect/disconnect/observe).
                  Also the hardware-free mobile dual-arm body: env/mock_dual_arm.py.
                  MockArmEnv is the separate in-memory arm.
Hardware Layer    XxxDriver — adapter author's main work (serial/CAN/socket)
```

`env/` remains the hardware contract (`BaseRobotEnv`, driver protocols). `MockArmEnv` is the in-memory arm used by `--mock`. The hardware-free mobile dual-arm body is `env/mock_dual_arm.py`. That module depends on the env base classes, on `api` (the action vocabulary and `BaseRobotApi`), on `perception.frame` (`CameraFrame`), and on `utils.geometry` (`make_transform`). The reverse dependency stops at this module: `mock_dual_arm.py` may import `api`, and no other `env` module may. No `env` module, including `mock_dual_arm.py`, may import an adapter or `agent`. `build_mock_dual_arm_session` in `jiuwensymbiosis.env` is a plain function, not a Builder with `from_yaml` / `from_dict`. It returns an in-memory session with no config. The session is disconnected until `connect()` or `with`; motion and sensing before that raise. `MockDualArmSession` is not `RobotSession`. `describe()` supplies `name`, `effective_capabilities`, and `base_motion`, which `build_robot_agent` reads from a `RobotSession`. `MockDualArmSession` is not a supported builder input (no `globals_provider` or `attach_trace_rail`). Wrap the pieces as `RobotSession(env, api, name="mock_dual_arm")` before an agent uses them.

### Key Architectural Patterns

**Shared Action Vocabulary**: an action's contract — name, capability gate, params, result shape, pre-conditions and effects — is declared **once** in `api/actions.py` as an `ActionSpec`; a body supplies only an *implementation* via `@implements(SPEC)`. So the same action name means the same thing on every robot, and a plan or SKILL.md written for one body is meaningful on the next. There is no second way in: bring-up, calibration and debug views are not actions — they are plain methods driven from `scripts/`. `jiuwensymbiosis-actions --vocabulary` prints the whole vocabulary; `--config <yaml>` prints the subset one body's capabilities admit.

**Capability Gating**: Tools are emitted only for `api.capabilities ∩ env.capabilities`. Env declares what hardware can do (manual `frozenset`); Api derives capabilities from the actions it implements, plus any `capability` class attr for a marker capability no action advertises (automatic). `build_robot_tools(api, env=env)` enforces the intersection — an action whose capability isn't in env simply doesn't become an LLM tool. The capability comes from the action's own `ActionSpec`, never from whichever class declares the method.

**Defaults & Components** (the mixin layer is gone): an action whose implementation is one line of delegation to an Env verb is a plain function in `api/defaults.py` that the adapter calls explicitly — `@implements(GOTO_XYZR)` then `return defaults.goto_xyzr(self, ...)` — so no base class is involved and the MRO stays flat. There is **no `api/components.py` and no held-component class** any more: the shared 3-D sensing and the base-approach loops are `api`-first functions in `perception/scene3d.py` (`locate_for_grasp` / `locate_for_place` / `analyze_scene`) and `motion/approach.py` (`search_target` / `approach_for_grasp` / `approach_for_place`), each resolving its own body hooks off the api it is handed (`detector_seg_fn`, `base_driver`, `grab_calibrated_frame`, …). The sensing *state* those loops read and write (`last_detection` / `last_surface`) lives on `BaseRobotApi` behind properties, and `api/memory.py`'s `ExecutionMemory` owns freshness across actions (an action that stales locations clears the cache through `invalidate_sensing_cache`). `Reachability` (`api/reachability.py`) is not an action provider at all — it is a planning-time judge the planner reads directly (`check_reachable` / `describe_reach`), gated by the *derived* capability `planning.reachability` (body holds a judge AND env ships the URDF). The vendor-specific vision work has no default and is implemented per adapter on top of `perception/vision.py` (`detect_and_centroid`, `apply_xy_correction`, `default_get_grasp_info_simple`, `default_pixel_to_base_xyz`). `open_access` / `close_access` live in `api/defaults.py` but are not successful forwarders: declaring `manipulation.access` declares a real open/close mechanism, and the generic default fails closed (`ok=False`, `reason="no mechanism"`) and opens nothing. The body must override it. The in-memory latch is only on the mock.

**One contract, one carrier, one decorator**: `ActionSpec` (declared in `api/decorators.py`, next to the carrier) is what an action IS; `ToolMeta` is what `@implements(SPEC)` pins to a method — that spec plus `input_params`, the call schema derived from *this body's* signature. `ToolMeta` **holds** its spec instead of copying it, so the contract fields exist in one place and a planner cannot read a different answer from the vocabulary. `build_robot_tools` walks the MRO, finds the decorated methods, binds them, and wraps them as openjiuwen `LocalFunction` tools.

There is no second decorator for "a tool only this body has". Both agent paths build their tool list with `planner_only=True`, so such a tool was never reachable by anything but a hand-written script — which is what bring-up, calibration and debug views should be (a plain method plus something under `scripts/`). If a body genuinely needs one, decide first **how it becomes reachable**.

**Planning Contract** (what makes a body plannable, not just callable): beyond the call schema, every action carries `returns` (result-field JSON Schema, auto-derived from a `TypedDict` return annotation), `requires` / `provides` / `invalidates` (robot self-state, over the closed vocabulary in `api/state.py:KNOWN_STATE_TOKENS`), and `produces_location` / `consumes_location` / `invalidates_locations` (per-referent location freshness — an action that moves the base stales every prior sensed position). `SkillSpec` + SKILL.md frontmatter carry the same fields, because **a skill is a compound action** and both planning tiers share one reasoning machine. The contract never encodes an order; it states pre-conditions and effects so a planner can *derive* one, and `parse_sequence` accepts any permutation whose pre-conditions hold. `WorldState.snapshot(session)` reports the same vocabulary at runtime (observation overrides belief; an absent token means *unknown*, never *false*). Full manual: the architecture guide's two-tier planning section (`docs/zh/explanation/architecture.md`).

**Two Tool Strategies** (can coexist):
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

1. **SafetyRail** — Pre-motion boundary check, with the watch set **derived from declared capabilities** (plus a small always-watched set) rather than only hard-coded tool names: `motion.cartesian` → Z floor (`z_min_safe`) + XY workspace bounds on `goto_xyzr`/`goto_pose`/`move_direction` (relative `move_direction` is resolved to one absolute target from a single flange sample and `api.flange_to_tip`, then checked against the same envelope; that same target is handed to the action only through `defaults.move_direction` (or an explicit `resolved_target=`); an unreadable pose (including a converter or shape error) is refused; `flange_to_tip` defaults to an orientation-aware conversion of `tool_offset_mm` (local +Z into the base frame; a hanging tool with rx=180/ry=0 is still `z - tool_offset_mm`). `watch_tools`, when given, replaces the derived set entirely — an empty set watches nothing, and leaving `move_direction` out disables its rail-side absolute envelope check); `motion.joint` → joint soft limits on `move_joint(q)` (`joint_limits`, unit = env's `move_joint` convention); `motion.base` → per-command translation/turn caps (`base_step_limits`) on `navigate_relative`/`rotate_base`/`drive_arc`; `motion.lift` → `lift_limits` on `set_lift_pose`; `motion.waist` → `waist_step_limit_rad` on `turn_waist`. Every envelope property defaults to `None` = **no range check** (type/finite checks still run); a non-`None` but malformed or non-finite value is refused (fail-closed), not degraded to a skip. Declaring a capability never invents a limit the hardware never stated. A present `joint_limits` mapping still skips any joint whose key is missing (URDF-derived maps only include joints that declared `<limit>`). When dispatched through the callback chain (`before_tool_call`), rejects with openjiuwen's `AbortError` (cause `SafetyViolationError`, still a `ValueError` subclass; per-failure message: missing q / wrong type / length mismatch / non-finite / out of range) so the tool body is skipped and the LLM can self-correct; direct `validate_motion`/`validate_pose` callers receive the `SafetyViolationError` itself.
2. **RecoveryRail** — On a motion, grasp, or manipulation failure, auto-homes + releases the end-effector to return to a safe state. The release step goes through a generic `release_effector()` hook; a confirmed payload suppresses only the release, and homing still runs (preferring the payload-aware `recovery_home()` hook when the body provides one). A confirmed payload is preserved only for a `motion` tag.
3. **VisualFeedbackRail** — Captures a camera frame after every motion, grasp, or manipulation action, and injects it into agent context for VLM result verification.
4. **DiagnosisRail** — Online failure-feedback (Trace Feedback Loop P1): after a failed step, stages a compact diagnosis (current params + relevant recent history + system state) and flushes it into the next LLM turn via `before_model_call`; gated by `modules.diagnosis.enabled` (requires `modules.tracing.enabled`). Lives in `jiuwensymbiosis/rails/diagnosis.py`.
5. **SkillUseRail** — Loads built-in `SKILL.md` docs and appends `RobotControlTool`; attached only when `RobotAgentConfig.modules.skills.enabled=True`. (`rails/__init__.py` re-exports SafetyRail / RecoveryRail / VisualFeedbackRail / DiagnosisRail / StepReachRail; `SkillUseRail` comes from openjiuwen, re-exported via `agent/abstractions.py` and attached in `agent/builder.py`.)

Note: `TraceRail` (see "Execution Trace & Replay" below) is another parallel rail that lives in `jiuwensymbiosis/agent/trace.py` — **not** under `rails/` — and is gated by `modules.tracing.enabled` rather than a safety flag.

Note: `StepReachRail` (`rails/step_reach.py`) caps how far one `goto_xyzr` / `goto_pose` / `move_direction` call may move the tip (350 mm by default; the workbench reads `gui.chat_max_step_mm`). It is exported from `rails/` but not attached by the builder: only the workbench 「对话」 page adds it through `extra_rails`, because conversational targets come from free text while card-task targets are taught. It complements SafetyRail (is this point legal?) by asking how far it is from the current pose. Joint-space motion (`move_joint`, `move_named_joint`) is not capped by it; SafetyRail checks it against joint soft limits only when the body declares `joint_limits`.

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

`agent/fast/planner.py:plan_task` turns a task into one flat action sequence, then `run_sequence` executes it with **no per-step LLM call**:

- **Tier 1 — skill composition** (`compile_sequence`): given the world state and the capability-filtered skill library, pick the skills *and* expand their workflows into a flat sequence in **one** inference. The happy path therefore costs exactly one LLM round trip. Recall (`agent/fast/recall.py`, one `RecallPolicy`) runs after the capability gate. The score is best-field skill-side coverage `|Q ∩ F| / |F|`, with default floor `min_score` 0.005 (not a percentage of the query). When more skills survive the gate than `execution.fastagent.recall.k` (default 8), `plan_task` keeps that lexical shortlist. A smaller gated library is passed through whole, including skills under the floor. `recall.enabled: false` disables the cut.
- **Tier 2 — action composition** (`compose_actions`): no SKILL.md at all — derive a sequence from the action contracts (`requires`/`provides`/location freshness) alone. It takes over on decidable conditions, never on the model's say-so: (1) nothing is offered to Tier 1 — the library is empty, the capability gate removed every skill, or recall kept nothing (those three reasons stay distinct), (2) Tier 1 returns an explicit empty array (it is instructed to when nothing fits), (3) Tier 1 exhausts its correction retries — which subsumes "the chosen skills' pre-conditions cannot hold from the current state", since `parse_sequence` rejects that expansion and feeds the reason back.
- **`parse_sequence`** (`agent/fast/sequence.py`) is the safety net between them: it simulates the state forward, checks `requires ⊆ state`, validates every `<bind>.field` against the producing op's `returns`, and names *which action would produce* a missing pre-condition so the compiler's retry loop can self-correct. It rejects unmet pre-conditions, **not** orderings — any permutation that type-checks is accepted.
- **Runtime re-planning** (`runner.py`): before each step the runner re-measures `WorldState` and re-plans (capped by `max_replans`) when the world *contradicts* the next step's pre-conditions. Contradiction, not absence — a body that cannot report a token is ignorant, not falsified, and treating ignorance as falsehood would re-plan forever. The model query includes the interruption note; recall scores the original task text only.

Distilling a successful Tier 2 sequence back into a SKILL.md is **not implemented**; today a new skill is authored by hand (see the architecture guide's two-tier planning section).

### Execution Trace & Replay

`TraceRail` (`jiuwensymbiosis/agent/trace.py`) is an optional parallel rail (enabled via `RobotAgentConfig.modules.tracing.enabled`, default **off** for zero overhead) that records each `agent.invoke()` as a structured `ExecutionTrace`:

- Per tool-call step: `tool_name`, `input_params`, `output_summary`, `success`/`error`, `duration_s`, an `observation` snapshot (pose/joints/extra, no raw arrays), and an optional saved `frame_path`.
- Rail events pushed via the `TraceEventSink` interface: SafetyRail rejections, RecoveryRail recovery (with real `home_ok`/`released_ok`), VisualFeedbackRail frame injections.
- `WARNING`+ log lines from `modules.tracing.capture_loggers` (default `["jiuwensymbiosis"]`) captured via `TraceLogHandler` — no business-code changes.

The trace JSON is persisted to `<workspace>/traces/{conversation_id}_{timestamp}_{pid}.json` on invoke completion (one write per run); JPEG frames go to `<workspace>/traces/frames/{run_token}/` (one subdir per invoke, so `step_NNN.jpg` never collides across runs) when `modules.tracing.save_frames=True`. Override the output dir with `modules.tracing.dir` (default `<workspace>/traces`). Cap with `modules.tracing.max_entries` / `modules.tracing.max_frames`. Full config: `modules.tracing.enabled` / `modules.tracing.max_entries` / `modules.tracing.max_frames` / `modules.tracing.save_frames` / `modules.tracing.console` / `modules.tracing.dir` / `modules.tracing.capture_loggers`.

`jiuwensymbiosis-replay <trace.json>` prints a text timeline of steps, rail events, log events, and frame paths. Set `modules.tracing.console=True` for a live one-line-per-step dashboard during the run.

### Hardware Adapter Pattern (7 files)

New robot types follow this pattern under `jiuwensymbiosis/adapters/<name>/`:
1. `config.py` — `@dataclass` with `from_yaml()`/`from_dict()`
2. `lowlevel.py` — Driver implementing the **capability-sliced** Protocols in `env/protocol.py`: `RobotDriver` is only `close()`, and a body implements the slices matching what it declares — `CartesianDriver` / `JointDriver` / `ServoDriver` / `BaseDriver` / `ContinuousBaseDriver` / `LifterDriver` / `WaistDriver` / `DualArmDriver` / `CameraDriver` / `SuctionDriver` / `GripperDriver` / `VisionDriver`. A mobile dual-arm body owes nothing to the single-arm Cartesian contract.
3. `env.py` — `BaseRobotEnv` subclass: `capabilities` frozenset, `connect`/`disconnect`/`get_observation`, expose `home_pose`/`tool_offset_mm` plus whichever SafetyRail envelopes the hardware can actually state (`z_min_safe`/`workspace_bounds`/`joint_limits`/`base_step_limits`/`lift_limits`/`waist_step_limit_rad`; each defaults to `None` = unchecked, a present `joint_limits` mapping also skips joints whose keys are missing, and a non-`None` but malformed or non-finite value is refused fail-closed rather than skipped), and `holding_payload` if the body can carry something
4. `api.py` — Subclasses `BaseRobotApi` (the mixin layer is gone); every action is an explicit `@implements(SPEC)` method, forwarding to `api/defaults.py` where the body adds nothing; overrides geometry-specific methods, implements vision methods. A body whose end effector has no measured grasp channel must declare `trust_command_grasp = True` here — under fastagent a close command alone does not establish `payload.held` and unknown evidence fails closed (grasp-evidence section of the adapter reference)
5. `calibration.py` — Optional hand-eye calibration wrapper exposing `CALIBRATION_ADAPTER_SPEC` (see the calibration section)
6. `session.py` — `make_builder(cfg_cls, env_cls, api_cls, ...)` one-liner; `api_kwargs_from_cfg` accepts a declarative list (`["cfg_attr"` or `"cfg_attr:api_kwarg"`, dotted paths OK) so same/near-named cfg→Api field mapping needs no hand-written extractor. `managed_detector=True` injects a Session-owned HTTP client; `make_detector_sidecar()` provides a managed local model subprocess only for `detector.mode: local`.
   For Runtime/official CLI admission, pass `resource_keys(cfg)` identifying the physical command endpoint. The builder exposes `.config_factory` and `.resource_keys`; common admission adds cameras and spawned detectors. An explicit `physical_device_id` supplements derived identities. Builders do not acquire locks themselves. Drivers/Env must propagate cleanup errors and retain failed handles; constructors with unconfirmed rollback raise `HardwareCleanupError` (`agent.lifecycle`).
7. `config_template.yaml` — YAML template with Chinese annotations

Template at `templates/xxx_adapter/`. Validate statically with `scripts/validate_adapter.py`; smoke-test runtime behavior (every action callable + JSON-serializable, driven by a stub driver) with
`scripts/smoke_test_adapter.py --module <adapter>`.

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
`include_sidecars=False` registers only client cleanup: no model startup, credentials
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

Priority: explicit `workspace` arg > `$JIUWENSYMBIOSIS_WORKSPACE` env var > `~/.jiuwensymbiosis/settings.json` > `~/.jiuwensymbiosis/{session.name}_workspace/`

Spatial evidence CLI: `jiuwensymbiosis-memory --help` (scripts/spatial). Run `pytest tests/unit_tests/spatial_memory` for the evidence contracts and Genesis capture adapter.

## Source Tree Layout

```
jiuwensymbiosis/          # Main package
  agent/                  # RobotSession, build_robot_agent, RobotAgentConfig, ModelSpec,
                          #   mock_model.py (build_mock_model, --mock)
    fast/                 # Two-tier planner (plan_task), sequence validator, runner, skill registry
  api/                    # BaseRobotApi, actions.py (shared ActionSpec vocabulary),
                          #   decorators.py (ActionSpec + ToolMeta), @implements,
                          #   defaults.py (generic forwarders), reachability.py (planning-time judge),
                          #   state.py (state vocabulary), memory.py (ExecutionMemory), world_state.py
  env/                    # BaseRobotEnv, MockArmEnv,
                          #   MockDualArmEnv, MockDualArmApi, MockDualArmSession,
                          #   build_mock_dual_arm_session (offline mobile dual-arm),
                          #   KNOWN_CAPABILITIES, protocol.py (driver Protocols)
  tools/                  # build_robot_tools, RobotControlTool, InProcessCodeTool
  rails/                  # SafetyRail, RecoveryRail, VisualFeedbackRail, DiagnosisRail, StepReachRail
  skills/                 # Built-in SKILL.md files (visual_pick, visual_place, transport)
  spatial/                # Immutable survey evidence, offline reconstruction and inspection
  perception/             # Body-agnostic vision: frame, calibration, object_geometry, scene3d
  motion/                 # Body-agnostic motion: base_goal, approach, diff_drive, dual_arm, lift
  simulators/             # Genesis/Nyx simulator: assets index, scene runtime + worker,
                          #   material repair/baking (rules declared per root in assets.yaml), occupancy export,
                          #   generic robot-model preparation and loaded-collision admission
    genesis/exploration/  # Head-camera RGB-D evidence capture
    common/protocol.py    # Parent/worker request/reply contract (standard library only)
    common/reconfigurator.py  # One preview switch: precheck, replace, commit or roll back
  adapters/
    piper/                # Piper 6-DoF reference adapter (6-DoF + gripper + wrist vision)
    so101/                # SO-101 5-DoF arm (gripper + eye-to-hand camera)
    cruzr/                # Cruzr mobile dual-arm (base + lifter + waist + paddle grasp)
    _common/              # Shared adapter building blocks (builder, capability_spec, geometry,
                          #   joint_transport, kinematic_driver, kinematics, lerobot_backend)
  calibration/            # Body-agnostic hand-eye calibration subsystem (see above)
  runtime/
    bindings.py           # Immutable source-aware config and adapter resource identities
    jobs.py / worker.py   # Headless single-task submission, cancellation and cleanup
    session_cleanup.py    # Teardown protocol (wait for in-flight work, disconnect, retry) shared with the GUI chat
    log_capture.py        # Credential-redacting log capture with a bounded tail, shared with the GUI chat
    resources.py          # Local process/file-lock admission and conservative recovery records
    events.py / store.py / artifacts.py  # Facts, durable cursor reads and bounded previews
  serving/                # Visual perception server subprocess (GroundingDINO + SAM2)
  voice/                  # Voice loop: wake word, ASR, TTS (--voice in run_task)
  contracts.py            # Action result shapes + the spatial-relation set. Owned by no layer
                          #   (api/ promises them, perception/ + motion/ build them) and imports
                          #   nothing, so neither side depends on the other. Keep it dependency-free.
  introspect.py           # Machine-readable actions / skills / state views (the CLI's backend)
  utils/                  # proxy hygiene (proxy.py), centralised logging (logging.py), geometry
jiuwensymbiosis_gui/      # GUI launcher, plugin contract, and existing workbench
  __main__.py / launcher.py / plugin.py / startup.py
  workbench/              # NiceGUI application, pages, engines, data, and assets
configs/{piper,so101,cruzr}/  # Per-body YAML; the top-level `adapter:` key picks the session builder
templates/xxx_adapter/    # Adapter skeleton for new hardware
tests/
  unit_tests/             # Core/domain tests; mirrors jiuwensymbiosis package structure
  gui/                    # Launcher and workbench GUI tests (requires .[gui] for page collection)
  mocks/                  # API, detector, and scene test doubles. Dual-arm Env/Session
                          #   is only a re-export of jiuwensymbiosis/env/mock_dual_arm.py
  integration/            # Hardware/GPU-dependent tests
scripts/spatial/             # Capture, replay and inspect survey evidence
tests/unit_tests/spatial_memory/  # Evidence, reconstruction and capture contracts
scripts/validate_adapter.py  # Static compatibility checker for new adapters
scripts/smoke_test_adapter.py # Runtime smoke test: drive each action with a stub driver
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

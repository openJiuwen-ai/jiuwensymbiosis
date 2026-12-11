# Command-Line Reference

> Category: Reference. Console entry points are defined by `[project.scripts]` in `pyproject.toml`.

## jiuwensymbiosis-run (generic task runner)

```bash
jiuwensymbiosis-run --config configs/cruzr/cruzr.yaml --query "把箱子搬到桌上"
jiuwensymbiosis-run --config configs/piper/piper.yaml   --query "把瓶子放到左边"
```

`--config` is required; the YAML's top-level `adapter:` field selects the robot (`--robot` overrides). Tasks normally come from `--query` (configs do not embed tasks, although the YAML retains an optional `env.cfg.prompt` fallback); startup fails when both are empty. Other common overrides:

| Option | Effect |
|---|---|
| `--robot` | Override the config's `adapter:` field (piper / so101 / cruzr) |
| `--mock` | Piper-only in-memory dry run (`MockArmEnv` + offline model); other robots still go through a real session (see below); implies `--stepagent` |
| `--stepagent` | Force per-step LLM (single-step debugging); default is `fastagent` (compile once, no per-step LLM) |
| `--voice` / `--voice-text` / `--voice-audio-file` / `--voice-once` / `--no-wake` / `--tts` / `--asr-device` | Voice mode |
| `--no-skill` | Disable skill knowledge; fastagent composes actions directly |
| `--mode` | `tool` / `code` / `hybrid` |
| `--no-visual-feedback` | Disable VisualFeedbackRail |
| `--server-url` / `--model` / `--api-key` | Override LLM endpoint/model/key |
| `--max-iter` / `--workspace` / `--debug` | Iteration cap, workspace, log level |

On Piper, `jiuwensymbiosis-run --mock` uses `MockArmEnv` plus an offline model. Other robots still go through a real session (resource admission and connect), and the model remains the offline mock. `--control-hz`/`--servo-step-mm` tune the fastagent real-time servo.

See the [complete agent configuration](agent-config.md) for fields and shared defaults. Fastagent uses skills by default; `--no-skill` selects action composition and keeps the action dispatcher available.
The CLI builds `ModelSpec` from the top-level `model:` block and explicit LLM arguments; Python callers must supply `model_spec`.
`--mode`, `--max-iter`, `--control-hz` and `--servo-step-mm` override YAML only when explicitly supplied.

## piper-pick-demo

```bash
piper-pick-demo --config PATH [--query TEXT | --voice ...] [--mock]
```

Back-compat alias pointing at the same generic `run_task.py` (`jiuwensymbiosis-run`).

## jiuwensymbiosis-replay

```bash
jiuwensymbiosis-replay TRACE_JSON [--open] [--text]
```

Renders a self-contained HTML replay by default and prints its path; `--open` additionally launches the HTML in the
default browser; `--text` outputs a terminal timeline.

## jiuwensymbiosis-gui

```bash
jiuwensymbiosis-gui --list-guis
jiuwensymbiosis-gui --gui workbench --config configs/piper/piper.yaml
python -m jiuwensymbiosis_gui --gui workbench
```

`--gui` selects an installed GUI plugin and defaults to `workbench`; `--list-guis` lists available plugins. `--config`,
`--workspace`, `--host`, `--port`, and `--no-browser` configure the selected app. `--gui-config` passes plugin-specific
settings when that plugin supports them. The launcher loads only the selected plugin's application entry point. Install
that plugin and its documented dependencies in the same Python environment; the `.[gui]` extra supplies the current
workbench's NiceGUI dependencies.

`python -m jiuwensymbiosis.gui` remains as a temporary compatibility shim and forwards to the unified launcher.

## Hand-eye calibration

Installing `.[calib]` provides three entry points:

```bash
jiuwensymbiosis-calibrate-hand-eye --collect-poses OUTPUT --config RUNTIME_YAML [--import-poses INPUT]
jiuwensymbiosis-calibrate-hand-eye --auto WAYPOINT_ARCHIVE --config RUNTIME_YAML --confirm-estop
jiuwensymbiosis-calibrate-hand-eye --replay STATION_ARCHIVE [--config RUNTIME_YAML]
```

`jiuwensymbiosis-calibrate-hand-eye` is the mount-neutral entry point; the camera mount comes from the runtime config or archive and cannot be overridden on the command line. `--collect-poses --import-poses INPUT` connects to no hardware and only normalizes a self-describing waypoint archive into OUTPUT. `jiuwensymbiosis-calibrate-eye-to-hand` runs the same flow but requires `eye_to_hand`. `jiuwensymbiosis-calibrate-eye-in-hand` requires `eye_in_hand` for archive modes (`--collect-poses`, `--replay`, or parameterized `--auto`); other invocations use the legacy Piper wizard and print a compatibility warning.

Exit codes: `0` published (or dry-run passed), `1` execution error, `2` preflight contract failure, `3` only an unloadable REVIEW/candidate report was produced.

The GUI's 「工具 → 手眼标定」 wizard drives these same workflows and additionally generates a printable board PDF and shows live corner detection while teaching; start there for a first calibration.

## Introspection tools (jiuwensymbiosis-actions / -skills / -state)

```bash
jiuwensymbiosis-actions --vocabulary [--json]                       # shared action vocabulary (no robot)
jiuwensymbiosis-actions --config configs/cruzr/cruzr.yaml [--json]  # that vocabulary gated to one body
jiuwensymbiosis-skills  [--json]                                    # skill library + contracts
jiuwensymbiosis-skills  --recall "task text" [--recall-k N] [--config YAML] [--json]  # lexical skill shortlist with scores
jiuwensymbiosis-state   --config configs/cruzr/cruzr.yaml [--json]  # live world state (connects!)
```

These three are the machine-readable views a planner / coding agent reads (see [Architecture: two-tier planning](../explanation/architecture.md#two-tier-planning)): what an action is, what a skill's pre-conditions are, and where the current world stands. `--recall` does not call a model. It scores registered skills against the task text and prints the selected names with their scores. The text form is tab-separated `name`, `score`, `description` under a `# recalled skills (n)` header. `--json` prints a JSON array of objects with those three fields. Success exits 0, including when the array is empty.

Without `--config`, `--recall` ranks the whole registry with the default floor and `k` (`execution.fastagent.recall`, default `k` 8 and `min_score` 0.005) and does not apply the capability gate. It always truncates: a small registry is not passed through whole. `--recall-k` overrides `k` and must be an integer ≥ 1; a smaller value exits 2. With `--config`, the command uses that file's `recall.k` and `recall.min_score` unless `--recall-k` overrides `k`, and it applies the same capability gate as the planner. `recall.enabled: false` only stops the planner from cutting; `--recall` still prints. `--config` without `--recall` is ignored. The planner, by contrast, sees the library after the capability gate and does not cut it when recall is disabled or the gated library is no larger than `k`.

With `--json`, stdout contains only the JSON document; import/runtime logs and session-managed child process output go to stderr, so `jiuwensymbiosis-skills --json | jq` works. Without `--json`, third-party terminal logs may share stdout with the table; use `--json` when a program parses the output.

## Skill canary (jiuwensymbiosis-canary)

```bash
jiuwensymbiosis-canary SKILL_DIR_OR_SKILL.md [--capabilities cap1,cap2] [--special-ops op1,op2] [--allow-builtin] [--json]
```

`jiuwensymbiosis-canary` loads a skill directory or a markdown draft and checks it with no model. Exit `0` when every gate passes, `2` when one fails, `1` on usage errors (missing arguments, path not found). Invalid UTF-8 in a directory, a `SKILL.md`, or a `.md` draft is content, not usage: the load gate fails and the process exits `2`.

Gates, in order: `load`, `contract_consistency`, `reparse`, `capability_gate`, `name_safe`.

**Load and name.** Frontmatter must parse, and `name` must be a string. When present, `requires`, `provides`, `invalidates`, and `capabilities` must be lists; a scalar such as `requires: payload.clear` or `capabilities: grasp.parallel` fails load instead of becoming an empty contract. When present, `invalidates_locations` must be a bool; the string `"false"` is not a bool. A directory — including a `SKILL.md` path, which selects that directory — is resolved before the name check, so `SKILL.md` and `.` from inside the skill directory keep the real directory name. The frontmatter `name` is `strip()`-ed and then compared to that resolved directory name. A markdown draft uses the stripped frontmatter `name` as the skill name. The name must then match `^[a-z][a-z0-9_]{0,62}$`. `visual_pick`, `visual_place`, and `transport` are reserved outside the packaged catalogue unless `--allow-builtin` is set.

**Contract.** The four fields are `requires`, `provides`, `invalidates`, and `invalidates_locations`. When a workflow is present and it is not made only of special ops, canary simulates the ordinary steps with the same effects `parse_sequence` uses, and those four fields must match. A workflow of only special ops skips that comparison. The workflow is the first fenced `json` block that parses as a JSON list, or as an object whose `sequence` is a list. Fences are scanned in order. A fence that fails to parse, and a JSON value that is not a list and has no `sequence` list, are skipped when a later fence yields that workflow. If no workflow is found and at least one JSON fence failed to parse, contract and reparse fail. If no workflow is found and nothing failed to parse, contract and reparse both pass and nothing is simulated.

**Reparse.** That sequence is passed to `parse_sequence` from the declared pre-conditions. Payload tokens are also seeded as `payload.*:effector` for each effector the workflow names, matching the lookup `parse_sequence` performs. Known special ops (`track_detect`, `track_grasp`) stay unauthorized unless `--special-ops` lists them. Without that flag they fail contract and reparse; they are not treated as an empty matching contract. When the workflow contains only those special ops and every one is listed, the four-field contract comparison is skipped and reparse schema-checks the sequence only. In a mixed workflow, special steps stay out of those four fields, and ordinary steps such as `home` are still simulated: `requires`, `provides`, `invalidates`, and `invalidates_locations` must match the declaration. An ordinary workflow is still contract-checked even if `--special-ops` is set. A `--special-ops` name other than `track_detect` or `track_grasp` is a usage error (exit 1), even when the workflow does not call it. `ValueError`, `TypeError`, `AttributeError`, and `KeyError` raised while deriving or re-parsing fail those two gates instead of printing a traceback.

**Capabilities.** Declared frontmatter `capabilities` are an independent requires-any gate, with or without a workflow: the robot must have at least one of them. Empty declared capabilities fit every robot. A workflow does not replace that set. It adds an all-of gate on the capabilities of the actions it calls: every one of those capabilities must be on the robot, and a failure lists the missing ones. `track_detect` adds `motion.servo` and `vision.detection` to that all-of set, and is unavailable when the robot has `vision.eye_to_hand`. Eye-to-hand can only use `track_grasp`. `track_grasp` adds `motion.servo`, `vision.detection`, and `vision.eye_to_hand`, and requires any of `grasp.parallel` or `grasp.suction`. The capability gate is a necessary condition: passing caps do not mean the skill can run. Servo binding (`get_pose` plus a servo sink) and the tracking switch cannot be inferred from capabilities; the runner applies both on top of the same capability rule. An empty frontmatter list does not admit `close_gripper` on a robot that only has `vision.detection`. A workflow that merely overlaps the robot does not admit a skill whose declared capabilities are absent. Both rules must pass. Omitting `--capabilities` applies no robot filter.

**`--json`.** Stdout is one JSON object, `{"ok": true|false, "checks": [{"name", "ok", "detail"}, ...]}`, in the gate order above. Usage errors are text on stderr and are not that object. Without `--json`, stdout is `PASS` or `FAIL` plus one line per gate.

## Outcome checks (jiuwensymbiosis-outcome / jiuwensymbiosis-eval)

```bash
jiuwensymbiosis-outcome --checks checks.yaml --mock [--run-result run.json] [--json]
jiuwensymbiosis-eval --suite suite.yaml [--json]
```

These two commands judge an **in-memory MockArm session**. They are not a live-robot path. `--mock` is required on `jiuwensymbiosis-outcome` (a `--live` flag is rejected as usage). Eval builds a connected mock env for every case. The session builder ships in `jiuwensymbiosis.testing.outcome_session`; if that helper cannot be imported, the process exits `1` with a readable error (no traceback).

### jiuwensymbiosis-outcome

`--checks` is a YAML or JSON file (`.json` is parsed as JSON; anything else as YAML). The document may be one spec mapping, a non-empty list of specs, or a wrapper `{"checks": <spec or list>}`. A wrapper may include `name` only when the inner value is a mapping; `name` wrapping a list is a usage error — put `name` on each spec. Extra keys next to `checks` (including typos such as `require_token` or `sequence_okk`) are a usage error. `checks` together with `require_tokens`, `forbid_tokens`, `sequence_ok`, or `entity` is also a usage error: those fields are not accepted and then ignored.

| Field | Meaning |
|---|---|
| `name` | Optional label prefixed on report lines. |
| `require_tokens` | List of self-state tokens that must be known true (`payload.held`, `payload.clear`, `payload.stowed`, `body.home`). Missing or unknown is a failed check. Duplicate names in the list are a usage error. |
| `forbid_tokens` | Tokens that must be known absent. Presence fails. Unknown also fails: an empty observation is not evidence of absence. Only tokens that another token excludes can be forbidden (the payload set). `forbid_tokens: [body.home]` is a usage error because nothing can prove it absent. |
| `sequence_ok` | Default `true` when the key is present. Applied only when `--run-result` is given; without a run result the check is skipped and listed under `skipped`, not `passed`. |
| `entity` | One mapping or a list. Requires capability `simulation.truth` on **both** env and api. Existence-only checks need `sim_list_entities`; pose checks also need `sim_get_entity_state`. |

Entity fields:

| Field | Meaning |
|---|---|
| `name` / `kind` | At least one is required. Listing paginates with `next_offset` (page size 20, at most 64 pages / 1280 rows) and passes the list `snapshot_id` to `sim_get_entity_state`. Later pages must reuse that snapshot, not skip offsets, and not repeat `entity_id`. Exceeding the page cap is a failed check (exit `2`), not usage. |
| `exists` | Default `true`. |
| `z_min_mm` / `z_max_mm` | Inclusive height band of the geometric center, millimetres. |
| `center_mm` (alias `center`) | Expected geometric center `[x, y, z]` in millimetres. Must be finite. Do not set both `center_mm` and `center`. |
| `tolerance_mm` | Allowed distance from `center_mm`. Default `5` when a center is set. Must be positive. Requires `center_mm`. Pose constraints require `exists: true`. |

Pose checks read `center_m` (metres) or a fake `center_mm`. Missing `center_m` fails the check; authored `position_m` is not used as a stand-in. NaN, Inf, or non-numeric truth centers fail the check (exit `2`); they are not usage errors. A malformed spec (empty mapping, unknown fields, illegal or duplicate tokens, both `center` aliases, non-finite `center_mm` in the file) is usage and exits `1`. The session env must already be connected; the packaged mock connects the env when it builds the session.

`--run-result` takes a path to a JSON file. Put the `run_sequence` object in that file; do not inline the object on the command line. The file's object is at least `{ok: bool}`. `--json` prints `OutcomeReport` `{ok, failed, passed, skipped}` on stdout (logs on stderr) even when the spec fails.

The mock truth scene is one object named `block` whose geometric center is 20 mm above the table (40 mm cube).

Exit codes: `0` the spec holds, `2` the judgment failed, `1` usage (bad spec, missing `--mock`, `--live`, missing file, packaged mock unavailable), `3` an unexpected internal error. `--help` exits `0`.

### jiuwensymbiosis-eval

`--suite` is a YAML or JSON list of cases, or `{"cases": [...]}`. Each case:

| Field | Meaning |
|---|---|
| `name` | Required, non-empty. |
| `checks` | Same spec as `--checks` (required). |
| `setup.gripper` | Optional `held` or `clear`. |
| `sequence` | Optional action list run with `parse_sequence` / `run_sequence` (no model, recovery off). |

`--json` prints `EvalReport` `{ok, passed, failed, cases}` where each case is `{name, ok, failed, passed}`. A case that raises while its mock session is built, set up, run, or judged is a failure of that case; the rest of the suite still runs and the process exits `2`. A malformed suite or check spec is a usage error at suite load (exit `1`); no case runs. Import failure of the packaged mock is still exit `1` for the whole command. Unexpected internal errors exit `3`.

## jiuwensymbiosis-memory

Capture, replay and inspect spatial evidence. [Spatial survey evidence](../how-to/spatial-memory.md)

| Subcommand | Behavior |
| --- | --- |
| `capture OUTPUT --map-frame NAME` | Record 10 stationary frames by default, at 0.5 s intervals and depth stride 4. |
| `replay SEQUENCE OUTPUT --detections DIR` | Read frozen masks into a fresh result directory. By default, the sequence frames must be under the parent of `OUTPUT`. For a sequence elsewhere, pass a common ancestor as `--evidence-root`, or use `--inline-payload` if each frame contains its own RGB-D data. Reports are enabled by default. |
| `status DATABASE` | Read database counts and scope. |
| `query DATABASE [--label LABEL] [--near X Y Z]` | Filter entities. The default search radius is 1 m. |
| `entity DATABASE ENTITY_ID` | Read an entity record. |
| `visualize DATABASE OUTPUT` | Write an HTML viewer. Use --snapshot to add a PNG. |
| `evaluate SUMMARY ANNOTATIONS` | Evaluate separately annotated labels and pairs. |

Successful commands write JSON and exit 0. Invalid command-line arguments exit 2. Unhandled runtime failures exit 1. Use `COMMAND --help` for all options.

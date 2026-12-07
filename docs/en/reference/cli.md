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
| `--mock` | In-memory dry run for Piper only (MockArmEnv + offline model); implies `--stepagent` |
| `--stepagent` | Force per-step LLM (single-step debugging); default is `fastagent` (compile once, no per-step LLM) |
| `--voice` / `--voice-text` / `--voice-audio-file` / `--voice-once` / `--no-wake` / `--tts` / `--asr-device` | Voice mode |
| `--no-skill` | Disable skill knowledge; fastagent composes actions directly |
| `--mode` | `tool` / `code` / `hybrid` |
| `--no-visual-feedback` | Disable VisualFeedbackRail |
| `--server-url` / `--model` / `--api-key` | Override LLM endpoint/model/key |
| `--max-iter` / `--workspace` / `--debug` | Iteration cap, workspace, log level |

`--mock` uses an offline model and a Mock environment; `--control-hz`/`--servo-step-mm` tune the fastagent real-time servo.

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
jiuwensymbiosis-state   --config configs/cruzr/cruzr.yaml [--json]  # live world state (connects!)
```

These commands are the machine-readable views a planner / coding agent reads (see [Architecture: two-tier planning](../explanation/architecture.md#two-tier-planning)): what an action is, what a skill's pre-conditions are, and where the current world stands.

With `--json`, stdout contains only the JSON document; import/runtime logs and session-managed child process output go to stderr, so `jiuwensymbiosis-skills --json | jq` works. Without `--json`, third-party terminal logs may share stdout with the table; use `--json` when a program parses the output.

## jiuwensymbiosis-distill

Turn a validated action sequence into a SKILL.md. Nothing calls it after a successful task; you run it yourself. The sequence is the list `plan_task` returns as `PlanResult.sequence`, or the `sequence` field of the dict `run_fast_task` returns.

```bash
jiuwensymbiosis-distill SEQUENCE.json --query "<task>" [--name NAME] [--write DIR] [--overwrite] [--json]
jiuwensymbiosis-distill - --query "<task>"    # the same JSON on stdin
```

`SEQUENCE.json` is either a JSON list of steps, or an object `{"query": "...", "sequence": [...]}`. `--query` overrides the object's `query` when both are set. `-` reads that same payload from stdin.

`--name` is the skill directory name: a lowercase identifier, not a path. The default is a slug of the query. `--write DIR` writes `DIR/<name>/SKILL.md` and prints that path. An existing file is kept unless `--overwrite` is set. A `SKILL.md` symlink is refused. Writing does not register the skill; call `register_skill_dir(DIR)` before the next plan if it should enter the planning library. Without `--write`, the markdown is printed to stdout.

`--json` prints one JSON object: `name`, `description`, `requires`, `may_require`, `provides`, `invalidates`, `invalidates_locations`, `capabilities` (empty unless the sequence uses `track_grasp`, in which case it is `grasp.parallel` and `grasp.suction` and either one is enough), `requires_capabilities` (every capability the fixed sequence needs all of), `sequence`, `markdown`, and `path` when `--write` was used. `capabilities` on a hand-written skill still means any one is enough. Distillation uses that field only for a `track_grasp` sequence, to express the grasp OR, and does not put it in `requires_capabilities`.

Exit codes: `0` the skill was produced, `1` the query, sequence, or write failed, `2` the command line could not be parsed.

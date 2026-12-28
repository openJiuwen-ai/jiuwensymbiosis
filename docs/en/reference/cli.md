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
| `--outcome PATH` | Final checks for a single text task (`.json`, `.yaml` or `.yml`). Incompatible with voice input. |
| `--stepagent` | Force per-step LLM (single-step debugging); default is `fastagent` (compile once, no per-step LLM) |
| `--voice` / `--voice-text` / `--voice-audio-file` / `--voice-once` / `--no-wake` / `--tts` / `--asr-device` | Voice mode |
| `--no-skill` | Disable skill knowledge; fastagent composes actions directly |
| `--mode` | `tool` / `code` / `hybrid` |
| `--no-visual-feedback` | Disable VisualFeedbackRail |
| `--server-url` / `--model` / `--api-key` | Override LLM endpoint/model/key |
| `--max-iter` / `--workspace` / `--debug` | Iteration cap, workspace, log level |

`--mock` supports Piper only. After applying any `--robot` override, the CLI rejects other adapters with exit code 2 before binding a device. `--control-hz` and `--servo-step-mm` tune the fastagent real-time servo.

See the [complete agent configuration](agent-config.md) for fields and shared defaults. Fastagent uses skills by default; `--no-skill` selects action composition and keeps the action dispatcher available.
The CLI builds `ModelSpec` from the top-level `model:` block and explicit LLM arguments; Python callers must supply `model_spec`.
`--mode`, `--max-iter`, `--control-hz` and `--servo-step-mm` override YAML only when explicitly supplied.

### Exit codes with final checks

The file takes only the root key `outcome`, for example `{"outcome":{"requires":["body.home"]}}`. Supply at least one condition in `requires`, `forbids` or `entities`. State checks require an Env measurement provider. Entity checks require authorized simulation truth. See [Check the final state of a task](../how-to/check-task-outcomes.md).

| Exit code | Meaning with `--outcome` |
|---|---|
| 0 | Checks passed. The CLI prints “任务验收通过。” if no answer is available. |
| 1 | Preflight refusal, execution or cleanup failure, unmet condition, insufficient evidence or invalid result |
| 2 | Usage or configuration error, including an invalid declaration or voice-mode conflict |
| 130 | Task cancelled |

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

## CAN link scan and naming (jiuwensymbiosis-can)

```bash
jiuwensymbiosis-can scan  [--listen-s 0.3] [--json]                      # read-only: CAN links, USB-CAN adapter serials, Piper status per link
jiuwensymbiosis-can rules [--bitrate 1000000] [--output FILE [--force]]  # udev rule that keeps link names by adapter serial; writes only FILE
```

`scan` lists every SocketCAN link on the host: the USB-CAN adapter serial, the USB port, the link state, the bitrate and the controller state (`ERROR-ACTIVE` is healthy). Whether a link is up is its UP flag, from `ip`, else from sysfs `flags`: a bus-off link is still up (its operstate reads DOWN), is listened to, and shows the controller state `BUS-OFF`; a link that has not been brought up is not listened to. On every other link `scan` listens, receive-only, for `--listen-s` seconds (0.05 to 60) and decodes the frames a Piper broadcasts on its own: control mode, arm status, the six joint angles, whether each motor is enabled, the lowest driver voltage, and per-joint communication loss, limit and driver faults. Faults show every flag seen during the listen; the other values are the latest ones. A joint whose driver frame was not heard is named (`J3 driver not heard`): its faults are unknown, not absent. A link without Piper traffic shows `no Piper heard in <t> s (<n> frames)`; extended-ID, remote and error frames are not counted.

A Piper's main controller sends its status and joint feedback at a fixed 200 Hz (AgileX states the rate for the joint and motor feedback in piper_sdk issue #130; a bench capture measured the same on the status frame) and its driver-state frames (`0x261`–`0x266`) at about 40 Hz. `scan` reports more than one sender, and decodes neither joint angles nor enable state, when the status frame arrives above 240 Hz, when two feedback ID groups are heard, or when frames of another length appear on the status, joint or driver-state IDs: the latest frames of two arms would read as one arm that does not exist. 240 Hz is just above what one arm reaches in the shortest listen, and frames lost before they are read only lower the measured rate. When this host dropped frames because its receive queue was full (the kernel counts them, `SO_RXQ_OVFL`), one sender cannot be told from two either: `scan` gives the number dropped and does not decode the state; listen again. A feedback group moved by the SDK's `MasterSlaveConfig` feedback offset (to `0x2B1…` or `0x2C1…`) is decoded and shown with its offset; piper_sdk's default parser does not read those IDs.

Outside what `scan` supports: a Piper sharing its bus with an AgileX chassis or with a teach (master) arm, whose frames may use the same IDs, so the result is not reliable. A master and a slave arm on one bus send two feedback groups and are reported as more than one sender, not decoded.

`scan` sends no CAN frame, changes no link and can run while another process drives the arm.
Listing links reads host metadata without elevated privileges. Passive listening additionally needs the host or container
policy to allow a raw SocketCAN socket (`AF_CAN`, `SOCK_RAW`). If listening reports a permission error, the next
step depends on where the command runs.

- On the host, if authorized and using a trusted system installation, retry once as root with
  `sudo jiuwensymbiosis-can scan`.
- In a container, ask the administrator to check that its security profile allows opening the `AF_CAN` socket.
  If the deployment also requires `CAP_NET_RAW`, grant it to the scan process, for example with
  `--cap-add=NET_RAW` when starting a Docker container.

With `--json`, stdout contains an ASCII array. Each row includes `link` (with `is_up`), `decoded`, and `listen_error`.
A skipped link or a failed read has `decoded: null`; `listen_error` explains the skip or the socket error.
After a successful listen, `listen_error` is `null`. The decoded report includes `enabled` and `frames_dropped`;
an unavailable drop counter is reported as `frames_dropped: null` without stopping reception.
A failure on one link still leaves the other rows available and the command exits 0. Usage errors exit 2.
Device and link labels outside printable ASCII are escaped. The command loads only the Piper frame decoder.

A kernel default name (`can0`, `can1`) follows plug order, and a name set by hand with `ip link set … name` is lost on every replug or USB hub reset. `rules` writes one udev rule per link that already has a hand-given name: it matches the adapter's whole USB serial and its channel (`dev_port`), names the link with its current name, and brings it up at `--bitrate`. The bitrate must be a standard CAN bitrate (10000, 20000, 50000, 100000, 125000, 250000, 500000, 800000 or 1000000; default 1000000, the Piper's rate), because a rate the controller cannot set fails on every plug and leaves the link down. `rules` makes no `ip` query. These links stay out of the rule, with the reason printed as a `#` comment: a link whose name has the kernel's form `canN`, including one given by hand such as `can5` (the comment gives the rename command); a name other than 1–15 ASCII letters, digits, `_` or `-`; a link whose USB serial or channel is unreadable; a serial with a character other than ASCII letters, digits and `._:-`, whitespace included, or longer than 126 characters (udev compares values as globs, and the serial is taken exactly as the device reports it, less the kernel's trailing newline); and links that report the same serial and channel. Such duplicates are found only among adapters plugged in at the same time. A two-channel adapter whose driver does not set `dev_port` per channel (older gs_usb drivers) reports the same channel for both links: both stay out with that reason, and `rules` falls back to no other attribute.

Installing replaces the whole rules file. So that the rule of an adapter unplugged right now is not lost, `rules` reads the installed `/etc/udev/rules.d/70-jiuwensymbiosis-can.rules` when it is readable and keeps the rules of adapter channels that are not plugged in, unless a link plugged in now has that name. It also keeps an existing rule when exactly one plugged-in link matches its adapter channel and has fallen back to a kernel name. That rule takes effect on the next replug; the install command only cycles the currently hand-named links. Lines are split where udev splits them, at a newline; a line that ends with a backslash, and the line udev appends to it, are not kept. Only rule lines in the form `rules` writes are read, the current one (`ip link set dev NAME`) or the earlier one (`ip link set NAME`); every value in them passes the same character and range checks again, and the kept rules are written anew in the current form, not copied. Each kept rule and each dropped rule line is reported as a `#` comment with the reason; comment and blank lines are dropped without a note. The comments are valid udev comments, so without `--output` stdout can be saved as the rules file as it is.

With `--output FILE`, the rule is written to FILE. FILE must be in a directory that only you and root can change, and so must every directory above it: each must belong to you or root and must not be writable by other users unless it has the sticky bit, as `/tmp` does. A group-writable directory counts as yours only when you are the one member of its group (the per-user group of a umask 002 setup). Otherwise another user could swap the file before you install it as root, and `rules` refuses: use a private directory. FILE itself is never followed or replaced when it is a symlink, and an existing FILE is replaced only when it is your regular file without other hard links and starts with the header `rules` writes (`--force` waives only the header). The text goes to a new file in the same directory, is synced, and then replaces FILE, so a failed write leaves the old file whole. Look at FILE before installing it.

The printed install command uses the absolute path where `rules` wrote FILE. It copies the file to a temporary file in the udev directory, verifies its SHA-256 against the generated rules, then replaces the installed file and reloads the rules. For each currently hand-named link it replays the add event (`udevadm trigger --settle`) and confirms that the link is up at the configured bitrate before it proceeds. An install or reload failure stops before any link is taken down. This command requires sudo and runs when the operator executes it. Stop any session using the affected links before applying the rules. The rules and command use an absolute system `ip` path and pass each link name after `dev`.

`rules` exits with 0 when it printed or wrote the rules; with 1 when no rule can be written, when there is no `ip` in `/usr/sbin`, `/sbin`, `/usr/bin` or `/bin`, or when FILE is refused or cannot be written (the reason is logged); and with 2 for a usage error such as a bitrate outside the list.

The serial identifies the adapter, not the arm: if the CAN cables of two arms are swapped, the names follow the adapters. To tell which link drives which arm, compare the joint angles `scan` shows with the arms' actual poses, or plug in only one USB-CAN adapter and run `scan` again (unplugging an adapter interrupts any process driving that arm).

## Skill canary (jiuwensymbiosis-canary)

```bash
jiuwensymbiosis-canary SKILL_DIR_OR_SKILL.md [--capabilities cap1,cap2] [--special-ops op1,op2] [--allow-builtin] [--json]
```

`jiuwensymbiosis-canary` loads a skill directory or a markdown draft and checks it with no model. Exit `0` when every gate passes, `2` when one fails, `1` on usage errors (missing arguments, path not found). Invalid UTF-8 in a directory, a `SKILL.md`, or a `.md` draft is content, not usage: the load gate fails and the process exits `2`.

Gates, in order: `load`, `contract_consistency`, `reparse`, `capability_gate`, `name_safe`.

**Load and name.** Frontmatter must parse, and `name` must be a string. When present, `requires`, `provides`, `invalidates`, and `capabilities` must be lists; a scalar such as `requires: payload.clear` or `capabilities: grasp.parallel` fails load instead of becoming an empty contract. When present, `invalidates_locations` must be a bool; the string `"false"` is not a bool. A directory — including a `SKILL.md` path, which selects that directory — is resolved before the name check, so `SKILL.md` and `.` from inside the skill directory keep the real directory name. The frontmatter `name` is `strip()`-ed and then compared to that resolved directory name. A markdown draft uses the stripped frontmatter `name` as the skill name. The name must then match `^[a-z][a-z0-9_]{0,62}$`. `visual_pick`, `visual_place`, and `transport` are reserved outside the packaged catalogue unless `--allow-builtin` is set.

**Contract.** The four fields are `requires`, `provides`, `invalidates`, and `invalidates_locations`. When a workflow is present and it is not made only of special ops, canary simulates the ordinary steps with the same effects `parse_sequence` uses, and those four fields must match. A workflow of only special ops skips that comparison. The workflow is the first fenced `json` block that parses as a JSON list, or as an object whose `sequence` is a list. Fences are scanned in order. A fence that fails to parse, and a JSON value that is not a list and has no `sequence` list, are skipped when a later fence yields that workflow. If no workflow is found and at least one JSON fence failed to parse, contract and reparse fail. If no workflow is found and nothing failed to parse, contract and reparse both pass and nothing is simulated.

**Loops.** `loop.detect` requires an ordinary action. `--special-ops` can authorize `track_detect` and `track_grasp` at the top level or inside a loop body. Capability and precondition checks cover both the detector and the body. Only states guaranteed on every exit count toward `provides`. For example, a loop that calls `close_gripper` once if it finds a target cannot guarantee `payload.held` when the first scan finds nothing.

**Reparse.** Canary assigns each declared payload precondition to the effectors that need it before passing the workflow to `parse_sequence`. For example, an empty left hand and a loaded right hand start with `payload.clear:left` and `payload.held:right`. On the same effector, `payload.clear` conflicts with `payload.held` or `payload.stowed`. Explicit `initial_tokens` from Python callers are checked for the same conflicts and used without adding tokens.

Known special ops (`track_detect`, `track_grasp`) stay unauthorized unless `--special-ops` lists them. Without that flag they fail contract and reparse; they are not treated as an empty matching contract. When the workflow contains only those special ops and every one is listed, the four-field contract comparison is skipped and reparse schema-checks the sequence only. In a mixed workflow, special steps stay out of those four fields, and ordinary steps such as `home` are still simulated: `requires`, `provides`, `invalidates`, and `invalidates_locations` must match the declaration. An ordinary workflow is still contract-checked even if `--special-ops` is set. A `--special-ops` name other than `track_detect` or `track_grasp` is a usage error (exit 1), even when the workflow does not call it. `ValueError`, `TypeError`, `AttributeError`, and `KeyError` raised while deriving or re-parsing fail those two gates instead of printing a traceback.

**Capabilities.** Declared frontmatter `capabilities` are an independent requires-any gate, with or without a workflow: the robot must have at least one of them. Empty declared capabilities fit every robot. A workflow does not replace that set. It adds an all-of gate on the capabilities of the actions it calls: every one of those capabilities must be on the robot, and a failure lists the missing ones. `track_detect` adds `motion.servo` and `vision.detection` to that all-of set, and is unavailable when the robot has `vision.eye_to_hand`. Eye-to-hand can only use `track_grasp`. `track_grasp` adds `motion.servo`, `vision.detection`, and `vision.eye_to_hand`, and requires any of `grasp.parallel` or `grasp.suction`. The capability gate is a necessary condition: passing caps do not mean the skill can run. Servo binding (`get_pose` plus a servo sink) and the tracking switch cannot be inferred from capabilities; the runner applies both on top of the same capability rule. An empty frontmatter list does not admit `close_gripper` on a robot that only has `vision.detection`. A workflow that merely overlaps the robot does not admit a skill whose declared capabilities are absent. Both rules must pass. Omitting `--capabilities` applies no robot filter.

**`--json`.** Stdout is one JSON object, `{"ok": true|false, "checks": [{"name", "ok", "detail"}, ...]}`, in the gate order above. Usage errors are text on stderr and are not that object. Without `--json`, stdout is `PASS` or `FAIL` plus one line per gate.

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

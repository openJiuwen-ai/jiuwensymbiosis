# Add a GUI plugin

中文说明：[接入一个 GUI 插件](../../zh/how-to/add-gui.md).

This guide covers the plugin contract, shared runtime, and test boundary for adding an independent GUI to
JiuwenSymbiosis. Product-specific interface design belongs to the plugin itself. See the runnable
[example package](../../../examples/gui_plugin/README.md).

## Plugin boundary

A GUI plugin is an independently installed Python distribution registered through the
`jiuwensymbiosis.gui` entry-point group. It uses the lightweight `jiuwensymbiosis_gui.plugin` contract from the
core package, returns a `GuiSpec`, and provides `main(options)` with common `LaunchOptions`:

```python
from jiuwensymbiosis_gui.plugin import GUI_API_VERSION, GuiSpec, LaunchOptions


def describe() -> GuiSpec:
    return GuiSpec(
        key="example",
        display_name="Example GUI",
        api_version=GUI_API_VERSION,
        launch_target="my_gui.app:main",
    )


def main(options: LaunchOptions) -> int:
    ...
```

Declare the entry point in the plugin's `pyproject.toml`. The entry-point name must match `GuiSpec.key`:

```toml
[project.entry-points."jiuwensymbiosis.gui"]
example = "my_gui.plugin:describe"
```

The launcher calls `describe()` while listing and validating plugins, so it should import only the contract and
lightweight modules. Defer NiceGUI, Qt, WebGL, point-cloud, or other UI-specific imports to the selected plugin's
startup path. Put framework dependencies in that distribution's `dependencies` or an extra, not in the core
package. Raise an actionable `StartupError` when an incompatible plugin API is detected.

The launcher discovers installed entry points in the current Python environment. Plugin dependencies can be
declared separately, but one process still has one version of each Python package. If two interfaces require
incompatible versions of the same dependency, install them in separate virtual environments and start each GUI
from its matching environment. The launcher does not create an isolated interpreter per plugin.

## Install and select

From the repository root, install the core development package and the example plugin:

```bash
python -m pip install -e ".[dev]"
python -m pip install -e examples/gui_plugin
python -m jiuwensymbiosis_gui --list-guis
python -m jiuwensymbiosis_gui --gui example \
  --gui-config examples/gui_plugin/jiuwensymbiosis_example_gui/configs/self-check.json \
  --workspace /tmp/jiuwensymbiosis-example --no-browser
```

The workbench plugin separately requires NiceGUI; install `pip install -e ".[gui]"` to use it. Plugins that do
not require NiceGUI do not need that extra. See [GUI configuration and startup](configure-gui.md) and the
[CLI reference](../reference/cli.md) for common options, the default workbench, and the temporary compatibility
entry point.

For actual task execution, point `--config` at a robot runtime YAML:

```bash
python -m jiuwensymbiosis_gui --gui example \
  --config configs/piper/piper.yaml \
  --workspace /tmp/jiuwensymbiosis-example
```

`--gui-config` belongs to the selected GUI and can hold its layout, theme, or plugin-specific options. It does
not replace `--config` or turn a real adapter into a mock. The example's `self-check` only verifies plugin
selection and an idle Runtime lifecycle; it does not connect to a robot. Real task execution requires a valid
`--config` and the runtime dependencies for the selected adapter and model.

After selection, the launcher calls the plugin's `main(options)`. The plugin loads its UI dependencies, creates
the `Runtime`, validates its configuration and prepares a binding, then starts its UI. On shutdown it must call
`Runtime.close()` and wait for active work to perform safe cleanup. A dropped browser connection must not release
hardware resources automatically.

## Execute tasks through the shared Runtime

The interface should submit user commands through the common Runtime instead of building an Agent, Planner,
Rails, or `RobotSession` itself. Different GUIs share task state and local resource admission through Runtime.
Official CLI entry points that have joined admission currently share only local resource admission; they keep
their own execution and output flow and do not write Runtime job records.

Pass the inner [outcome declaration](check-task-outcomes.md) to `Runtime.submit_task(..., outcome=...)`, for example `{"requires": ["body.home"]}` on a body with that measurement. The conditions participate in request identity. Use a new `request_id` when changing them. Display the final job phase and checks, including `incomplete` when evidence is insufficient. The built-in workbench supports programmatic host input and result display. Its task page has no condition editor.

In the example below, `start_ui_event_loop` represents the plugin's own UI lifetime. Its page callbacks call
`submit`, `read_job`, and `cancel`, while Runtime stays open for the full UI lifetime:

```python
from uuid import uuid4

from jiuwensymbiosis.runtime import Runtime

runtime = Runtime(workspace=options.workspace)
try:
    binding = runtime.prepare_binding(options.config_path)
    def submit(query, request_id=None, *, outcome=None):
        return runtime.submit_task(
            binding.binding_id,
            request_id=request_id or uuid4().hex,
            query=query,
            outcome=outcome,
        )

    def read_job(job_id, after_seq):
        return {
            "snapshot": runtime.get_job(job_id),
            "events": runtime.read_events(job_id, after_seq=after_seq, limit=128),
        }

    def cancel(job_id):
        return runtime.cancel(job_id)

    start_ui_event_loop(submit, read_job, cancel)  # plugin-specific; handlers return promptly
finally:
    closing = runtime.close(timeout=5.0)
    while not closing["closed"] and not closing["blocked"]:
        closing = runtime.close(timeout=5.0)
    if not closing["closed"]:
        raise RuntimeError("Cleanup is unconfirmed. Disable automatic restart and inspect the host.")
```

`submit()`, `read_job()`, and `cancel()` are short operations for UI handlers. Reserve the blocking
`wait_for_job()` for command-line scripts and tests. After the UI event loop exits, the example keeps waiting
for cleanup. A single `close()` timeout does not release resources. If `closed=false` and `blocked=true`,
the example raises an error. Disable automatic restart and investigate the blockage.

`prepare_binding()` validates and freezes configuration without connecting hardware. Runtime performs resource
admission on each task submission, and only creates a session after admission succeeds. A binding fixes the
effective configuration, source paths, workspace, and device identity so a later page edit or environment change
cannot silently switch the target device. GUIs should use the same standard robot configuration and workspace
semantics.

When no workspace is supplied, Runtime and bindings share `runtime.default_workspace()`, currently
`~/.jiuwensymbiosis/gui_workspace`. Plugins that display the default directory should call this API. Within
the workspace, `runtime/jobs.sqlite3` stores jobs and events, and `runtime/frames/` holds previews. Optional
execution traces go to `traces/` by default.

For a rerun or an edited configuration, pass both the snapshot and its current source path to
`prepare_binding()`; do not reuse another configuration's source directory. Device-related environment values
are captured when building the effective configuration, and drivers and subprocesses must use those captured
values. For example, Cruzr's `ros_domain_id` defaults to `ROS_DOMAIN_ID` at that time, or 0 when unset.

Before asking another session to release hardware for a new job, a host can call `Runtime.check_new_task()`
to detect shutdown or a known storage failure. This check reserves no devices. `submit_task()` checks again
for new jobs after resolving retries.

`request_id` makes network retries idempotent; reusing an ID with different content is a conflict. Distinguish
`ResourceBusyError` (a resource is in use) from `ResourceBlockedError` (cleanup from a previous operation has not
been confirmed); catching these two is enough. Their subclasses `ProcessSlotBusyError` and `ProcessSlotBlockedError`
narrow the holder down: another operation of this process holds its one hardware slot (or has not confirmed its
cleanup), whichever Runtime it went through, rather than another program. `jiuwensymbiosis.runtime` exports all four
for plugins to catch. A blocked state requires checking and confirming real cleanup; do not delete a lock record to
force another operation. Cancellation is cooperative, and the application must wait for cleanup after requesting
it.

A terminal phase or `run_finished` describes the execution result. Normally, Runtime registers artifacts, saves
the result and removes its task log handler before releasing admission. Check the job snapshot for
`cleanup.released=true` to confirm release. A cancelled startup with confirmed cleanup can release normally.
Unconfirmed child-process exit or torque recovery stays blocked with the specific reason and operator guidance.

For a running job, `cancel()` signals the worker before reading or updating the job record. A storage error
can make the call raise. The worker still waits for in-flight operations to finish and checks disconnection.
If the worker cannot persist the result or cleanup, `get_runtime_state()` reports a `storage_error` and that
Runtime refuses new job submissions. Job snapshots may be stale. Inspect storage errors and resource records
even if `closed=true`.

Read events with `read_events(job_id, after_seq, limit)` and continue from `next_seq`. Runtime retains at most the
latest 10,000 events per job; `gap=true` means earlier events have expired, so reload the current job snapshot.
Runtime also exposes `latest_frame()` and `read_artifact()` for opaque preview/trace references: at most 128 step
frames are stored per job, and each artifact read is limited to 32 MiB. Read previews only as needed and bound any
client-side cache.

Text in events, logs and results is redacted, and so is the cleanup evidence that Runtime jobs and the workbench's
maintenance leases keep in resource records (`get_runtime_state()`, `python -m jiuwensymbiosis.runtime resources`):
a field named like a credential (`api_key`, `token`, ...) is hidden whole, and the values such fields hold in the
configuration are replaced wherever they occur in text, however short, as are such a value without surrounding
whitespace and either as Python's `repr()` escapes it (backslashes, control characters, quotes). The replacement is
normally `[redacted]`; a marker never contains a configured credential, so when one would, the `Sanitizer` takes the
next of `<redacted>` and `[REDACTED]`, or else a run of a character no credential contains (`Sanitizer.marker`).
The text redacted is every string value and the `repr()` of every other value except null, booleans, integers and
finite floats; mapping keys are kept as they are (only a key named like a credential has its whole value hidden), so
do not put a credential in a key. Every credential in a redacted text is replaced, also where credentials overlap in
the text (the stretch they cover together becomes one marker); only a credential that itself contains a marker
character can be spelled again, by the text beside a marker together with the marker. Only a placeholder that means
"not set" (empty or blank, or `EMPTY`, `ModelSpec`'s default, in any case) is not replaced in text. A text longer
than 16,000 characters is redacted and then cut once: it keeps its first 16,000 characters and ends with a
truncation marker, normally `…[truncated]` and chosen by the same rule (`Sanitizer.truncated`), which tells a client
the text is incomplete; it is not part of the original. A step's output (`summarize_output`) is cut the same way.
Records that the official CLIs write through their own admission (`admitted_session`: `jiuwensymbiosis-run`,
`jiuwensymbiosis-state`, `jiuwensymbiosis-calibrate-hand-eye`), which `resources` lists too, are redacted the same way
with the configuration of the binding they were admitted with (for the hand-eye calibration CLI, the YAML it loaded
the session from) and, for `jiuwensymbiosis-run`, the model settings it runs with (a key from `--api-key` or
`$OPENJIUWEN_API_KEY` included). A text that cannot be redacted is withheld, and the `ResourceBlockedError` raised
when the release is not confirmed (a failure to finish the lease included) carries the session's own exception, or
what failed while releasing it, only as a redacted stand-in, with its notes redacted and no implicit context. An interrupt-class `BaseException` raised while the lease is finished (`ResourceManager.finish`; `KeyboardInterrupt`, `SystemExit`, a custom `BaseException`) is not turned into that error: the lease is recorded blocked (with a fixed note only), the text it carries (arguments, `code` attribute and notes) is redacted and the implicit context dropped, and it propagates as it is. In the rest of the cleanup (disconnect, reading a description, redacting, logging) an interrupt is not propagated: the lease is still finished and texts are redacted or withheld.

The read limit does not guarantee UI latency. Display decoding and encoding belong to the plugin. The workbench
currently handles frames synchronously during UI polling; move this work to a display-side thread pool if measured
latency warrants it, keeping it off the core action thread.

Resource admission covers Runtime tasks and official CLI entry points that have joined the common admission
service; CLI execution state and output remain with those entry points and do not enter the Runtime job store.
Maintenance operations intended only for trusted Python workflows should coordinate through the
Runtime maintenance API; do not expose its leases, arbitrary callbacks, or maintenance calls to browser clients.
Browser clients should submit Runtime-managed single tasks and read snapshots, events, and artifacts.

**The built-in workbench conversation is the one controlled exception.** Its 「对话」 (Chat) page keeps one session
connected across many commands instead of submitting single tasks. It is limited to the trusted built-in
workbench and is not part of the plugin API:

- The application host (`AppHost`) owns the conversation under a Runtime maintenance lease named
  `chat_session` and enables detection as configured. Browser clients receive no lease, callback or maintenance
  handle. A page only sends sentences and reads the conversation's events.
- Run and Rerun validate the final instruction, configuration and device binding before asking an idle
  conversation to yield. Whitespace-only input or host-owned fields such as `workspace` inside the YAML `agent`
  block leave the conversation intact. See the [workbench guide](configure-gui.md).
- A dropped browser connection neither ends it nor releases hardware; a reopened page attaches to it again. One page
  shows it at a time: the page that attached last takes it over; the earlier page keeps what it already shows but no
  longer receives or shows new events and no longer accepts input. "■ 结束对话" (End chat) on any open page's Chat tab ends the conversation the host owns, whether or
  not that page shows it. It ends on "■ 结束对话", when the page showing it leaves the Chat tab, when a run, rerun,
  return-to-start or a Tools-page tool (perception test, hand-eye calibration, hardware control) needs the hardware
  while it is idle, or when the application quits (`AppHost.close` stops it and reports whether it has released the
  hardware). In standard chat, a turn that fails unexpectedly (anything but an error answer of the agent's own, which fails only that
  turn) ends it too, as "■ 结束对话" does: the agent may still be running part of that turn, and nothing public tells
  which part, so every task on the conversation's loop is cancelled, the arm is released, and the page shows why.
  In standard chat, the agent runs the tool calls of one model reply one at a time (`parallel_tool_calls` off): the stop and the
  reach cap judge each call before it runs, which holds back the reply's later moves only while they wait for the
  current one. The engine checks the agent it builds before it opens the input, and lets go of everything if that
  agent runs them together.
  While it runs a turn or is ending, or when anything else in this application holds the hardware, those
  actions are refused and the conversation is left as it is; so is an action whose own preparation fails (its
  configuration or engine, the Tools page not letting go, a start pose that no longer belongs to the run), which is
  refused before the conversation yields. That gate only counts holders in this process, judged
  by the leases this process's Runtimes actually hold, never by the pid a reservation record names (a pid is reused,
  and every program in a container may run as PID 1). When another program (the command line, another workbench)
  holds the same device, the Runtime's per-device admission refuses it and the page names the device; when another
  operation of this application takes the hardware after the gate and before the admission, the page says so.
  Since the gate counts only this process, an idle conversation yields first; if another program then holds another
  device the operation needs, the admission still refuses it, and the conversation has already ended.
- Piper live instructions use the same host and lease. The page accepts input during motion, and a Jev-compatible service interprets operator instructions. The executor streams through `ServoBinding` with per-target safety validation and uses shared recovery. The stepagent tool-call cap, tracing and diagnosis are standard-chat mechanisms. See [Live instruction configuration](../reference/agent-config.md#live-instruction-configuration).
- It reuses the Runtime's log capture and redaction (`runtime/log_capture.py`; the same redaction covers the steps,
  replies, safety events and errors the page shows, camera frames aside; model text and the operator's sentence are
  not cut short, a log record keeps the Runtime's bound on one text, and a step's output is the Runtime's summary;
  streamed reply fragments are redacted as they accumulate, so a credential split across fragments never shows, not
  even its beginning; a configured credential is replaced in text however short, with the `Sanitizer`'s marker, also without
  surrounding whitespace and as `repr()` escapes it, except a placeholder such as
  `ModelSpec`'s default `EMPTY`, a field named like a credential is hidden whole, and a step's output is redacted
  before it is cut once, ending with the truncation marker), teardown protocol
  (`runtime/session_cleanup.py`) and agent-block rule (`runtime_agent_block`); its turns are not Runtime jobs.
  `jiuwensymbiosis.runtime` exports these names (`TaskEventRail`, `LogCapture`, `Sanitizer`, `settle_session`,
  `settle_deferred`, `with_cleanup_errors`, `runtime_agent_block`) for trusted in-process hosts such as this
  workbench (its conversation and its maintenance tools). They may change with the worker and are not part of the
  plugin API: a plugin does not import them. The same holds for the five host helpers
  `jiuwensymbiosis.agent.abstractions` exports for the conversation, which reads its rail context and checks the
  agent it built only through them, never through openjiuwen: `force_finish_requested` (whether a hook asked the
  agent to finish), `is_streaming_invocation` (whether the turn is streamed),
  `model_response_text` (read a text field from the model response),
  `write_stream_chunk` (write into the invocation's stream) and `tool_calls_run_one_at_a_time`
  (whether the agent runs one reply's tool calls one at a time). They are trusted in-process host helpers, not
  plugin API.
- During a streamed turn, standard chat waits for the step announcement to enter the page event queue before dispatching an action.
  If writing and delivering the announcement takes more than five seconds, the conversation stops and skips the
  pending action. This check requires no browser acknowledgement.

The cost of the exception: its turns and events are not in the job store, so there is no durable record or
cursor-based replay, and a reopened page does not show earlier messages. It moves into the Runtime once the Runtime
offers a multi-turn session job (one admission, many submitted turns, durable events). Plugins cannot use this
exception: they submit Runtime single tasks as described above.

The example HTTP page binds only to `127.0.0.1`, checks `Host` and an exact same-origin `Origin` on writes, and
does not enable CORS. A plugin using another transport must define its listening scope, write-origin checks, and
authentication boundary explicitly; do not extend a local-trust assumption into a network service.

## Dependencies and fault isolation

The entry-point `describe()` function cannot depend on the selected UI framework, so `--list-guis` can list a
plugin when NiceGUI or another optional UI package is not installed. The launcher imports the selected plugin's
`main` and its UI-specific components only after selection. If a selected plugin dependency is missing, display
an actionable install command.

If a new GUI needs a different Python version or conflicting dependency versions, install that GUI and the core
package in a separate virtual environment. Entry-point discovery is scoped to the current interpreter; it does
not import plugins from other environments automatically.

## Test boundary

- `tests/unit_tests/` covers core Agent, Runtime, adapters, admission, and behavior without GUI dependencies; run
  it with `make test-core`.
- `tests/gui/` covers the launcher, installed plugin discovery, and interface/contract behavior requiring GUI
  extras; run it with `make test-gui`.
- `make test` defaults to core tests with `.[dev]`. Install `.[dev,gui]` and run
  `make test test-gui` for both no-hardware suites. Keep core and GUI CI jobs separate.
  `make test-all` also collects integration tests and requires their dependencies and environment.
- Plugin-specific view/layout tests go in `tests/gui/<plugin>/components/`; other GUI/plugin tests go in
  `tests/gui/<plugin>/unit/`. Runtime, resource admission, and core behavior remain in
  `tests/unit_tests/runtime/`.
- Tests moved from `jiuwensymbiosis.gui` should import `jiuwensymbiosis_gui.workbench`; only compatibility-entry
  tests should execute the old module forwarder. Core unit tests must not import NiceGUI or workbench pages.

The old `python -m jiuwensymbiosis.gui` entry remains temporarily as a migration shim. New installs, docs, and
tests should use `python -m jiuwensymbiosis_gui` or `jiuwensymbiosis-gui`; removal of the shim will be announced
with migration guidance.

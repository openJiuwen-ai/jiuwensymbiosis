# Configure and Use the GUI

> Category: How-to. The [Chinese source](../../zh/how-to/configure-gui.md) is authoritative.

The **JiuwenSymbiosis GUI** is a visual console in the browser: no command line needed — pick a body, choose a task,
edit the configuration, and run it with one click, with an execution view clear enough for non-developers.

![GUI home: six tabs, body selection with capability tags, task cards and run/configure buttons](../../images/gui-home.png)

The tabs across the top switch between pages such as **Home / Configuration / Run / Chat / Simulation / Tools / History / Models / Settings**
(the screenshot shows an older six-tab layout). **Home**, shown above, is
the main entry point: pick the **body** from the dropdown on the left (e.g. *Piper 6-axis arm*), select a **task** card
in the middle, and act on the current task with "▶ Run / ⚙ Configure" below — one click on Run starts the task.

---

## Contents

- [1. Feature overview](#1-feature-overview)
- [2. Install](#2-install)
  - [Install GUI dependencies](#install-gui-dependencies)
  - [Select a GUI plugin](#select-a-gui-plugin)
  - [Install a desktop launcher (recommended)](#install-a-desktop-launcher-recommended)
- [3. Run examples](#3-run-examples)
  - [Run a task](#run-a-task)
  - [Chat and device access](#chat-and-device-access)
- [4. Other features](#4-other-features)
  - [Shared model settings](#shared-model-settings)
  - [Inspect each step](#inspect-each-step)
  - [Replay history](#replay-history)
  - [Automatic error diagnosis and one-click fixes](#automatic-error-diagnosis-and-one-click-fixes)
- [5. Notes](#5-notes)

---

## 1. Feature overview

The main pages (switched by the top tabs):

| Page | Purpose |
|---|---|
| **Home** | Pick the body (e.g. *Piper 6-axis arm*) and a task card, then act on the current task with "▶ Run / ⚙ Configure". |
| **Configuration** | Common fields grouped by category as forms + a "raw YAML" fallback (two-way synchronized). |
| **Run** | Live monitoring: camera view + a one-line current action + a step-by-step timeline on the right (click a step for the raw tool call/arguments); a bottom drawer holds raw logs, safety events, and error diagnosis. |
| **Chat** | Send one instruction per turn in a shared hardware session, with live steps and frames. See [Chat and device access](#chat-and-device-access) and [Piper live instructions](#piper-live-instructions). |
| **Simulation** | Load a scene and robot in Genesis or MuJoCo, watch the video, move the robot by hand and drive it with the Agent; see the [Simulation Guide](simulaiton-guide.md). |
| **Tools** | Task-independent operations: perception testing (click-to-reproject), a four-step hand-eye wizard (requires `pip install -e ".[calib]"`), and hardware control for releasing torque, hand-posing the arm, and restoring it (only for drivers implementing `HandGuidingDriver`). Who holds the hardware is checked when a tool starts: an idle conversation yields, any other holder in this application is named in the refusal; when another program holds the same device, the message names the device (a conversation that yielded has already ended by then). |
| **History** | List recorded traces and **replay** them as self-contained HTML in the browser. The replay embeds saved camera frames when available. |
| **Models** | Select and apply a shared model connection; saved credentials use the system credential store. |
| **Settings** | Where run records are stored (the workspace directory), and the UI language. |

> The workbench uses [NiceGUI](https://nicegui.io) in **browser mode**. It listens on `127.0.0.1:8770` by default
> and requires no native window components.

### Piper live instructions

In the workbench Chat page, select 「实时指令」 and start a conversation. This mode requires a Piper arm, calibrated wrist RGB-D, an enabled detector, an image-capable chat model, and a separately deployed Jev-compatible decision service.

The first observation moves to the observation pose and opens the gripper after feedback confirms that the jaws are empty. If the jaws may be holding an object, the conversation asks the operator to check the gripper and retry.

The operator can send instructions during pick-and-place. Pause holds at the predicted stopping point, resume continues, and cancelling the task clears remaining targets and attempts to return a held object when needed. Ending the conversation stops sending targets and releases the session lease once in-flight hardware calls finish.

`ServoBinding` runs `SafetyRail.validate_pose` for every target. Piper also checks the TIP floor and workspace in its driver, and the executor uses shared recovery. Standard chat's per-tool `StepReachRail` cap, tracing and diagnosis apply to the stepagent chat path. See [Live instruction configuration](../reference/agent-config.md#live-instruction-configuration).

---

## 2. Install

### Install GUI dependencies

The existing workbench is independent of the heavier GPU stack and installs on its own (it needs `nicegui`, `fastapi`,
`pillow`, `httpx`, `keyring` and `markdown2`).
In your conda environment (default name `jiuwensymbiosis`):

```bash
pip install -e ".[gui]"
```

> If the selected workbench is missing NiceGUI, startup preflight shows a dialog suggesting
> `pip install -e ".[gui]"` (visible even from a desktop icon with no terminal).

### Select a GUI plugin

The unified launcher defaults to the existing `workbench`. List the installed GUI plugins, or select one explicitly:

```bash
jiuwensymbiosis-gui --list-guis
jiuwensymbiosis-gui --gui workbench
python -m jiuwensymbiosis_gui --gui workbench
```

To select another plugin, install its distribution and documented dependencies in the same Python environment, then run
`jiuwensymbiosis-gui --gui <plugin-key>`. Each plugin owns its UI framework and front-end dependencies; installing a
plugin does not make its UI framework a dependency of every other GUI. The launcher starts only the selected plugin.

To build another interface, see [Add a GUI Plugin](add-gui.md) for an installable example and testing rules.

`python -m jiuwensymbiosis.gui` remains as a temporary compatibility shim. New launch scripts should use
`python -m jiuwensymbiosis_gui` or `jiuwensymbiosis-gui`.

### Install a desktop launcher (recommended)

```bash
bash scripts/install_desktop_entry.sh
```

Afterwards, search the system's **application menu / activities list** for **"Jiuwen Symbiosis"** to open it, or right
click to **pin it to the dock**. The icon and launch paths are generated dynamically from the real local paths, so
switching machines or clone directories needs no edit.

Uninstall:

```bash
bash scripts/install_desktop_entry.sh --uninstall
```

> The desktop icon launches through `scripts/launch_gui.sh`, which activates the conda environment `jiuwensymbiosis`
> automatically (set `JIUWEN_CONDA_ENV=<your-env-name>` if yours is named differently) and runs the repository's **live
> source** — editing code or upgrading (`git pull` / switching branches) takes effect the next time you open it, with
> **no reinstall and no uninstall first**. Only moving or renaming the repository directory requires re-running the
> install script so the paths regenerate.

---

## 3. Run examples

These commands open `http://127.0.0.1:8770` in your browser by default.

```bash
# 1) Desktop icon: click "Jiuwen Symbiosis" in the application menu
# 2) Console script
jiuwensymbiosis-gui --gui workbench
# 3) Module entry point
python -m jiuwensymbiosis_gui --gui workbench
# 4) Launcher script (activates the conda environment, runs repository source)
bash scripts/launch_gui.sh
```

### Run a task

1. On startup you land on **Home**, with the body defaulting to *Piper 6-axis arm* and the task to "pick up the box".
   Choose your body and task.
2. Use **Models** to configure and apply the model endpoint and API key. In **Configuration**, set the wrist camera
   serial and use the raw YAML editor for the CAN interface. Form edits use the adapter's hardware settings
   in a nonempty `env.cfg.low_level` mapping or at the top level for a flat configuration.
3. For a Piper vision task, activate CAN, connect the wrist RealSense and prepare a
   [local or remote detector](remote-inference.md). See the root `README` and `configs/piper/` for setup and calibration.
4. Under "Configuration → task instruction", enter the action you want the agent to perform, e.g. "place the black box
   on the white box". A missing field, an empty string or YAML `null` selects the task's default instruction.
   The workbench rejects whitespace-only text, booleans, numbers and lists. Enter an instruction if the task
   has no usable default.
5. Select **▶ Run**. The workbench offers [diagnosis and one-click fixes](#automatic-error-diagnosis-and-one-click-fixes)
   for common problems such as a missing vision model.

![GUI run page with camera view, step-by-step timeline, and success state](../../images/gui-run.png)

Both Run and Rerun validate the instruction, configuration and device binding before asking a tool to release
hardware or ending an idle conversation. If Runtime has stopped accepting new jobs after a storage error, the
workbench keeps the current conversation and tools active. Set the workspace in **Settings**. Host-owned fields
such as `workspace` are rejected inside the YAML `agent` block, even when set to `null`.

For tasks without vision, select **禁用视觉服务** under **Configuration → 机器人参数**. Subsequent runs and conversations
disable detection and set `camera_serial: null` on Piper and SO-101. This prevents Piper from opening the camera
even if `CAMERA_SERIAL` is set. With the switch off, Piper accepts the environment override for a missing serial or
a string value. An explicit YAML `null` still disables the camera. Cruzr's ROS cameras operate independently of
this switch. At connection time Cruzr still tries to capture waist and head frames for warm-up.

When the YAML omits `adapter`, the form uses the selected robot to identify SO-101 camera settings.
Use `camera.serial` and `camera.calibration` or the flat keys `camera_serial` and `calib_path`.
If both spellings of a field have the same value, the form updates both. If the values conflict,
keep only one spelling in the raw YAML.

### Chat and device access

For standard chat, select "💬 开始对话" on Home or "▶ 开始对话" on Chat. Each sentence starts a stepagent turn in the same connected
session. Chat uses tool mode, disables skills and the in-process code tool, and enables visual feedback only when
configured explicitly. Configuration shows the task settings. See the [chat overrides](../reference/agent-config.md#workbench-chat-page).
The prompt asks the model to answer questions without moving and to start movements from the current position.
Actual motion depends on the tools and their checks.

- **Movement limits.** `StepReachRail` caps tip displacement at 350 mm by default. Set `gui.chat_max_step_mm` under
  **Configuration → 安全与反馈**. The cap applies to each `goto_xyzr`, `goto_pose` and `move_direction` call. Joint-space
  moves have no such distance cap. After a refusal, all later motion, grasp and manipulation calls in that turn are
  rejected, including joint, base, lift, waist and end-effector operations. Reads and perception remain available.
  The message asks the model to describe the target and seek confirmation. The next sentence starts a fresh turn.
- **Stopping.** Steps appear before their actions start. "■ 结束对话" cancels the wait for the model and requests a
  stop. The turn makes no further calls and marks pending steps as having no result. Actions that check cancellation,
  including the Piper gripper, can end a wait early or stop issuing further commands. Already issued commands may
  still take effect. The device is reusable only after in-flight work ends and cleanup is confirmed. Leaving the
  active Chat tab, quitting the app or an unexpected turn failure also ends the conversation and triggers cleanup.
  The page explains failures. An error reply from the model affects only that turn.
- **Switching operations.** An idle conversation yields to Run, Rerun, Return to start and Tools operations once
  their preparation succeeds. An invalid configuration, a tool that cannot release hardware or a stale start pose
  leaves the conversation intact. If a turn is running, chat is closing or another local operation holds the hardware,
  the page refuses the request and names the holder. Admission checks devices held by other programs after the
  conversation yields. A refusal then names the busy device, and the conversation has already ended.
- **Refreshing and using multiple pages.** Disconnecting or refreshing the browser keeps the session open.
  Reopening attaches to it without replaying earlier messages. Only the most recently attached page accepts input
  and shows new messages. Earlier pages retain the messages already displayed. Any open page can end the
  conversation from its Chat tab.

---

## 4. Other features

### Shared model settings

On **Models**, select a preset or choose **添加自定义供应商** to save an OpenAI-compatible provider.
Enter a name, API base URL and key. Keep any version prefix such as `/v1` and omit `/chat/completions`.
The optional website link is for browsing only. Select **获取模型列表** or enter a model ID manually.
Choosing a provider, fetching models and using **读取任务模型到表单** only update the draft.

You can edit or delete a saved provider. Changing only its name or website preserves the model selection,
list and TLS settings. Switching providers or changing the endpoint or key clears the old list.
The form ignores results from an earlier configuration. Changing the scheme, host or port also clears
the old key and re-enables TLS verification. Deleting a preset leaves the active model unchanged.

- **仅本次应用** applies the connection on this page until reload without accessing the credential store.
- **应用并保存模型** applies it only after saving succeeds. A failed save leaves the active model unchanged.
- **使用任务自身模型** switches this page back to each task's YAML model without deleting saved settings.
- **忘记已保存设置** deletes the saved model and all custom providers, and clears the API key in the draft and
  the active shared model. Re-enter the key before using the shared connection again.

Changes apply to future runs, reruns and chats on this page. Running tasks, open conversations and other
pages keep their settings. Temperature, token limits and additional request parameters stay in
**Configuration**. The CLI still uses its own configuration.

The workbench saves the endpoint and key together in the system credential store. It never falls back to
plain-text storage. On opening or reloading the page, automatic restore waits up to three seconds and
ignores late results. On Linux it skips locked Secret Service collections and avoids opening KWallet.
If restore fails or times out, use the task model or **仅本次应用**.

To unlock the store, choose **从钥匙串恢复（可能解锁）**. Manual restore, saving and forgetting settings can
prompt for authorization. Wait for manual restore to finish before starting a task or switching models.
If you cancel the prompt, you can still enter the connection details manually.

### Inspect each step

Every step in the **Run** page's right-hand timeline can be expanded: it shows that step's **raw tool name, arguments,
AI explanation, duration, and return value / error**. Clicking a historical step also switches the camera panel back to
**the frame from that moment** ("↩ back to live view" returns to live).

### Replay history

**History** scans `<workspace>/traces/*.json`. Select a trace and choose "🌐 open replay in browser" for a
self-contained HTML replay. If `agent.modules.tracing.dir` points elsewhere, traces written there do not appear
automatically in History.

Tracing is off by default. Set `enabled` to save the trace JSON. To include images, enable `save_frames` as well
and make sure a camera is available.

```yaml
agent:
  modules:
    tracing:
      enabled: true
      save_frames: true
```

### Automatic error diagnosis and one-click fixes

When a run fails, the bottom "run details" drawer switches automatically to the **error diagnosis** page, translating
the technical error into one plain sentence + the steps to handle it, and offering a **one-click fix** for common
problems:

- **Vision detection model not ready / download timed out**: either "auto-detect" a directory of already-downloaded
  GroundingDINO / SAM2 and other vision models and fill it in directly, or "switch in one click" to a domestic mirror
  and re-download.
- Other recognized cases: detector startup failure / occupied port, model authentication failure (API key), inability to
  reach the model service, insufficient GPU memory, robot connection failure — each with a diagnosis and a suggestion.

Diagnostics do not bypass robot safety or silently rerun a motion. Review the proposed action and hardware state before
trying again.

---

## 5. Notes

- Override the listening address and port with `--host` and `--port`. A non-loopback address may expose the
  workbench to other hosts. Use `--no-browser` to suppress automatic browser launch.
- **conda environment**: `launch_gui.sh` and the desktop icon default to `jiuwensymbiosis`; override with
  `JIUWEN_CONDA_ENV`.
- **Language**: the interface is Simplified Chinese.
- The workbench calls Runtime in-process. Each page uses its own cursor to read task events from the workspace's
  `runtime/jobs.sqlite3`. Previews live in `runtime/frames/`. Startup errors, return-to-start and chat use local queues.
- Workbench modules live in `jiuwensymbiosis_gui.workbench`. Hardware-free workbench tests live in `tests/gui/workbench/`.

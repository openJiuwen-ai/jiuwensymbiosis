# 接入一个 GUI 插件

[English](../../en/how-to/add-gui.md) | 中文

本文说明如何把一套独立界面作为已安装的 GUI 插件接入 JiuwenSymbiosis。本文只覆盖插件契约、共享运行时和测试边界；具体产品界面由插件自己设计。可运行样例见 [`examples/gui_plugin`](../../../examples/gui_plugin/README.md)。

## 插件边界

GUI 插件是独立 Python distribution，通过 `jiuwensymbiosis.gui` entry point 注册。插件使用核心包提供的轻量契约 `jiuwensymbiosis_gui.plugin`，声明 `GuiSpec`，并提供接收 `LaunchOptions` 的 `main(options)`：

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

在插件的 `pyproject.toml` 声明入口，入口名称必须与 `GuiSpec.key` 相同：

```toml
[project.entry-points."jiuwensymbiosis.gui"]
example = "my_gui.plugin:describe"
```

`describe()` 会在启动器列出和验证插件时调用，因此只应导入契约和轻量模块。把 NiceGUI、Qt、WebGL、点云或其他专属 UI 依赖延迟到所选插件的启动路径中加载。插件框架依赖需写在各自 distribution 的 `dependencies` 或 extra 中，不要加入核心包依赖。插件版本不兼容时应抛出带安装说明的 `StartupError`。

启动器从当前 Python 环境发现已安装 entry point。各插件的依赖虽然可以分别写在包元数据中，但同一个进程只有一套 Python 包版本；若两个界面要求互不兼容的同名依赖版本，应将它们安装到不同虚拟环境，再从对应环境启动。启动器不会为每个插件自动建立独立解释器。

## 安装和选择

在仓库根目录安装核心开发包与示例插件：

```bash
python -m pip install -e ".[dev]"
python -m pip install -e examples/gui_plugin
python -m jiuwensymbiosis_gui --list-guis
python -m jiuwensymbiosis_gui --gui example \
  --gui-config examples/gui_plugin/jiuwensymbiosis_example_gui/configs/self-check.json \
  --workspace /tmp/jiuwensymbiosis-example --no-browser
```

工作台插件单独需要 NiceGUI，可安装 `pip install -e ".[gui]"`；仅使用无 NiceGUI 依赖的插件时不需要安装该 extra。统一启动参数、默认工作台以及临时兼容入口见 [GUI 配置和启动](configure-gui.md) 与 [CLI 参考](../reference/cli.md)。

实际任务运行时，用 `--config` 指向机器人运行 YAML：

```bash
python -m jiuwensymbiosis_gui --gui example \
  --config configs/piper/piper.yaml \
  --workspace /tmp/jiuwensymbiosis-example
```

`--gui-config` 仅传给所选 GUI，适合保存布局、主题或插件自己的参数；它不替代 `--config`，也不会自动把真实适配器变成 mock。样例中的 `self-check` 只验证插件选择和 Runtime 的空闲生命周期，不连接机器人。真实执行需要有效的 `--config`，以及对应适配器和模型的运行依赖。

启动器选择插件后只调用其 `main(options)`。插件启动时加载自己的界面依赖，建立 `Runtime`，校验配置并准备 binding，然后启动自身 UI。退出时必须调用 `Runtime.close()` 并等待正在执行的任务完成安全收尾。不要让浏览器连接断开自动释放硬件资源。

## 通过共享 Runtime 执行任务

界面应把用户命令交给统一 Runtime，而不是自己构建 Agent、Planner、Rails 或 `RobotSession`。不同 GUI 通过 Runtime 共享任务状态和本机资源准入；已接入的官方 CLI 目前只共享本机资源准入，仍保留各自执行和输出，不会写入 Runtime 的 job 记录。

可用 `Runtime.submit_task(..., outcome=...)` 传入[验收条件](check-task-outcomes.md)的内层对象，如 `{"requires": ["body.home"]}`（需要相应状态测量能力）。条件参与请求去重，改变条件时应使用新的 `request_id`。请求验收后，显示任务的最终阶段和各项判定，证据不足时为 `incomplete`。内置工作台仅提供宿主编程传参和结果展示，任务页面尚无条件编辑入口。

下面用 `start_ui_event_loop` 表示插件自己的 UI 生命周期；实际页面回调调用 `submit`、`read_job`、`cancel`，而 Runtime 在整个 UI 存活期间保持打开：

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

`submit()`、`read_job()` 和 `cancel()` 可供 UI 事件处理器调用。阻塞的 `wait_for_job()` 适合命令行脚本或测试，勿在事件循环线程中调用。上例在 UI 事件循环退出后等待收尾。一次 `close()` 超时不会释放资源。若 `closed=false` 且 `blocked=true`，示例会报错退出，宿主应禁用自动重启并检查阻塞原因。

新任务需要其他会话让出硬件时，可先调用 `Runtime.check_new_task()` 检查 Runtime 是否正在关闭或已报告存储故障。检查不占用设备。`submit_task()` 先识别重复请求，再为新任务重新检查。

`prepare_binding()` 解析并冻结配置，不连接硬件；每次任务提交时 Runtime 再做资源准入，获准后才创建 session 并执行。binding 固定有效配置、来源路径、工作区和设备资源身份，避免页面改配置或环境变量变化后任务被静默切换到另一台设备。不同 GUI 应使用同一个标准配置和 workspace 语义。

未传工作区时，Runtime 和绑定共用 `runtime.default_workspace()`，当前为 `~/.jiuwensymbiosis/gui_workspace`。插件要显示默认目录时应调用该接口。工作区内的 `runtime/jobs.sqlite3` 保存任务与事件，`runtime/frames/` 保存预览。单独启用的执行追踪默认写入 `traces/`。

重跑或编辑后执行时，应将配置快照和它当前的来源路径一起交给 `prepare_binding()`，不要沿用另一份配置的来源目录。设备相关环境变量在有效配置构建时捕获，驱动和子进程也必须使用捕获值；例如 Cruzr 的 `ros_domain_id` 未显式配置时取当时的 `ROS_DOMAIN_ID`（默认 0）。

`request_id` 用于网络重试去重，同一 ID 携带不同内容会冲突。处理准入错误时要区分 `ResourceBusyError`（资源目前正在使用）和 `ResourceBlockedError`（上次收尾未确认），捕获这两个基类就够了；它们的子类 `ProcessSlotBusyError` / `ProcessSlotBlockedError` 进一步说明占用者是本程序的另一个操作（占着本进程唯一的硬件槽，或它的收尾未确认，不论经由哪个 Runtime），而不是别的程序。这四个异常都由 `jiuwensymbiosis.runtime` 导出，供插件捕获；blocked 状态需要检查并确认真实清理，不能删除占用记录来强行继续。取消是协作式停止，收到取消请求后仍需等待清理结果。

任务终态和 `run_finished` 表示执行结果。正常情况下，Runtime 在释放前登记产物、保存结果、移除任务日志处理器，任务快照的 `cleanup.released=true` 确认本次占用已释放。启动取消且清理已确认时可正常释放。无法确认子进程退出或力矩恢复时保持 blocked，并保留原因和处理指引。

对仍在运行的任务，`cancel()` 先发出停止信号，再读取和更新任务记录。存储异常可能使调用报错，工作线程仍会等待在途操作结束并确认断开。执行侧持久化失败时，`get_runtime_state()` 的 `storage_error` 提供错误信息，该 Runtime 拒绝后续任务提交。此时任务快照可能过期，即使 `closed=true`，也应检查存储错误和资源记录。

事件读取使用 `read_events(job_id, after_seq, limit)`，通过 `next_seq` 续读。每个 job 最多保留最近 10,000 条事件；`gap=true` 表示游标之前的事件已过期，应重新读取当前 job snapshot。Runtime 还提供 `latest_frame()` 和 `read_artifact()` 读取不透明预览/trace 引用：每个 job 至多存 128 个 step frame，每个 artifact 读取上限为 32 MiB。前端应按需读取，并限制自己持有的预览缓存。

事件、日志和结果中的文本都已脱敏，Runtime 任务和工作台维护租约写进资源占用记录的收尾证据（`get_runtime_state()`、`python -m jiuwensymbiosis.runtime resources`）同样已脱敏：名为凭据的字段（`api_key`、`token` 等）整个隐去，这些字段在配置里的取值出现在文本中时替换为标记，不论长短，去掉首尾空白后的取值和 Python `repr()` 转义后的写法（反斜杠、控制字符、引号）同样替换。标记通常为 `[redacted]`；标记本身绝不含任何已配置的凭据，含有时 `Sanitizer` 依次改用 `<redacted>`、`[REDACTED]`，再不行就用凭据里都不出现的字符组成（`Sanitizer.marker`）。脱敏的对象是每个字符串值，以及 null、布尔值、整数和有限浮点数以外的其他值的 `repr()` 文本；映射的键原样保留（只有名为凭据的键整个隐去它的值），所以不要把凭据写进键里。被脱敏的文本中，凭据都会被替换，凭据在正文里相互重叠时也是如此（重叠的几处合起来覆盖的那一段替换为一个标记）；只有凭据本身含有标记里的字符时，标记边上的正文与标记拼在一起才可能又写出它。只有表示“未设置”的占位值（空串或空白，或 `ModelSpec` 默认的 `EMPTY`，不区分大小写）不在正文里替换。单条文本超过 16000 字符时先脱敏、再只截一次，保留前 16000 字符并以截断标记结尾，截断标记通常为 `…[truncated]`，按同一规则选取（`Sanitizer.truncated`）；前端据此判断内容不完整，不要把它当成原文的一部分。步骤输出摘要（`summarize_output`）按同样方式截断。官方 CLI 经自己的准入（`admitted_session`：`jiuwensymbiosis-run`、`jiuwensymbiosis-state`、`jiuwensymbiosis-calibrate-hand-eye`）写入的记录（`resources` 同样会列出它们）按准入时 binding 的配置以同样方式脱敏（手眼标定 CLI 用它建会话所读的那份 YAML），`jiuwensymbiosis-run` 还加上它实际使用的模型设置（包括 `--api-key` 或 `$OPENJIUWEN_API_KEY` 给出的 key）。无法脱敏的文本不写出原文；收尾未确认时（结束租约本身出错也算）抛出的 `ResourceBlockedError` 只以脱敏后的替身携带会话自己的异常或释放时出错的异常，替身带的 note 同样脱敏，也不带隐式 context。结束租约（`ResourceManager.finish`）期间抛出中断类 `BaseException`（如 `KeyboardInterrupt`、`SystemExit`）时不转成该错误：先把租约记为 blocked（记录里只有固定的那句没有原文的说明），异常携带的参数、`code` 属性和 note 同样脱敏、不带隐式 context，然后原样传播。收尾的其余阶段（断开、读取异常文本、脱敏、写日志）收到中断不外抛，按 fail-closed 处理（租约照常结束，文本脱敏或以固定说明代替）。

读取上限不保证 UI 延迟。展示侧自行负责帧解码与编码；现有工作台暂在 UI 轮询中同步处理，如实测卡顿再移到展示侧线程池，不阻塞核心动作线程。

资源准入覆盖 Runtime 任务以及已经接入统一准入的官方 CLI；CLI 的执行状态和输出仍由各自入口管理，不进入 Runtime job store。仅供可信 Python 工作流使用的维护操作通过 Runtime 的 maintenance 接口协调；不要把 lease、任意回调或维护接口暴露给浏览器客户端。浏览器端只提交受 Runtime 管理的单次任务并查看状态、事件和 artifact。

**内置工作台的对话是唯一的受控例外。** 它的「对话」页在多条指令之间保持同一个会话连接，而不是逐条提交单次任务。这只限于可信的内置工作台，不属于插件接口：

- 应用宿主（`AppHost`）持有对话，使用名为 `chat_session` 的 Runtime 维护租约，并按配置启用检测服务。浏览器拿不到租约、回调或维护句柄，页面只发送语句、读取对话事件。
- 运行和重跑在请求空闲对话让出设备前先校验最终指令、配置和设备绑定。指令只含空白字符，或 YAML 的 `agent` 块含 `workspace` 等宿主专属字段时，工作台保留对话并提示修改。详见[工作台使用指南](configure-gui.md)。
- 浏览器断开既不结束对话，也不释放硬件；重新打开的页面会接回它。同一时刻只有一个页面显示它：最后接回的页面接管，之前的页面保留已显示的内容，但不再接收、显示新的事件，也不再接受输入。任何已打开页面的「对话」页上的「■ 结束对话」都结束宿主持有的这段对话，无论该页是否显示它。点「■ 结束对话」、显示它的页面离开「对话」页、在对话空闲时开始运行/重新执行/回到起始位或「工具」页的工具（感知测试、手眼标定、硬件控制），或退出程序（`AppHost.close` 停止它，并报告它是否已释放硬件）时结束。普通对话某一轮意外失败时（agent 自己给出的错误答复只算这一轮失败，不在此列）它也像点「■ 结束对话」一样结束：agent 可能还在执行这一轮的一部分，而没有公开接口能指出是哪一部分，所以对话的事件循环上的任务全部取消、机械臂释放，页面说明原因。普通对话的 agent 逐个执行模型同一次回复里的工具调用（`parallel_tool_calls` 关闭）：停止与单次运动上限在每个调用执行前判断，只有后面的调用等着当前这个时，才拦得住同一回复中后面的运动。引擎在开放输入之前检查它构建出的 agent，若同时执行这些调用，就放开已占用的一切。对话正在执行一轮或正在结束、或者本程序里的其他操作占着硬件时，这些操作被拒绝，对话保持原样；这项操作自身的准备失败（配置或引擎、「工具」页放不开、起始姿态已不属于这次运行）时同样在对话让位之前拒绝。这道门只看本进程里的占用者，以本进程的 Runtime 实际持有的租约为准，不看占用记录里写的 pid（pid 会被复用，容器里的程序可能都是 PID 1）；别的程序（命令行、另一个工作台）占着同一设备时，由 Runtime 按设备的准入拒绝，页面提示写明是哪台设备；过门之后、准入之前本程序别的操作抢先占用时，提示说明是本程序的另一个操作。因为门只算本进程，空闲的对话会先让位；之后若别的程序占着这次操作需要的另一台设备，准入仍会拒绝，而对话已经结束。
- Piper 的实时指令复用相同的宿主和租约，执行过程中仍接受输入。Jev 兼容服务负责解析指令，执行器通过 `ServoBinding` 逐点校验并使用共享恢复。单次工具位移上限、Trace 和诊断用于普通对话。参见[实时指令配置](../reference/agent-config.md#实时指令配置)。
- 它复用 Runtime 的日志捕获与脱敏（`runtime/log_capture.py`；页面显示的步骤、答话、安全事件和错误同样脱敏，相机画面除外；模型文本和操作员的话不截短，日志记录沿用 Runtime 对单条文本的上限，步骤输出是 Runtime 的摘要；流式答话片段按累积文本脱敏，密钥跨片段时连开头也不会显示；凭据取值不论长短都在正文里替换为 `Sanitizer` 的标记（包括去掉首尾空白后的取值，以及 Python `repr()` 转义后的写法），只有占位值（如 `ModelSpec` 默认的 `EMPTY`）除外，名为凭据的字段整个隐去；步骤输出先脱敏、再只截一次，以截断标记结尾）、收尾协议（`runtime/session_cleanup.py`）和 agent 配置块规则（`runtime_agent_block`）；它的每一轮不是 Runtime job。`jiuwensymbiosis.runtime` 导出的这些名字（`TaskEventRail`、`LogCapture`、`Sanitizer`、`settle_session`、`settle_deferred`、`with_cleanup_errors`、`runtime_agent_block`）只供这类受信的进程内宿主使用（本工作台的对话和维护工具），可能随 worker 变化，不属于插件接口，插件不应导入。`jiuwensymbiosis.agent.abstractions` 为对话导出的五个宿主函数也是如此：对话只经它们读 rail 上下文、检查自己构建出的 agent，不直接接触 openjiuwen。它们是 `force_finish_requested`（钩子是否要求 agent 结束）、`is_streaming_invocation`（本轮是否使用流式调用）、`model_response_text`（读取模型响应中的文本字段）、`write_stream_chunk`（往本次调用的 stream 写一块）和 `tool_calls_run_one_at_a_time`（agent 是否逐个执行同一次回复里的工具调用），只供受信的进程内宿主复用，不属于插件接口。
- 普通对话使用流式调用时，会在派发动作前等待步骤通知进入工作台事件队列。通知写入或交付超时（共 5 秒）时，工作台停止本次对话，跳过尚未派发的动作。此处只确认入队，无需等待浏览器渲染。

这一例外的代价：每一轮和事件都不进 job store，没有持久记录，也不能按游标回看；重新打开的页面看不到之前的消息。Runtime 提供多轮会话任务（一次准入、多次提交、事件持久化）后，对话页迁回 Runtime。插件不能使用这一例外，仍按上文提交 Runtime 单次任务。

示例 HTTP 页面只绑定 `127.0.0.1`，并对写请求校验 `Host` 与精确同源 `Origin`，不开放 CORS。采用其他传输方式的插件也必须明确监听范围、写请求来源校验和认证边界；不能把本机可信假设扩展成网络服务假设。

## 依赖和故障隔离

插件入口的 `describe()` 不能依赖所选 UI 框架，因此 `--list-guis` 可在未安装 NiceGUI 或其他可选界面包时显示插件。只有选中插件后才导入它的 `main` 及专属组件；缺少所选插件依赖时给出明确安装命令。

如果新增 GUI 依赖需要与工作台完全不同的 Python 版本或不兼容依赖版本，使用单独虚拟环境安装该插件和核心包。entry point 发现范围是当前解释器，不会自动跨环境导入插件。

## 测试边界

- `tests/unit_tests/` 测核心 Agent、Runtime、适配器、准入和无 GUI 依赖的行为，运行 `make test-core`。
- `tests/gui/` 测启动器、插件安装/发现，以及需要 GUI 可选依赖的界面和接入行为，运行 `make test-gui`。
- `make test` 默认只运行核心测试，仅需 `.[dev]`；安装 `.[dev,gui]` 后可用 `make test test-gui` 运行两个无硬件套件。核心 CI 与 GUI CI 分开运行。`make test-all` 还会收集 integration 测试，需准备对应依赖及环境。
- 插件专属的 view/layout 测试放在 `tests/gui/<plugin>/components/`；其他 GUI/plugin 测试放在 `tests/gui/<plugin>/unit/`。Runtime、资源准入与核心行为仍放在 `tests/unit_tests/runtime/`。
- 从 `jiuwensymbiosis.gui` 迁移的测试应改为导入 `jiuwensymbiosis_gui.workbench`；只有兼容期入口测试继续实际执行旧模块转发。不要在核心单元测试中导入 NiceGUI 或具体工作台页面。

旧 `python -m jiuwensymbiosis.gui` 入口目前只用于迁移兼容；新安装、文档和测试使用 `python -m jiuwensymbiosis_gui` 或 `jiuwensymbiosis-gui`。兼容 shim 移除后会以迁移说明公告。

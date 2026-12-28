# Agent 与框架 API 参考

> 类别：Reference。本页以 `jiuwensymbiosis/__init__.py`、`jiuwensymbiosis/agent/` 的公开导出和函数签名为基线。

## 导入入口

常用入口可直接从根包导入：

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

根包还重导出 Core 的 `AgentRail`、`Tool`、`ToolCard`、`LocalFunction` 和本仓定义的 `ToolOutput`。
`jiuwensymbiosis.agent.abstractions` 另导出 `force_finish_requested`、`is_streaming_invocation`、`model_response_text`、`write_stream_chunk` 和 `tool_calls_run_one_at_a_time`，它们只供受信的进程内宿主（如工作台的对话）复用，不属于插件接口，见[接入一个 GUI 插件](../how-to/add-gui.md#通过共享-runtime-执行任务)。
默认使用 Python Core（`openjiuwen==0.1.17`）。使用 Rust Core 时，需另行安装适配当前平台及解释器的 `openjiuwen-py`，并在导入前设置 `SYMBIOSIS_CORE_BACKEND=rust`。详见[切换 Python Core 和 Rust Core](../how-to/switch-agent-core.md)。

## 单机器人调用与兼容性

`jiuwensymbiosis.agent` 的星号导入仅包含 `RobotSession`、`RobotAgentConfig`、`ModelSpec`、`build_model`、两个 builder 和两个任务入口。旧名称仍可显式导入。旧的 `create_deep_agent` 名称指向单机器人工厂。技能模式仅支持只读 `auto_list`，`list_skill(query)` 返回全部符合能力条件的技能，`skill_tool` 按需读取原文。

- 一次性任务使用 `run_robot_task`。多轮对话复用同一 Agent 和 `conversation_id`，最后一轮结束后调用 `await agent.close()`。Agent 只释放自己创建的 Core 会话。显式传入的 Core 会话由调用方释放。
- 每个 Agent 独立注册工具。需要隔离可变业务状态时，请为每个 Agent 创建不同的工具实例。
- 工具参数必须是完整的 JSON 对象。拒绝截断参数和隐式工具重试。模型可以在下一轮提交修正后的新调用。
- 未提供取消令牌时，同步动作在调用线程执行，阻塞期间事件循环无法抢占它。Runtime 和工作台使用取消令牌跟踪在途动作，超时后等待实际执行结束才释放硬件。
- `jiuwensymbiosis.agent.cancel` 导出只读协议 `CancellationSignal`。`current_cancel_token()` 返回当前信号，未绑定时返回 `None`。协作式操作可调用 `is_set()` 或 `raise_if_set()`。需要发起取消的宿主应保留原始 `CancelToken` 并调用其 `set()`。
- 每个进程选择一次后端。导入时去除两侧空白并转小写。支持 `python` 和 `rust`。未设置时使用 Python，显式空值和未知值会报错。Rust 绑定缺失或不兼容时导入失败，不会回退到 Python。

自定义系统提示词中的 `{{conversation_id}}` 使用调用方的业务 ID。Agent 为自建会话分配独立的 Core 存储键。fastagent 在同一个事件循环上执行任务回调和工具调用，跨回调保存的异步对象只能在本次任务内使用。

带 `CancelToken` 的 fastagent 在解析、感知和规划阶段检查取消请求。开始新的检测前会复查令牌。等待中的模型请求可提前结束等待。调用线程的事件循环负责取消 `BEFORE_INVOKE`、工具及工具回调。任务会等待取消处理结束，再依次尝试执行 `AFTER_INVOKE`、`post_run` 和 `close`。这些收尾操作不受同一令牌中断。同步驱动可能仍在后台运行，宿主应保留硬件租约，等待 `session.cleanup_report().pending_work` 清空，再调用 `disconnect()` 并确认 `released`。

`RobotReActAgent` 和 `create_agent` 位于内部模块 `jiuwensymbiosis.agent.harness`。应用代码请使用 `from jiuwensymbiosis.agent import build_robot_agent`。

Trace 写盘或序列化失败会记录告警。Agent 关闭后若仍有待写入的 Trace，持有它的 Session 会在断开时做最后一次尝试。若仍写入失败，Session 会释放引用，此类告警不会计入 `cleanup_report()`。请通过日志确认文件是否写入。重新构建 Agent 时，如果旧 Trace 的 `close()` 抛出异常，构建会中止，Session 保留旧 Trace 以便断开时重试清理。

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

`build_model(spec=None)` 根据该配置构造 openjiuwen `Model`。`api_base` 不应包含 `/chat/completions`。

## `RobotAgentConfig`

完整字段、默认值和依赖见 [Agent 全量配置参考](agent-config.md)。规范结构如下：

| 分组 | 字段与默认值 |
| --- | --- |
| 执行 | `execution.mode="fastagent"`；逐步设置在 `execution.stepagent`，跟踪设置在 `execution.fastagent.tracking` |
| 模型 | Python 注入 `model=None`、`model_spec=None`；逐步提示在 `execution.stepagent.system_prompt` |
| 模块 | `modules.skills/safety/recovery/visual_feedback/diagnosis/tracing`；每个模块用 `enabled` 控制 |
| 扩展 | `extra_tools=None`、`extra_rails=None`、`workspace=None`、`strict_capabilities=False` |
| 日志 | `logging.level="INFO"`、`logging.dir="./logs"`、`logging.motion_dir=None` |

`RobotAgentConfig.from_dict(data, overrides=...)` 从 YAML 的 `agent:` 映射构造配置，递归合并显式覆盖并校验类型。
仅接受分组字段，序列化使用 `to_dict()` 输出同一结构；旧字段会报错。

当环境声明任一 `motion.*`、`grasp.*` 或 `manipulation.*` 能力，或开启 `modules.tracing.enabled` 时，
两个 stepagent 构建函数都会拒绝 `execution.stepagent.parallel_tool_calls=True`。

默认 fastagent 启用 skills/safety/recovery，关闭 visual_feedback/diagnosis/tracing。
Fast path 需要提供 `model_spec`；无论 skills 是否开启，均注册动作分派工具。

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

仅关键字参数 `environment` 接受 `hardware`、`simulation`、`mock` 或 `unknown`（默认）。自定义会话查询实体真值时必须显式传入 `simulation` 或 `mock`，并满足 Env 的能力和授权要求。

| 方法 | 作用 |
| --- | --- |
| `connect()` / `disconnect()` | 幂等地管理 Env、客户端、可选本地托管进程和 Trace 生命周期 |
| `globals_provider()` | 返回代码工具每次执行时注入的 `env`、`api`、`np` 等对象 |
| `describe()` | 返回名称以及 Env/API/有效 Capability 摘要 |
| `attach_trace_rail(rail)` | 注册 TraceRail。Agent 关闭时清理，Session 断开时最后尝试保存待写入的 Trace。 |

推荐始终使用 `with session:` 管理连接。

`sidecar_starters` 是沿用的内部资源登记接口，也用于客户端上下文和关闭回调。
检测配置为 `local` 时，Session 启停本地托管子进程（sidecar）；配置为 `remote` 时，
Session 只关闭自有 HTTP 客户端，不停止外部服务，本机手动启动的 HTTP 服务也遵循此规则。

## Agent 构建与运行

```python
build_robot_agent(session, config=None) -> Any

build_robot_agent_config(
    session,
    *,
    config=None,
    name=None,
    description=None,
) -> Any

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

- `build_robot_agent` 返回封装 Core `ReActAgent` 的 `RobotReActAgent`。直接调用时，请在 `finally` 中执行 `await agent.close()`，注销本实例的工具和 Rails。调用方或 Runtime 负责管理 `RobotSession` 的连接。
- `build_robot_agent_config` 返回本仓的 `SubAgentConfig`，仅描述子 Agent 配置。多机器人任务委派待实现。
- `run_robot_task` 根据 `config.execution.mode` 选择普通 Agent 或 fast path。
- `run_fast_task` 需要显式配置。缺少 `model_spec` 或规划阶段捕获到 `RuntimeError` 时返回 `ok=False`。模式错误、Agent 构建或初始化失败可抛出异常。
- 两个入口仅在本次任务内使用显式传入的 `cancel_token`，退出时恢复宿主原有绑定。省略参数或传 `None` 会沿用 `session.cancel_token`。同一 Session 仍有活动任务或未结束的后台工作时，新任务会抛出 `RuntimeError`，`disconnect()` 会推迟清理。请勿在任务中途改写 Session 令牌。

两个运行函数在任务结束时自动关闭 Agent。`stepagent` 由 Core 按会话 ID 管理任务上下文，`fastagent` 为每次任务创建独立的 Core Session。

两个 builder 省略 `config` 时均使用 stepagent 默认值；显式配置必须满足 `execution.mode="stepagent"`。
`RobotAgentConfig()` 默认是 fastagent，直接传给这两个 builder 会在构建模型和工具前抛 `ValueError`。
模块开关按传入值生效，不会因 builder 的用途而重新计算；需要按模式分发时使用 `run_robot_task`。

### 任务验收与 Runtime

两个入口的 `outcome` 均为可选的 `Mapping[str, object]`。传入 `{"requires": ["body.home"]}` 这样的内层对象，省略时保留原有结果。声明格式、作用域和支持矩阵见[验收任务的最终状态](../how-to/check-task-outcomes.md)。

请求验收后，正常返回的任务结果附带 `outcome`（`TaskOutcome`）。取消可能先返回 `stopped` 或抛出取消异常。

| 字段 | 含义 |
|---|---|
| `run_id`、`environment` | 本次调用标识及会话环境 |
| `execution_ok` | 执行器报告的执行状态。未执行或无法确定时为 `None` |
| `status`、`task_success` | `passed`、`failed` 或 `insufficient_evidence`。仅执行成功且全部检查通过时 `task_success` 为真 |
| `checks` | 每个 `Check` 含 `check`、`status`、`source`、`expected`、`actual`。可另含 `code`、`reason`、执行器、采样时间或快照标识 |

`Runtime.submit_task(binding_id, request_id, query, *, agent_options=None, outcome=None)` 接收相同的内层对象。Runtime 将 `outcome_requested=True` 放在外层结果中。清理失败或尚未确认释放时，Runtime 记录 `blocked`，资源仍被占用。确认释放后，宿主异常为 `failed`，停止为 `cancelled`。请求验收时，仅成功的执行结果和有效的 `passed` 判定一起产生 `succeeded`。其他正常返回（含验收未通过、证据不足或判定缺失）为 `incomplete`。

Runtime 在发布前根据原始条件核对清洗后的验收结果。检查项缺失或目标被改写时不能报告 `succeeded`。公共函数 `normalize_result` 仍独立校验外部传入的映射。

### 多机器人子 Agent 的配置范围

`build_robot_agent_config` 使用 `execution.stepagent.mode`、`extra_tools` 构建工具，配置模型、迭代上限和并行开关，
并按能力和开关装配 SafetyRail、RecoveryRail、VisualFeedbackRail 及 `extra_rails`。
`modules.skills.enabled=True` 会添加 `RobotControlTool`，但不会自动附加 `SkillUseRail`。

以下单机器人构建行为目前没有在该函数中实现：生成默认系统提示词、解析或创建工作区、
调用日志配置、装配 TraceRail/DiagnosisRail，以及把 `config.strict_capabilities` 写入 Session。
`execution.stepagent.system_prompt` 按原值传给 `SubAgentConfig`（默认 `None`）。需要这些功能时，由顶层 Agent 的调用方
负责配置；严格能力检查应在连接前通过 `RobotSession(strict_capabilities=True)` 或 Session 属性启用。
不能仅设置子 Agent 的 `modules.tracing.enabled`、`modules.diagnosis.enabled` 等字段就认为对应功能已经开启。

### Fast path 最小配置

下面假设 `session` 已由适配器构造，模型服务可用；Session 连接仍由调用方管理：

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
    result = run_robot_task(session, "抓取红色盒子", config)
```

Fast path 的任务解析和规划直接读取 `model_spec` 中的 HTTP 端点参数。
只提供 `config.model` 会返回 `{"ok": False, "reason": "no_model_spec", ...}`；
自定义或离线模型仅通过 `model` 注入时，应选择 `execution.mode="stepagent"`。
`modules.skills.enabled=False` 使 fast planner 直接组合动作，不影响普通动作执行。

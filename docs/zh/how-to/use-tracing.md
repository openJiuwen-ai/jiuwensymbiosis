# 记录和回放执行轨迹

> 类别：How-to。内容以治理前原始文档为基线重组。

> LLM 驱动的机器人操作是多轮「感知-规划-执行-观测-反馈」闭环。本模块提供一个**平行 rail** `TraceRail`，通过 openjiuwen 的生命周期钩子采集每轮工具调用的完整信息，落盘为单个 JSON，并支持 CLI 回放——让一次具身 Agent 运行可记录、可持久化、可复盘。

本文集中说明开启、定位和回放轨迹的完整操作。字段、数据结构和 JSON 格式见[执行轨迹参考](../reference/tracing.md)，实现机制和设计取舍见[执行轨迹内部设计](../../../design/tracing.md)。

## 一、设计目标

| 目标 | 说明 |
|------|------|
| **结构化记录** | 每轮：`tool_name` / `input_params` / 输出摘要 / `success`/`error` / `duration_s` / `observation` 快照 / Rail 事件 / 关键日志 |
| **持久化** | 一次 invoke 写一个 JSON 到 `<workspace>/traces/`，视觉帧到 `frames/{run_token}/` |
| **可回放** | `jiuwensymbiosis-replay <trace.json>` 默认生成 HTML 回放。加 `--open` 在浏览器打开，或用 `--text` 在终端输出时间线 |
| **零侵入** | 不改任何 `@implements`、不改 env、不改其它 rail 的既有行为 |
| **默认关闭** | `modules.tracing.enabled=False`，关闭时零开销，不破坏既有部署 |
| **可控开销** | `max_entries` / `max_frames` 截断；帧落盘按帧限 |

如果工具调用被取消且结果无法确认，Trace 会将该步骤记为 `success=false`，并在 `error` 中说明原因。已经取得的结果会保留。收尾时不会为中断步骤重新读取设备。步骤结束事件只表示本次调用的记录已完成，释放硬件前仍需检查 [Session 清理状态](../reference/framework-api.md)。

---

## 二、快速上手

### 开启 trace

有两种等价方式，**推荐用配置文件**（声明式、无需改代码、可纳入版本管理）。

#### 方式一：配置文件（推荐）

将下列设置合并到任务 YAML 的 `agent.modules.tracing` 中，保留已有的 `agent` 配置。轨迹记录默认关闭。

```yaml
agent:
  modules:
    tracing:
      enabled: true
      save_frames: true
      console: true
      max_entries: 200
      max_frames: 50
      capture_loggers: ["jiuwensymbiosis"]
```

宿主解析配置后，Agent 构建器会装配 `TraceRail` 和 `TraceLogHandler`，并为已启用的相关 Rail 接入轨迹记录。fastagent 在规划和校验成功后才开始记录，规划失败时可能没有轨迹文件。

> 字段名必须符合配置结构（如 `modules.tracing.enabled`）。拼错会在加载时抛 `TypeError`，而不是静默忽略——这是有意的，避免「配了不生效」的隐蔽坑。

命令行开关（如 `--mode`、`--no-skill`、`--max-iter`、`--workspace`）会覆盖在 `agent:` 块之上，二者不冲突：YAML 定基调、CLI 做临时微调。

完整字段和约束见 [Agent 全量配置](../reference/agent-config.md)。失败诊断需要选择 `execution.mode: stepagent`，并同时开启 `modules.diagnosis.enabled` 与 `modules.tracing.enabled`。

#### 方式二：Python 代码

在 `RobotAgentConfig` 构造时直接传字段，等效：

```python
from jiuwensymbiosis.agent import RobotAgentConfig, build_robot_agent

config = RobotAgentConfig(
    execution={"mode": "stepagent"},
    modules={"tracing": {"enabled": True, "save_frames": True, "console": True}},
)


async def run_turn(session, query, conversation_id):
    agent = build_robot_agent(session, config)
    try:
        return await agent.invoke({"query": query, "conversation_id": conversation_id})
    finally:
        await agent.close()
```

`RobotAgentConfig.from_dict(mapping)` 是上述两者的统一底层：它把一个 dict（即 YAML 的 `agent:` 块）喂给 dataclass，拒绝 `model`/`model_spec`（YAML 中这两个不属于 agent 设置），未知键抛错。配置文件方式就是 demo 在内部调用它。

### trace 文件在哪

`agent.modules.tracing.dir` 可直接指定轨迹目录。未指定时，轨迹保存在工作区的 `traces/` 下。CLI 和直接构建的 Agent 按以下顺序选择工作区：

```
显式 config.workspace
  > $JIUWENSYMBIOSIS_WORKSPACE
  > ~/.jiuwensymbiosis/settings.json 里的 "workspace"
  > ~/.jiuwensymbiosis/{session.name}_workspace/      ← 最终默认
```

默认情况下，Piper CLI 真机与 `--mock` 分别使用 `~/.jiuwensymbiosis/` 下的 `piper_workspace` 和 `piper_mock_workspace`。工作台任务使用 Runtime 指定的工作区，默认为 `~/.jiuwensymbiosis/gui_workspace/`。轨迹目录中包含以下文件。

- **trace JSON**：`{run_token}.json`，每次 invoke 一个。
- **帧图片**（仅 `modules.tracing.save_frames=True`）：`traces/frames/{run_token}/step_NNN.jpg`，**每次 invoke 独立子目录**，步号跨运行不互相覆盖。

`run_token` = `{safe_cid}_{时间戳}_{微秒}_{pid}`。首帧 `step_000.jpg` 也占用 `max_frames` 额度。视觉反馈和轨迹记录复用同一步的后帧文件。达到上限后仍可向模型注入图像，注入事件中的 `frame_path` 为空。事件的 `success` 表示下一次模型调用前是否成功注入图像。

### 回放

```bash
jiuwensymbiosis-replay <trace.json>                  # 默认：生成 HTML + 打印可点击路径（不自动开浏览器）
jiuwensymbiosis-replay <trace.json> --open           # 生成 HTML 后自动用默认浏览器打开
jiuwensymbiosis-replay <trace.json> --text           # 回退纯文本时间线（帧仅显示路径）
```

默认行为：在 trace JSON **同目录**写一个**自包含 HTML**（`{run_token}.html`），每一步的 JPEG 帧以 base64 内嵌进页面，与该步的参数 / 错误 / rail 事件 / 日志融在同一张卡片里，并打印文件路径。HTML 不依赖外部图片文件，可移动/分享；目录不可写时回退到系统临时目录。

`--text` 回退到原来的纯文本时间线，帧只打印路径。

文本时间线输出示例：

```
=== Execution Trace: conv-1_20260624_105551_693633_149333.json ===
robot=test_robot  conversation=conv-1
query: pick the red box

[  1] ✅ goto_xyzr({"x": 150, "y": 0, "z": 80})
       dur=0.80s
       pose: {'x': 150, 'y': 0, 'z': 80}
[  2] ❌ close_gripper({"force_n": 10})
       dur=1.20s
       error: ValueError: gripper timeout
       rail: [ok] RecoveryRail/recover {'home_ok': True, 'released_ok': True}
       log:  [WARNING] jiuwensymbiosis.rails.recovery: home() retried

2 step(s) recorded.
```

特点：
- HTML 模式：帧与关键事件同卡，base64 内嵌，自包含单文件；路径可点击。
- 文本模式：路径在支持文件链接的终端或 IDE 里可点击打开；`rail_events` 与 `log_events` 分组显示；缺字段退化为 `"?"`。


---

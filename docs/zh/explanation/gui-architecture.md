# GUI 架构变化：任务管理从工作台移到公共层

**工作台负责交互，Runtime 负责单次任务的运行管理，既有核心负责规划、动作和硬件。**

目录上看到的是 GUI 移到根目录、增加 `runtime/`；职责上发生的是：工作台里原有的任务线程、取消、结果管理被提取出来，成为新 GUI 也能直接使用的公共能力，同时增加统一的资源使用权管理。

## 1. 一张图看懂前后变化

```mermaid
flowchart LR
    subgraph Before["以前：任务管理放在工作台里"]
        direction TB
        OldUI["工作台页面"] --> OldRun["工作台 RunEngine<br/>任务线程 · 取消 · 结果队列"]
        OldRun --> OldCore["既有核心<br/>规划 · 动作 · 硬件连接与释放"]
    end
    subgraph After["现在：GUI 调用公共任务后台"]
        direction TB
        Launcher["统一启动器：选择一个 GUI"] --> NewUI["工作台 / 已安装的新 GUI<br/>页面交互 · 请求转换 · 结果展示"]
        NewUI --> Runtime["公共 Runtime（新增）<br/>任务线程 · 取消 · 状态与事件 · 资源准入"]
        Runtime --> NewCore["既有核心<br/>规划 · 动作 · 硬件连接与释放"]
    end
    classDef added fill:#e6f3ed,stroke:#26705c,color:#173f34;
    class Runtime,Launcher added;
```

图中箭头表示普通单次任务的调用方向，执行进度和结果从 Runtime 返回 GUI。启动器每次选择一个 GUI，工作台是默认界面。对话和工具复用资源准入，各自管理执行过程。

**`RunEngine` 这个名字仍在，但职责变了：以前自己启动任务线程，现在主要把工作台表单转成 Runtime 请求，再把执行事件转成界面内容。**

## 2. 真正改变了三件事

| 变化 | 以前 | 现在 | 直接收益 |
| --- | --- | --- | --- |
| **GUI 可以替换** | 固定启动工作台 | 启动器通过插件注册发现界面，用 `--gui` 选择 | 新 GUI 可以采用自己的布局和 UI 框架 |
| **任务后台可以复用** | 工作台 `RunEngine` 管线程、取消和结果队列 | 公共 Runtime 管任务、状态和事件；工作台 `AppHost` 持有它 | 新 GUI 复用任务接口；多个页面各自读事件，不会互相取走 |
| **硬件占用统一裁决** | 各页面和入口各自协调连接、忙碌状态 | 连接前统一申请使用权，确认清理后才释放 | 同一设备被任务、工具或 CLI 占用时，其他已接入入口不能抢用 |

所以，新 GUI 需要实现自己的页面、注册启动入口、调用 Runtime。已有任务能力所需的线程、取消、事件记录和占用检查，都可以复用。

## 3. 以“点击抓取盒子”为例

1. **工作台准备请求**　运行和重跑都先由 `RunEngine.prepare()` 校验最终指令和配置，通过 `Runtime.check_new_task()` 排除已知的关闭或存储故障，再用 `prepare_binding()` 固定配置快照、来源路径、工作区和设备标识。指令不是有效文本或配置夹带宿主专属的 `agent.workspace` 时，工作台提示修改并保留空闲对话。
2. **申请使用设备**　准备成功后，工作台协调工具释放设备和空闲对话结束。随后 `Runtime.submit_task()` 申请资源，获准后创建作业记录并启动工作线程。其他程序占用同一设备时，这一步仍会拒绝提交，此时对话可能已经结束。
3. **执行任务**　工作线程创建并连接 `RobotSession`，调用 `run_robot_task()`。后者按配置分派给 fastagent 或 stepagent。执行器负责结束本次 Agent 调用，工作线程负责会话收尾。
4. **展示进度**　Runtime 记录步骤、状态和结果。每个页面通过 `read_events()` 和自己的游标读取事件。启动失败提示、回到起始位和对话使用工作台本地队列。
5. **确认释放**　工作线程等待在途操作结束，调用会话的断开逻辑。超过首次等待时限后，仍由该线程继续等待和清理。仅当清理得到确认，Runtime 才释放设备。正常情况下，页面从作业快照的 `cleanup.released` 判断本次占用是否已释放。

**点击“停止”会请求协作取消。** 支持取消的动作可提前结束等待，已发出的硬件指令仍可能生效。对于在运行的任务，`Runtime.cancel()` 在读取任务记录前就会设置取消令牌。即使存储报错，工作线程仍负责收尾。执行侧持久化失败时，快照可能过期，需检查 `get_runtime_state()` 中的 `storage_error` 和资源记录。

任务由应用进程持有。浏览器页面刷新或断开不会自动取消任务；应用退出时负责请求停止并等待收尾。

## 4. Runtime 与既有核心怎么分工

| 模块 | 负责回答的问题 |
| --- | --- |
| GUI 启动器 | 启动哪一个界面？把哪些启动参数传给它？ |
| 工作台或其他 GUI | 用户想做什么？怎样输入和展示？ |
| Runtime | 任务是否被接受？运行到哪一步？如何取消？设备能否被下一次操作使用？ |
| Agent / Planner / API / Rails | 怎样规划和执行动作？动作是否符合能力和安全约束？ |
| RobotSession / Env / Driver | 怎样连接设备、发送命令、断开和报告清理结果？ |

ActionSpec、能力门控和原有规划执行路径继续沿用。Session / Driver 补充清理结果，让 Runtime 有依据判断何时能释放资源。

以下入口共享资源准入，执行方式和会话持有者各有不同。

| 入口 | 执行和会话管理 | 进度与结果 |
| --- | --- | --- |
| 工作台「运行」 | `AppHost` 持有 Runtime。每个单次任务由工作线程连接和清理会话，执行 `run_robot_task()`。 | 作业记录与事件游标 |
| 工作台「对话」 | `AppHost` 持有 `ChatEngine`。它在 `chat_session` 维护租约下保持一次连接，复用同一个 stepagent，每轮调用 `agent.stream()`。 | 对话事件队列。每轮不创建 Runtime 作业，刷新页面后可接回会话，无法重放此前消息。 |
| 工作台「工具」 | 工作台组织感知测试、标定和硬件控制，在维护操作内管理连接。 | 各工具自己的状态和输出 |
| 任务 CLI（真实设备路径） | `prepare_binding()` → `admitted_session()` → `run_robot_task()`。CLI 通过上下文管理器负责准入、连接和收尾。 | 命令行输出，不写 Runtime 作业记录 |

对话复用 Runtime 的日志脱敏与收尾协议。该例外只适用于内置工作台，插件接入方式见[添加 GUI](../how-to/add-gui.md)。

**当前范围：** GUI 与 Runtime 在同一 Python 进程；一个进程最多执行一个硬件任务或维护操作。跨进程互斥适用于同机、同用户、共用锁目录并遵守协议的入口。此次仍由同一个发行包提供核心与工作台；独立后端服务和多机调度不属于本次变化。持续硬件连接只出现在上面所说的对话页受控例外中，插件接口不提供。

<details>
<summary>需要定位代码时：目录与关键入口</summary>

```text
jiuwensymbiosis_gui/          界面层：启动器、插件契约、工作台
  launcher.py / plugin.py    选择并启动 GUI
  workbench/                页面、交互、显示和维护工具
    app_host.py             持有应用级 Runtime、工具和对话
    run_engine.py           准备运行请求，提交任务，按游标读取事件
    chat_engine.py          管理跨轮会话、流式调用、停止和收尾

jiuwensymbiosis/gui/         旧模块启动命令的兼容转发入口

jiuwensymbiosis/runtime/     公共层：任务管理和资源使用权
  jobs.py / worker.py        提交、取消、执行协调与收尾
  bindings.py               配置快照、工作区和设备绑定
  admission.py              CLI 等入口的会话准入与收尾
  events.py / store.py       执行事实、状态和事件读取
  artifacts.py              实时预览与追踪文件引用
  resources.py              资源占用与释放判定
  log_capture.py            工作线程和对话共用的日志捕获
  session_cleanup.py        等待在途操作、断开和延后收尾

jiuwensymbiosis/agent/       既有规划、任务执行和 Session
jiuwensymbiosis/api/         既有动作契约与能力门控相关接口
jiuwensymbiosis/env/         既有硬件环境契约
jiuwensymbiosis/adapters/    各机器人实现
```

Runtime 默认工作区为 `~/.jiuwensymbiosis/gui_workspace`。工作区下的 `runtime/jobs.sqlite3` 保存作业和事件，`runtime/frames/` 保存实时预览。启用执行追踪后，追踪 JSON 默认写入 `traces/`。历史页只扫描该目录，回放中的相机画面还需要启用 `save_frames` 并实际采集到帧。

代码入口：[GUI 启动器](../../../jiuwensymbiosis_gui/launcher.py)、[RunEngine](../../../jiuwensymbiosis_gui/workbench/run_engine.py)、[AppHost](../../../jiuwensymbiosis_gui/workbench/app_host.py)、[ChatEngine](../../../jiuwensymbiosis_gui/workbench/chat_engine.py)、[Runtime](../../../jiuwensymbiosis/runtime/jobs.py)、[工作线程](../../../jiuwensymbiosis/runtime/worker.py)、[资源管理](../../../jiuwensymbiosis/runtime/resources.py)。

继续阅读：[接入一个 GUI 插件](../how-to/add-gui.md) · [完整迁移设计](../../../design/pluggable-gui.md)。

</details>

历史对比采用 2026-09-21 记录的迁移前版本 `6fba072` 和迁移后版本 `504c56c`。当前入口和职责见上文的执行流程与代码链接。

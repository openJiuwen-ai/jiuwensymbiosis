# 命令行参考

> 类别：Reference。控制台入口由 `pyproject.toml` 的 `[project.scripts]` 定义。

## jiuwensymbiosis-run（通用任务运行器）

```bash
jiuwensymbiosis-run --config configs/cruzr/cruzr.yaml --query "把箱子搬到桌上"
jiuwensymbiosis-run --config configs/piper/piper.yaml   --query "把瓶子放到左边"
```

`--config` 必填；YAML 顶层 `adapter:` 字段从注册表选中机器人（`--robot` 覆盖）。任务默认由 `--query` 给出（config 不内置任务；YAML 保留了可选的 `env.cfg.prompt` 回退），两者皆空时启动报错。其他常用覆盖项：

| 选项 | 作用 |
|---|---|
| `--robot` | 覆盖 config 的 `adapter:` 字段（piper / so101 / cruzr） |
| `--mock` | 仅 Piper 内存干跑：MockArmEnv + 离线模型；隐含 `--stepagent` |
| `--stepagent` | 强制逐 step LLM（单步调试）；默认 `fastagent`（编译一次、无逐 step LLM） |
| `--voice` / `--voice-text` / `--voice-audio-file` / `--voice-once` / `--no-wake` / `--tts` / `--asr-device` | 语音模式 |
| `--no-skill` | 关闭技能知识；fastagent 直接组合动作 |
| `--mode` | `tool` / `code` / `hybrid` |
| `--no-visual-feedback` | 关闭 VisualFeedbackRail |
| `--server-url` / `--model` / `--api-key` | 覆盖 LLM 端点/模型/key |
| `--max-iter` / `--workspace` / `--debug` | 迭代上限、工作区、日志级别 |

`--mock` 使用离线模型和 Mock 环境；`--control-hz`/`--servo-step-mm` 调 fastagent 实时伺服。

Agent 字段与默认值见 [全量配置参考](agent-config.md)。fastagent 默认开启技能规划；`--no-skill` 改为直接组合动作，动作分派器始终保留。
CLI 从顶层 `model:` 和显式 LLM 参数构造 `ModelSpec`；Python 调用者需自行提供 `model_spec`。
`--mode`、`--max-iter`、`--control-hz`、`--servo-step-mm` 仅在显式传入时覆盖 YAML。

## piper-pick-demo

```bash
piper-pick-demo --config PATH [--query TEXT | --voice ...] [--mock]
```

向后兼容别名，指向同一个通用 `run_task.py`（`jiuwensymbiosis-run`）。

## jiuwensymbiosis-replay

```bash
jiuwensymbiosis-replay TRACE_JSON [--open] [--text]
```

默认生成自包含 HTML 回放并打印路径；`--open` 生成后自动用默认浏览器打开；`--text` 输出终端时间线。

## jiuwensymbiosis-gui

```bash
jiuwensymbiosis-gui --list-guis
jiuwensymbiosis-gui --gui workbench --config configs/piper/piper.yaml
python -m jiuwensymbiosis_gui --gui workbench
```

`--gui` 选择已安装的 GUI 插件，默认值为 `workbench`；`--list-guis` 列出可用插件。`--config`、
`--workspace`、`--host`、`--port` 和 `--no-browser` 用于配置所选界面；`--gui-config` 用于传入插件专属配置，
是否支持取决于所选插件。启动器只加载所选插件的应用入口。插件及其依赖需安装在同一 Python 环境；
`.[gui]` 提供当前工作台使用的 NiceGUI 依赖。

`python -m jiuwensymbiosis.gui` 暂时作为兼容转发入口保留，转发到统一启动器。

## 手眼标定

安装 `.[calib]` 后提供三个入口：

```bash
jiuwensymbiosis-calibrate-hand-eye --collect-poses OUTPUT --config RUNTIME_YAML [--import-poses INPUT]
jiuwensymbiosis-calibrate-hand-eye --auto WAYPOINT_ARCHIVE --config RUNTIME_YAML --confirm-estop
jiuwensymbiosis-calibrate-hand-eye --replay STATION_ARCHIVE [--config RUNTIME_YAML]
```

`jiuwensymbiosis-calibrate-hand-eye` 是 mount-neutral 统一入口；相机安装方式来自运行时配置或 archive，不能由命令行覆盖。`--collect-poses --import-poses INPUT` 不连硬件，只把自描述 waypoint archive 规范化到 OUTPUT。`jiuwensymbiosis-calibrate-eye-to-hand` 使用相同流程并强制要求 `eye_to_hand`；`jiuwensymbiosis-calibrate-eye-in-hand` 对 archive 模式（`--collect-poses`/`--replay`/带参 `--auto`）强制要求 `eye_in_hand`，其余调用走 legacy Piper 向导并打印兼容提示。

退出码：`0` 成功或 dry-run 通过，`1` 执行错误，`2` preflight 契约失败，`3` 只生成不可加载的 REVIEW/candidate 报告。

图形界面的「工具 → 手眼标定」向导驱动的是同一套工作流，并额外提供标定板 PDF 生成与示教期实时角点反馈；首次标定建议从向导开始。

## 自省工具（jiuwensymbiosis-actions / -skills / -state）

```bash
jiuwensymbiosis-actions --vocabulary [--json]                       # 共享动作词表（无机器人）
jiuwensymbiosis-actions --config configs/cruzr/cruzr.yaml [--json]  # 门控到一个本体的动作词表
jiuwensymbiosis-skills  [--json]                                    # 技能库 + 契约
jiuwensymbiosis-state   --config configs/cruzr/cruzr.yaml [--json]  # 实时世界状态（会连接硬件）
```

这三者是规划器 / 编码智能体读取的机器可读视图（见[架构指南：两级自主规划](../explanation/architecture.md#two-tier-planning)）：一个动作是什么、一条技能有什么前置条件、当前世界都在哪个位置。

带 `--json` 时 stdout 只有 JSON 文档，导入期、运行期日志以及会话托管子进程的输出都写到 stderr，因此 `jiuwensymbiosis-skills --json | jq` 可直接使用。不带 `--json` 时第三方终端日志可能与表格共用 stdout；需要被程序解析时请用 `--json`。

## 技能金丝雀（jiuwensymbiosis-canary）

```bash
jiuwensymbiosis-canary SKILL_DIR_OR_SKILL.md [--capabilities cap1,cap2] [--allow-builtin] [--json]
```

`jiuwensymbiosis-canary` 加载技能目录或 markdown 草稿，不调用模型。全部门禁通过退出码 `0`，任一未通过 `2`，用法错误（缺参数、路径不存在）`1`。目录、`SKILL.md` 或 `.md` 草稿里的无效 UTF-8 都是内容错误，不是用法错误：load 失败，退出码 `2`。

门禁顺序：`load`、`contract_consistency`、`reparse`、`capability_gate`、`name_safe`。

**加载与名称。** frontmatter 必须能解析，且 `name` 必须是字符串。目录（含 `SKILL.md` 路径，它选定的就是该目录）在 `name` 与目录名不一致时 load 失败。markdown 草稿用 frontmatter 的 `name` 作为技能名。名称还须匹配 `^[a-z][a-z0-9_]{0,62}$`。`visual_pick`、`visual_place`、`transport` 在包装目录之外默认保留，需 `--allow-builtin` 才能占用。

**契约。** 四个字段是 `requires`、`provides`、`invalidates`、`invalidates_locations`。有工作流时，canary 用与 `parse_sequence` 相同的效果做模拟，这四个字段必须一致。工作流是第一段能解析成 JSON 列表的 `json` 围栏，或 `sequence` 为列表的对象。某一围栏解析失败时，若后面还有围栏能给出该列表，则跳过坏围栏；若每段 JSON 围栏都解析失败，契约和重解析都失败。不是列表、也没有 `sequence` 列表的 JSON 不算工作流。没有工作流时，契约和重解析两门都通过，不做模拟。

**重解析。** 同一序列从声明的前置条件再交给 `parse_sequence`。工作流里出现的每个 effector，载荷 token 还会以 `payload.*:effector` 的形式种进初始状态，与 `parse_sequence` 的查找方式一致。已知特殊动作（`track_detect`、`track_grasp`）不会被隐式授权，也不会被当成一份空契约通过。派生或重解析抛出的 `ValueError`、`TypeError`、`AttributeError`、`KeyError` 记为这两门失败，不打印 traceback。

**能力。** 没有工作流时，门禁读 frontmatter 声明的 `capabilities`（满足任一即可）。声明为空表示通用；省略 `--capabilities` 则不做机器人过滤。有工作流时，门禁读该工作流里动作的能力，因此空的 frontmatter 列表不能让只具备 `vision.detection` 的机器人通过 `close_gripper`。

**`--json`。** stdout 是一个 JSON 对象：`{"ok": true|false, "checks": [{"name", "ok", "detail"}, ...]}`，顺序与上面的门禁一致。用法错误是 stderr 上的文本，不是这个对象。不加 `--json` 时，stdout 是 `PASS` 或 `FAIL`，再加每门一行。

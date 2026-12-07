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

## 任务成功判定（jiuwensymbiosis-outcome / jiuwensymbiosis-eval）

```bash
jiuwensymbiosis-outcome --checks checks.yaml --mock [--run-result run.json] [--json]
jiuwensymbiosis-eval --suite suite.yaml [--json]
```

这两条命令都只评 **内存里的 MockArm 会话**，不是真机路径。`jiuwensymbiosis-outcome` 必须带 `--mock`；eval 的每条用例都会自己建一份 mock。会话构造在随包的 `jiuwensymbiosis.testing.outcome_session` 里；导入失败时进程退出码 `1`，给出可读原因，不打 traceback。

### jiuwensymbiosis-outcome

`--checks` 是 YAML 或 JSON 文件（`.json` 按 JSON 解析，其余按 YAML）。文档可以是一份 spec 映射、非空 spec 列表，或 `{"checks": <spec 或列表>}` 包装。包装上的 `name` 只在内层是映射时生效；用 `name` 去包一份列表是用法错误，请把 `name` 写在每条 spec 上。`checks` 旁边出现任何额外字段（包括 `require_token`、`sequence_okk` 这类拼写错误）都是用法错误。`checks` 若再和 `require_tokens`、`forbid_tokens`、`sequence_ok` 或 `entity` 同时出现，同样是用法错误：这些字段不会被收下后丢掉。

| 字段 | 含义 |
|---|---|
| `name` | 可选，会出现在报告行前缀里。 |
| `require_tokens` | 必须已经为真的自身状态 token（`payload.held`、`payload.clear`、`payload.stowed`、`body.home`）。缺失或 unknown 都算判定失败。 |
| `forbid_tokens` | 必须已经能证明不成立的 token。观测到该 token 会失败；**unknown 也失败**——空观测不能当成「不存在」。只有观测到互斥 token（例如 `payload.clear`）时，才能认定 `payload.held` 不在。 |
| `sequence_ok` | 默认 `true`。只有给了 `--run-result` 才会检查；没有 run result 时跳过。 |
| `entity` | 一个映射或列表。需要能力 `simulation.truth`。 |

`entity` 字段：

| 字段 | 含义 |
|---|---|
| `name` / `kind` | 至少要有一个。列举时按 `next_offset` 翻页（每页 20 条，最多 64 页 / 1280 行），并把列表返回的 `snapshot_id` 传给 `sim_get_entity_state`。 |
| `exists` | 默认 `true`。 |
| `z_min_mm` / `z_max_mm` | 几何中心高度闭区间，单位毫米。 |
| `center_mm`（别名 `center`） | 期望几何中心 `[x, y, z]`，单位毫米，必须是有限值。 |
| `tolerance_mm` | 相对 `center_mm` 的允许距离。写了中心时默认 `5`。必须为正，且依赖 `center_mm`。位姿约束要求 `exists: true`。 |

位姿只读 `center_m`（米）或测试假数据上的 `center_mm`。没有 `center_m` 就判无法判定；不会用作者坐标系里的 `position_m` 顶替。真值里的 NaN、Inf 或非数值记为判定失败（退出码 `2`），不是用法错误。规格本身不合法（未知字段、非法 token、文件里的 `center_mm` 非有限）才是用法错误，退出码 `1`。

`--run-result` 是 JSON 文件，内容至少含 `{ok: bool}`。把 `run_sequence` 的返回值写成这个文件即可，不能把返回值对象直接当参数传入。`--json` 时 stdout 只打 `OutcomeReport`：`{ok, failed, passed}`；日志在 stderr。判定失败时仍然输出这份 JSON，退出码 `2`。

mock 真值场景里只有一个名为 `block` 的物体，几何中心在桌面上方 20 mm（边长 40 mm 的立方体）。

退出码：`0` 规格成立，`2` 判定失败，`1` 用法错误（规格不合法、缺少 `--mock`、文件不存在、随包 mock 不可用）。`--help` 退出码 `0`。

### jiuwensymbiosis-eval

`--suite` 是 YAML/JSON 用例列表，或 `{"cases": [...]}`。每条用例：

| 字段 | 含义 |
|---|---|
| `name` | 必填，非空。 |
| `checks` | 必填，格式与 `--checks` 相同。 |
| `setup.gripper` | 可选，`held` 或 `clear`。 |
| `sequence` | 可选动作列表，走 `parse_sequence` / `run_sequence`（不调模型，recovery 关闭）。 |

`--json` 时 stdout 是 `EvalReport`：`{ok, passed, failed, cases}`，每条 case 为 `{name, ok, failed, passed}`。某条用例在构造会话、setup、跑序列或判定时抛错，只记该条失败，其余继续，进程退出码 `2`。非法套件/checks 规格是加载阶段的用法错误，退出码 `1`，后面的用例不会跑。随包 mock 导入失败仍是整条命令退出码 `1`。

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
| `--outcome PATH` | 单次文本任务的验收文件（`.json`、`.yaml` 或 `.yml`），与语音输入模式互斥 |
| `--stepagent` | 强制逐 step LLM（单步调试）；默认 `fastagent`（编译一次、无逐 step LLM） |
| `--voice` / `--voice-text` / `--voice-audio-file` / `--voice-once` / `--no-wake` / `--tts` / `--asr-device` | 语音模式 |
| `--no-skill` | 关闭技能知识；fastagent 直接组合动作 |
| `--mode` | `tool` / `code` / `hybrid` |
| `--no-visual-feedback` | 关闭 VisualFeedbackRail |
| `--server-url` / `--model` / `--api-key` | 覆盖 LLM 端点/模型/key |
| `--max-iter` / `--workspace` / `--debug` | 迭代上限、工作区、日志级别 |

`--mock` 仅支持 Piper。按 `--robot` 优先于配置文件的规则选定本体，其他本体在绑定设备前以退出码 2 拒绝执行。`--control-hz` 和 `--servo-step-mm` 调整 fastagent 实时伺服。

Agent 字段与默认值见 [全量配置参考](agent-config.md)。fastagent 默认开启技能规划；`--no-skill` 改为直接组合动作，动作分派器始终保留。
CLI 从顶层 `model:` 和显式 LLM 参数构造 `ModelSpec`；Python 调用者需自行提供 `model_spec`。
`--mode`、`--max-iter`、`--control-hz`、`--servo-step-mm` 仅在显式传入时覆盖 YAML。

### 带验收条件的退出码

文件只包含根键 `outcome`，例如 `{"outcome":{"requires":["body.home"]}}`。至少声明一项 `requires`、`forbids` 或 `entities` 条件。状态依赖 Env 的测量能力，实体仅可使用已授权的仿真真值。见[验收任务的最终状态](../how-to/check-task-outcomes.md)。

| 退出码 | 使用 `--outcome` 时的含义 |
|---|---|
| 0 | 验收通过。没有可打印答复时输出“任务验收通过。” |
| 1 | 能力预检拒绝、执行或清理失败、条件未满足、证据不足或结果无效 |
| 2 | 命令行或配置错误，包括不合法的验收文件及与语音模式混用 |
| 130 | 任务取消 |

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
jiuwensymbiosis-skills  --recall "任务描述" [--recall-k N] [--config YAML] [--json]  # 按任务词面召回技能，打印名字和分数
jiuwensymbiosis-state   --config configs/cruzr/cruzr.yaml [--json]  # 实时世界状态（会连接硬件）
```

这三者是规划器 / 编码智能体读取的机器可读视图（见[架构指南：两级自主规划](../explanation/architecture.md#two-tier-planning)）：一个动作是什么、一条技能有什么前置条件、当前世界都在哪个位置。`--recall` 不调用模型，按任务文本给已注册技能打词面分，并打印选中的名字和分数。文本是表头 `# recalled skills (n)` 下面的制表符分隔 `name`、`score`、`description`。`--json` 打印由这三个字段组成的 JSON 数组。成功时退出码为 0，打出 0 条时也是 0。

不带 `--config` 时，`--recall` 用默认下限和 `k`（`execution.fastagent.recall`，默认 `k` 为 8、`min_score` 为 0.005）给整个注册库排名，不套能力门，并且总会按 `k` 截断，小库不会整库透传。`--recall-k` 覆盖 `k`，必须是 ≥ 1 的整数，更小的值退出码为 2。带 `--config` 时，采用该文件里的 `recall.k` 和 `recall.min_score`（`--recall-k` 仍可覆盖 `k`），并套用与规划器相同的能力门。`recall.enabled: false` 只让规划器不再截断；`--recall` 仍会打印。只带 `--config`、不带 `--recall` 时，这份配置被忽略。规划器看到的是能力门之后的库，并且在 recall 关闭或门后技能数不超过 `k` 时不截断。

带 `--json` 时 stdout 只有 JSON 文档，导入期、运行期日志以及会话托管子进程的输出都写到 stderr，因此 `jiuwensymbiosis-skills --json | jq` 可直接使用。不带 `--json` 时第三方终端日志可能与表格共用 stdout；需要被程序解析时请用 `--json`。

## CAN 链路扫描与命名（jiuwensymbiosis-can）

```bash
jiuwensymbiosis-can scan  [--listen-s 0.3] [--json]                      # 只读：列出 CAN 链路、USB-CAN 适配器序列号和每条链路上的 Piper 状态
jiuwensymbiosis-can rules [--bitrate 1000000] [--output FILE [--force]]  # 生成按适配器序列号保持链路名的 udev 规则；只写 FILE
```

`scan` 列出本机每条 SocketCAN 链路：USB-CAN 适配器序列号、USB 端口、链路状态、比特率和控制器状态（`ERROR-ACTIVE` 为正常）。链路是否 up 以它的 UP 标志为准，取自 `ip`，拿不到时取 sysfs 的 `flags`：bus-off 的链路仍是 up（operstate 显示 DOWN），会被监听，控制器状态显示 `BUS-OFF`；没有 up 的链路不监听。其余每条链路上，`scan` 只收不发地监听 `--listen-s` 秒（0.05 到 60），并解码 Piper 主动广播的帧：控制模式、臂状态、6 个关节角、各电机是否使能、驱动器电压的最低值，以及按关节列出的通信丢失、超限和驱动器故障。故障列出监听期间出现过的所有标志，其余各项取最新值。没有收到驱动器帧的关节会被点名（`J3 driver not heard`）：它的故障是未知，不是没有。没有 Piper 广播的链路显示 `no Piper heard in <t> s (<n> frames)`；扩展帧、远程帧和错误帧不计入。

Piper 主控以固定的 200 Hz 发送状态和关节反馈（AgileX 在 piper_sdk issue #130 中针对关节和电机反馈说明了这一频率；台架抓包测得状态帧也是 200 Hz），驱动器状态帧（`0x261`–`0x266`）约 40 Hz。状态帧频率超过 240 Hz、同时收到两组反馈 ID，或者状态、关节、驱动器状态 ID 上出现其他长度的帧时，`scan` 报告这条链路上不止一个发送方，不解码关节角和使能状态，因为两台臂各自的最新帧拼在一起，会被读成一台并不存在的臂。240 Hz 刚好高于一台臂在最短监听时间内能测到的频率，而读取前丢失的帧只会让测得的频率变低。本机接收队列满而丢帧时（内核会计数，`SO_RXQ_OVFL`），同样分不清一个还是两个发送方：`scan` 给出丢帧数，不解码状态，请重新监听。经 SDK `MasterSlaveConfig` 的反馈偏移移到 `0x2B1…` 或 `0x2C1…` 的反馈组会被解码，并标明偏移量；piper_sdk 的默认解析器不读取这些 ID。

以下情况不在 `scan` 的支持范围内：Piper 与 AgileX 底盘或示教臂（主臂）共用一条总线，它们的帧可能使用相同的 ID，结果不可靠。同一条总线上的主臂和从臂会发出两组反馈，报告为不止一个发送方，不解码。

`scan` 只接收 CAN 帧，不改变链路状态，可在其他进程驱动机械臂时运行。
读取链路信息无需提权。被动监听要求宿主机或容器允许打开 SocketCAN 原始套接字（`AF_CAN`、`SOCK_RAW`）。
监听遇到权限错误时，可以按运行环境排查。

- 在宿主机上，如果有授权且 CLI 来自可信的系统安装，可用 `sudo jiuwensymbiosis-can scan` 以 root 身份重试一次。
- 在容器里，请管理员确认安全策略允许打开 `AF_CAN` 套接字。如果部署还要求 `CAP_NET_RAW`，请将该权限授予扫描进程，
  例如启动 Docker 容器时加 `--cap-add=NET_RAW`。

`--json` 的标准输出是纯 ASCII 数组，每行包含 `link`（含 `is_up`）、`decoded` 和 `listen_error`。
链路被跳过或监听失败时，`decoded` 为 `null`，`listen_error` 说明跳过原因或套接字错误。
监听成功时 `listen_error` 为 `null`，解码结果包含 `enabled` 和 `frames_dropped`。
丢帧计数不可用时，`frames_dropped` 为 `null`，接收仍继续。
单条链路失败仍会输出其他链路的结果，退出码为 0。用法错误的退出码为 2。
设备和链路名称里不可打印的字符会被转义。此命令只加载 Piper 帧解码模块。

内核默认名（`can0`、`can1`）随插入顺序变化，手工 `ip link set … name` 起的名字在重新插拔或 USB hub 复位后也会丢失。`rules` 为每条已有人工命名的链路生成一条 udev 规则：按适配器的完整 USB 序列号和通道（`dev_port`）匹配，把链路命名为当前名字，并以 `--bitrate` 启动。比特率必须是标准 CAN 比特率（10000、20000、50000、100000、125000、250000、500000、800000 或 1000000；默认 1000000，即 Piper 的速率），因为控制器设不了的速率会在每次插入时失败，链路一直 down。`rules` 不调用 `ip` 查询。以下链路不写入规则，并在输出里以 `#` 注释说明原因：名字是内核形式 `canN` 的链路，包括手工起的 `can5` 这类名字（注释给出改名命令）；名字不是 1–15 个 ASCII 字母、数字、`_` 或 `-` 的链路；读不到 USB 序列号或通道的链路；序列号含有 ASCII 字母、数字和 `._:-` 以外的字符（包括空白）或长于 126 个字符的链路（udev 按 glob 比较匹配值，序列号按设备报告的原样使用，只去掉内核加的结尾换行）；以及报告相同序列号和通道的链路。这种重复只在同时插着的适配器之间发现。驱动不按通道设置 `dev_port` 时（较旧的 gs_usb 驱动），双通道适配器的两条链路报告同一个通道：两条都不写入，并注明这一原因，`rules` 不退而使用其他属性。

安装会整体替换规则文件。为了不丢掉此刻拔下的适配器的规则，`rules` 在已安装的 `/etc/udev/rules.d/70-jiuwensymbiosis-can.rules` 可读时读取它，保留当前没有插着的适配器通道的规则，除非当前插着的某条链路已经用了那个名字。若某个适配器通道只有一条匹配链路，且暂时使用内核默认名，也会保留其旧规则。该规则在下次重插时生效，安装命令只重启本次人工命名的链路。按 udev 的方式分行，即只在换行处分行；以反斜杠结尾的行和 udev 接在它后面的那一行都不保留。只读取 `rules` 写出格式的规则行，包括当前格式（`ip link set dev NAME`）和早先的格式（`ip link set NAME`）；其中每个值都重新经过同样的字符和范围检查，保留的规则按当前格式重新生成，不原样复制。每条保留的规则和每个丢弃的规则行都以 `#` 注释说明原因；注释行和空行直接丢弃，不加说明。注释是合法的 udev 注释，不带 `--output` 时 stdout 可以直接保存为规则文件。

带 `--output FILE` 时，规则写入 FILE。FILE 所在目录及其上面的每一级目录都必须只有你和 root 能改动：属于你或 root，并且其他用户不能写入，除非像 `/tmp` 那样设置了粘滞位。可被组写入的目录，只有当你是该组唯一的成员时（umask 002 系统中每个用户自己的组）才算你的。否则其他用户可能在你以 root 身份安装之前把文件换掉，`rules` 会拒绝写入：请改用私有目录。FILE 是符号链接时，既不会经由它写入，也不会替换它；已存在的 FILE 只有在是你的普通文件、没有其他硬链接、并以 `rules` 写出的文件头开头时才会被替换（`--force` 只放宽文件头这一条）。新内容先写入同一目录下的新文件并同步到磁盘，再替换 FILE，因此写入失败时旧文件保持完整。安装前先查看 FILE 的内容。

`rules` 打印的安装命令引用实际写入的文件绝对路径。命令先复制到 udev 目录内的临时文件，核对内容的 SHA-256 与生成时一致后，再替换已装文件并重新加载规则。对本次人工命名的链路逐条重放 add 事件（`udevadm trigger --settle`），确认链路已 up 且实际比特率符合配置后才处理下一条。安装或重新加载失败时，命令会在停用任何链路之前退出。命令需要 sudo，由操作员执行。应用规则前先停止占用这些链路的会话。规则和命令都用系统 `ip` 的绝对路径，链路名放在 `dev` 后。

`rules` 打印或写出规则时退出码为 0；没有任何规则可写、`/usr/sbin`、`/sbin`、`/usr/bin`、`/bin` 下都没有 `ip`，或者 FILE 被拒绝或无法写入（原因写入日志）时为 1；用法错误（例如比特率不在上述列表中）时为 2。

序列号标识的是适配器，不是机械臂：两台臂的 CAN 线互换后，名字跟着适配器走。分不清哪条链路接的是哪台臂时，可以对照 `scan` 显示的关节角和两台臂的实际姿态，或者只插一个 USB-CAN 适配器后再运行 `scan`（拔下适配器会中断正在驱动该臂的进程）。

## 技能金丝雀（jiuwensymbiosis-canary）

```bash
jiuwensymbiosis-canary SKILL_DIR_OR_SKILL.md [--capabilities cap1,cap2] [--special-ops op1,op2] [--allow-builtin] [--json]
```

`jiuwensymbiosis-canary` 加载技能目录或 markdown 草稿，不调用模型。全部门禁通过退出码 `0`，任一未通过 `2`，用法错误（缺参数、路径不存在）`1`。目录、`SKILL.md` 或 `.md` 草稿里的无效 UTF-8 都是内容错误，不是用法错误：load 失败，退出码 `2`。

门禁顺序：`load`、`contract_consistency`、`reparse`、`capability_gate`、`name_safe`。

**加载与名称。** frontmatter 必须能解析，且 `name` 必须是字符串。`requires`、`provides`、`invalidates`、`capabilities` 出现时必须是列表；`requires: payload.clear` 或 `capabilities: grasp.parallel` 这种标量会让 load 失败，而不会变成空契约。`invalidates_locations` 出现时必须是布尔值；字符串 `"false"` 不是布尔值。目录（含 `SKILL.md` 路径，它选定的就是该目录）会先做路径解析再比较名称，因此在技能目录内使用 `SKILL.md` 和 `.` 时用的是真实目录名。frontmatter 的 `name` 先 `strip()`，再与解析后的目录名比较。markdown 草稿用 strip 之后的 `name` 作为技能名。名称还须匹配 `^[a-z][a-z0-9_]{0,62}$`。`visual_pick`、`visual_place`、`transport` 在包装目录之外默认保留，需 `--allow-builtin` 才能占用。

**契约。** 四个字段是 `requires`、`provides`、`invalidates`、`invalidates_locations`。有 workflow 且其中不只是特殊动作时，canary 用与 `parse_sequence` 相同的效果模拟其中的普通步骤，这四个字段必须一致。只含特殊动作的 workflow 跳过这次比较。工作流是按顺序扫描到的第一段能解析成 JSON 列表的 `json` 围栏，或 `sequence` 为列表的对象。解析失败的围栏，以及不是列表、也没有 `sequence` 列表的 JSON，会在后面还有围栏能给出该工作流时被跳过。找不到工作流、且至少有一段 JSON 围栏解析失败时，契约和重解析都失败。找不到工作流、且没有围栏解析失败时，契约和重解析两门都通过，不做模拟。

**循环。** `loop.detect` 只能使用普通动作。`--special-ops` 可授权顶层步骤和循环体中的 `track_detect`、`track_grasp`。能力和前置条件检查覆盖检测动作与循环体。首次检测可能就没有目标，因此 `provides` 只保留所有退出路径都能保证的状态。例如，检测到目标才执行一次 `close_gripper` 的循环，不能保证退出时持有物体。

**重解析。** Canary 根据工作流实际需要，把声明的载荷前置条件分配给对应的末端执行器，再将同一序列交给 `parse_sequence`。例如，左手空闲、右手持物时，初始状态使用 `payload.clear:left` 和 `payload.held:right`。同一执行器的 `payload.clear` 与 `payload.held` 或 `payload.stowed` 互斥。Python 调用方显式提供的 `initial_tokens` 不会自动补全，也必须满足互斥约束。

已知特殊动作（`track_detect`、`track_grasp`）默认不授权。不传 `--special-ops` 时，契约和重解析都失败，不会被当成一份空契约通过。workflow 里只有这些特殊动作、且每一个都列在 `--special-ops` 中时，四个字段的契约比较被跳过，重解析只做 schema 检查。混合 workflow 里，特殊步骤不参与这四个字段，但 `home` 这类普通步骤仍会派生 `requires`、`provides`、`invalidates`、`invalidates_locations`，并必须与声明一致。普通 workflow 即使带了 `--special-ops` 也仍然做契约比较。`--special-ops` 里出现 `track_detect` 和 `track_grasp` 以外的名称是用法错误（退出码 1），即使当前 workflow 没有调用它。派生或重解析抛出的 `ValueError`、`TypeError`、`AttributeError`、`KeyError` 记为这两门失败，不打印 traceback。

**能力。** frontmatter 声明的 `capabilities` 是独立的 requires-any 门，有没有工作流都生效：机器人至少要具备其中一项。声明为空表示通用。工作流不会替换这组声明。工作流另外加一道 all-of 门，读的是它实际调用的动作能力：每一项都必须在机器人上，失败时列出缺的那些。`track_detect` 往这道 all-of 里加上 `motion.servo` 和 `vision.detection`；机器人带 `vision.eye_to_hand` 时这个动作不可用。eye-to-hand 只能走 `track_grasp`。`track_grasp` 的 all-of 是 `motion.servo`、`vision.detection`、`vision.eye_to_hand`，并且还要具备 `grasp.parallel` 或 `grasp.suction` 之一。能力门是必要条件：caps 过了，不表示技能一定能执行。伺服绑定（`get_pose` 再加一个 servo sink）和 tracking 开关无法从 caps 推出，runner 在同一条能力规则上再判断这两项。空的 frontmatter 列表不能让只具备 `vision.detection` 的机器人通过 `close_gripper`。工作流和机器人只有部分交集时，也不能放过声明能力里缺项的技能。两道规则都要通过。省略 `--capabilities` 则不做机器人过滤。

**`--json`。** stdout 是一个 JSON 对象：`{"ok": true|false, "checks": [{"name", "ok", "detail"}, ...]}`，顺序与上面的门禁一致。用法错误是 stderr 上的文本，不是这个对象。不加 `--json` 时，stdout 是 `PASS` 或 `FAIL`，再加每门一行。

## jiuwensymbiosis-memory

采集、回放和检查空间证据。 [空间观测证据](../how-to/spatial-memory.md)

| 子命令 | 行为 |
| --- | --- |
| `capture OUTPUT --map-frame NAME` | 默认采集 10 帧静止观测，间隔 0.5 秒，深度步长 4。 |
| `replay SEQUENCE OUTPUT --detections DIR` | 将冻结掩码回放到新的结果目录。默认要求序列的帧目录位于 `OUTPUT` 的父目录内。若序列在其他位置，用 `--evidence-root` 指定共同上级目录；若每帧自带 RGB-D 数据，也可用 `--inline-payload`。默认生成报告。 |
| `status DATABASE` | 查询数据库计数和范围。 |
| `query DATABASE [--label LABEL] [--near X Y Z]` | 筛选实体。邻近查询默认半径为 1 米。 |
| `entity DATABASE ENTITY_ID` | 读取实体记录。 |
| `visualize DATABASE OUTPUT` | 导出 HTML 查看页，使用 --snapshot 可附加 PNG。 |
| `evaluate SUMMARY ANNOTATIONS` | 评估独立标注的标签和实体对。 |

成功时输出 JSON 并返回 0。命令行参数解析错误返回 2，未处理的运行错误返回 1。用 `子命令 --help` 查看全部选项。

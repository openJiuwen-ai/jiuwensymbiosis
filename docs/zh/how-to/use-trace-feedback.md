# 使用 Trace Feedback Loop

> 本模块把 `TraceRail` 从「可回放记录」升级为**双层反馈系统**：
>
> - **在线**：`DiagnosisRail` 在失败步后把当前参数 + 相关历史 + 系统状态回灌下一轮 LLM，让模型当次就能自纠正。
> - **离线**：`analyze_traces` 批量聚类多次运行的失败 step，产出失败报告和人审用的 SKILL.md 补丁建议。
>
> 采集层（`TraceRail` / trace JSON 格式 / 回放）见[执行轨迹参考](../reference/tracing.md)；设计原理见[Trace Feedback Loop 设计](../../../design/trace-feedback-loop.md)。本文只讲怎么用。

---

## 一、两层反馈总览

| 层 | 模块 | 运行时机 | 产物 | 谁看 |
|----|------|----------|------|------|
| **在线** | `DiagnosisRail` | 单次失败后、下一轮 LLM 前 | 合成 user 诊断消息 | LLM（当次自纠正） |
| **离线** | `jiuwensymbiosis.trace_feedback` + `scripts/analyze_traces.py` | 批量 trace 分析 | `failure_clusters.json` / `failure_report.md` / `skill_patch_proposals.md` | 工程师（人审改 SKILL.md） |

两层共享同一个 trace substrate（`TraceRail` 落盘的 JSON），互不依赖：你可以只开在线，也可以只跑离线分析已落盘的 trace。

---

## 二、在线模式：DiagnosisRail

### 2.1 它做什么

工具调用失败时，`DiagnosisRail` 在**下一轮 LLM 调用前**追加一条合成 user 消息，内容三段：

1. **当前失败步**：工具名、参数、rail/log 事件、错误。
2. **相关历史（因果链）**：最近 N 条同工具名或同类 rail 事件的 step，提示「是否反复失败」。
3. **系统状态**：RecoveryRail 的 home/release 结果 + 当前 pose，提示「机械臂状态已变化」。

LLM 看到这些就能换参数 / 换策略，而不是盲目重试。诊断消息有 token 软上限，超限按「历史 → 系统状态」顺序丢弃，**始终保留当前步**。

### 2.2 开启（配置文件，推荐）

在任务 YAML 的 `agent:` 块加两个字段：

```yaml
agent:
  modules:
    tracing:
      enabled: true
    diagnosis:
      enabled: true
      max_chars: 1500
      history_steps: 3
      history_kinds:
      - reject
      - recover
  execution:
    mode: stepagent
```

`modules.diagnosis.enabled` 依赖 `modules.tracing.enabled`；tracing 关闭时启用诊断会报错。诊断仅支持 stepagent。

### 2.3 开启（代码）

```python
from jiuwensymbiosis.agent import RobotAgentConfig

config = RobotAgentConfig(
    modules={'tracing': {'enabled': True}, 'diagnosis': {'enabled': True}},
    execution={'mode': 'stepagent'},
)
```

### 2.4 失败通道（两种都覆盖）

| 类型 | 触发 | 典型场景 | 诊断来源 |
|------|------|----------|----------|
| **Type A（catch-path）** | 工具把异常转成 `ToolOutput(success=False, error=...)` | SKILL 模式 `RobotControlTool` 派发 | `tool_result.error` + 当前 entry |
| **Type B（传播）** | 异常逃逸出工具 / before-hook | 非 SKILL 直接暴露 `@implements`；`SafetyRail` 的 `before_tool_call` 以 `AbortError` 中止，逃逸到调用方的是 cause `SafetyViolationError`（仍是 `ValueError` 子类） | `ctx.exception` |

同一 step 不会重复注入（per-step 幂等标记）。

### 2.5 fast path 行为

fast path（`run_fast_task`）没有逐步 LLM 调用，不允许启用 `modules.diagnosis.enabled`。fast path 支持 TraceRail 落盘，其 trace JSON 可以纳入离线分析。

### 2.6 诊断消息长什么样

```
### 诊断：上一步失败
[diagnosis] step failed: goto_xyzr
  error: SafetyRail: z=-50 below z_floor=10
  params: {'x': 150, 'y': 0, 'z': -50, 'r': 0}
  rail: SafetyRail/reject {'tool_name': 'goto_xyzr', 'reason': 'z=-50 below z_floor=10'}

### 相关历史（可能反复失败）
  - #2 goto_xyzr({'x': 120, 'y': 0, 'z': -40, 'r': 0}) → FAIL: SafetyRail: z below floor

### 系统状态
  pose: {'x': 120.0, 'y': 0.0, 'z': 80.0}

请据此修正参数或换策略，不要用相同参数重试。
```

---

## 三、离线模式：analyze_traces

### 3.1 它做什么

把一批 trace JSON 加载、抽取每个失败 step、按归一化签名聚类，产出三份报告：

| 文件 | 内容 | 给谁 |
|------|------|------|
| `failure_clusters.json` | 机器可读的聚类结果（signature / count / examples / affected conversations） | 后处理脚本 |
| `failure_report.md` | 人读报告：概览 + 每 cluster 的工具/rail/reason/参数桶/证据 step | 工程师复盘 |
| `skill_patch_proposals.md` | 人审用的 SKILL.md 补丁建议：模板 diff + 锚点 + 风险 + 验证建议 | 工程师改 skill |

**不自动改任何源文件**——所有建议都写 reports，人审后手动改 SKILL.md。

### 3.2 快速上手

```bash
# 分析整个 trace 目录
python scripts/analyze_traces.py \
  --trace-dir ~/.jiuwensymbiosis/piper_workspace/traces \
  --out reports/trace_feedback/latest \
  --min-cluster-size 3

# 调试单条 trace
python scripts/analyze_traces.py --trace path/to/one_trace.json --out /tmp/out
```

输出在 `--out` 目录（默认 `reports/trace_feedback/latest`）。

### 3.3 CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--trace-dir <DIR>` | — | trace JSON 目录（取顶层 `*.json`，不递归） |
| `--trace <FILE>` | — | 单条 trace JSON（调试用，与 `--trace-dir` 二选一） |
| `--out <DIR>` | `reports/trace_feedback/latest` | 输出目录 |
| `--min-cluster-size <N>` | `3` | 聚类最小样本数，低于此不报告 |
| `--context-steps <N>` | `2` | 失败 step 前后保留的上下文步数（evidence 的 before/after_context） |
| `--match-skills` | 关闭 | 用成功的 `skill_tool` 加载记录填写 `target_skill`（`skill_name` 与 summary 对照）。使用全量 evidence，不是报告里最多 3 条 example。该 cluster 全部失败都同意同一个唯一技能才写入，否则保持 `<unresolved>` 并在 `risks` 列出候选 |

### 3.4 退出码

| 退出码 | 含义 |
|--------|------|
| `0` | 正常完成。包括「有合法 trace 但没失败 step」——输出空报告，不是错误 |
| `1` | 输入错误：路径不存在 / 未给 trace 来源 / 加载后无合法 trace（含目录有 json 但全坏） |

### 3.5 聚类规则（FailureSignature 怎么算）

同一 signature 的失败聚成一类。signature 由这些字段组成：

| 字段 | 来源 | 归一化 |
|------|------|--------|
| `tool_name` | entry | 原值 |
| `rail_name` / `kind` | 首个 `success=False` 的 rail event（仅 SafetyRail/reject 当根因；RecoveryRail/recover 是 remedy，不当根因） | 原值 |
| `reason_norm` | SafetyRail 取 `detail["reason"]`，否则取 `entry.error` | `trim+lower` + 数值替换成 `<num>`（`z=-50 below z_floor=10` → `z=<num> below z_floor=<num>`） |
| `param_bucket` | `input_params` 的运动/视觉字段 | 数量级桶（见下） |

**param_bucket 归一化**（只做 trace 内可定的，不读 env/config）：

- `x`/`y`/`z`/`r`：正负零（`neg`/`pos`/`zero`）+ 数量级（`abs<1` / `1-10` / `10-100` / `>=100`）
- `q`：长度 + 是否非有限
- `object_name`/`target`/`prompt`：trim+lower；超 40 字符取 `sha256` 前 8 位（跨进程稳定，不用 builtin `hash()`）
- 缺失字段不进入 `param_bucket`；字段存在但值为 `None` 记为 `<none>`，非有限数值记为 `<nan>`/`<inf>`

效果：`z=-50`、`z=-99`、`z=-20` 的同 reason SafetyRail 拒绝聚成一类。

### 3.6 补丁建议模板（SkillPatchProposal）

每类 cluster 生成一条 proposal，按 failure pattern 选模板：

| pattern | 建议方向 |
|---------|----------|
| SafetyRail/reject，reason 含 z/floor/below | SKILL.md 补 `z ≥ env.z_min_safe` 预检 |
| 同上，含 x/y/out of bounds | 补 workspace XY 边界约束 |
| 同上，含 joint/limit/q | 补 `move_joint` 的 `q` 长度/范围校验 |
| 视觉工具（`analyze_scene`/`get_grasp_info_simple`/`pixel_to_base_xyz`）失败 | 补视觉确认步骤或 prompt/target 消歧 |
| 兜底 | 复核 reason_norm，加 guard/retry/参数约束 |

**全局 post-process**：任何 cluster 的 examples 里出现 `RecoveryRail/recover` 事件，都追加「建议在『## 失败处理』补『动作失败后重新 `get_observation` 确认末端空载与位姿再继续』」。

`target_skill` 默认仍是 `<unresolved>`。轨迹 JSON 没有单独的 current-skill 字段，也不能凭工具名去猜（`goto_xyzr` 好几个技能都会用，猜错比留空更糟）。只有给 `scripts/analyze_traces.py` 加上 `--match-skills` 时，才读取**成功**的 `skill_tool` 步骤：若带 `input_params.skill_name`，用这个精确名字，并与 summary 里的目录尾段或 frontmatter `name` 对照，对不上就不当证据；没有这个参数（或它不是可用字符串）时，才回退到 summary——先用结构化 `data.skill_directory` 的最后一段（JSON 解码，含 Windows/`\\uXXXX` 路径），再看 `---` frontmatter 块里的 `name:`（允许可选引号）。其它工具的 `input_params` 或输出不算已加载。该 cluster 的**全部**失败样本（不是报告里最多 3 条 example）都指向同一个唯一技能才写入；有的样本缺证据、有的指向别的技能、或同一次失败前加载过多个技能，都保持 `<unresolved>`，风险文案按原因分开写，不把“只有一个候选”说成“不止一个技能”。开关默认关闭，也不改 SKILL.md。

`FailureSignature.skill_hint` 保持为空：聚类仍按失败模式，不按技能。`--match-skills` 改 `SkillPatchProposal.target_skill` 和托管风险行（唯一加载、候选、截断），不写 `skill_hint`。`failure_clusters.json` 和 `skill_patch_proposals.md` 不是同一字段。

### 3.7 报告长什么样

**`failure_report.md`**：

```markdown
# Trace Failure Report

- traces analyzed: 3
- failed steps clustered: 3
- clusters: 1

## Cluster 1 — goto_xyzr / SafetyRail / reject

- count: **3**
- affected conversations: ['c0', 'c1', 'c2']
- reason (normalised): `z=<num> below z_floor=<num>`
- param bucket: `x=pos/>=100, y=zero/abs<1, z=neg/10-100, r=zero/abs<1`

- **t0.json:step 1** — goto_xyzr
  - error: `SafetyRail: z=-50 below z_floor=10`
  - rail: SafetyRail/reject {'tool_name': 'goto_xyzr', 'reason': '...'}
```

**`skill_patch_proposals.md`**：

```markdown
## Proposal 1 — target: `<unresolved>`

- confidence: **medium**
- summary: 3 次 SafetyRail/reject 失败（z=<num> below z_floor=<num>），建议人审定 skill 后改 SKILL.md。

### Proposed diff (human review required)

```
在相关 SKILL.md 的『## 参数取值约定』或『## 标准 Workflow』章节，补充：
调用 `goto_xyzr` 时 `z` 必须 ≥ `env.z_min_safe`，否则被 SafetyRail 拒绝。
建议加 pre-check 或失败后上抬 z 重试。
```

- evidence signatures: `goto_xyzr/SafetyRail/reject`
- example: `t0.json:step 1` — goto_xyzr: SafetyRail: z=-50 below z_floor=10

### Risks
- 建议基于聚类证据，未在真实硬件验证。
- target_skill 未自动确定，需人审确认目标 SKILL.md。
```

`confidence`：count≥5 high，3-4 medium，2 low。

### 3.8 非有限数值

离线 feedback 加载语料走严格读取。某份 trace 里如果出现 JSON 不允许的 `NaN`、`Infinity` 或 `-Infinity`，`load_trace_corpus` 会跳过这一份并记下警告，同一批里的其他文件照常读入。compare 和 replay 走宽松读取，遇到同样的常量不会把整份 trace 拒掉。

持久化时，非有限浮点写成 `{"__float__": "NaN"}` 这类标记（正无穷、负无穷对应 `"Infinity"` 和 `"-Infinity"`）。读取端不把标记还原成 float：它和碰巧同形的普通对象一样，读进来仍是字典。

---

## 四、典型工作流

### 4.1 开发期：在线 + 离线一起用

```yaml
agent:
  modules:
    tracing:
      enabled: true
    diagnosis:
      enabled: true
  execution:
    mode: stepagent
```

跑几次任务（`--mock` 或真机），trace 落盘到 `<workspace>/traces/`。然后：

```bash
python scripts/analyze_traces.py \
  --trace-dir ~/.jiuwensymbiosis/piper_workspace/traces \
  --min-cluster-size 2
```

看 `failure_report.md` 找反复失败模式，看 `skill_patch_proposals.md` 拿建议，人审后改 SKILL.md。

### 4.2 线上：只开在线

```yaml
agent:
  modules:
    tracing:
      enabled: true
    diagnosis:
      enabled: true
  execution:
    mode: stepagent
```

LLM 失败时自动收到诊断消息，当次自纠正。trace 仍落盘，供事后离线分析。

### 4.3 事后复盘：只跑离线

已有 trace JSON（不论在线模式是否开启，只要 `modules.tracing.enabled=true` 就有），直接：

```bash
python scripts/analyze_traces.py --trace-dir <trace 目录>
```

---

## 五、作为库使用（离线）

不想走 CLI，想在自己的脚本里调：

```python
from pathlib import Path
from jiuwensymbiosis.trace_feedback import (
    load_trace_corpus,
    extract_failure_evidence,
    cluster_failures,
    propose_skill_patches,
    apply_skill_matches,
)
from jiuwensymbiosis.trace_feedback.report import (
    render_failure_report,
    render_clusters_json,
    render_patch_proposals,
)

paths = sorted(Path("~/.jiuwensymbiosis/piper_workspace/traces").expanduser().glob("*.json"))
corpus = load_trace_corpus(paths)                       # 严格读取：坏 JSON 与 NaN/Infinity 都跳过
evidence = extract_failure_evidence(corpus, context_steps=2)  # 抽失败 step
clusters = cluster_failures(evidence, min_size=2)       # 聚类
proposals = propose_skill_patches(clusters)             # 生成建议（target 仍是 <unresolved>）
proposals = apply_skill_matches(proposals, clusters, corpus, evidence)  # 可选：填写 target_skill

print(render_failure_report(clusters, corpus=corpus))
print(render_patch_proposals(proposals))
```

---

## 六、不做什么（边界）

- **不**改 TraceRail / TraceEntry schema。
- **不**在 DiagnosisRail 内硬编码修复策略——它只增强 LLM 可见证据。
- **不**自动写回生产 SKILL.md——离线只写 reports。
- **不**读 env/config 做语义分桶（z floor / workspace bounds / joint limits）——离线第一版只做 trace 内可定的数量级桶。
- **不**打开磁盘上的 SKILL.md，也**不**写回。`target_skill` 默认是 `<unresolved>`。`--match-skills`（默认关闭）只读成功 `skill_tool`：有可用的 `input_params.skill_name` 时用这个精确名字，并与 summary 里的目录尾段或 frontmatter `name` 对照，对不上就不当证据；没有该参数时才回退到 summary 的 `skill_directory` 或 `---` 块中的 frontmatter `name`。该 cluster 全部失败都同意同一个唯一技能才填上，否则保持 `<unresolved>` 并按原因列出候选。截断 cluster 仍不填 target，但会列出截断样本中的候选。改托管风险行，不写 `skill_hint`。
- **不**引 LLM/VLM——离线第一版纯确定性。
- **不**引新依赖——yaml 解析 / markdown 拼字符串都用 stdlib。

---

## 七、相关文件

| 文件 | 作用 |
|------|------|
| `jiuwensymbiosis/rails/diagnosis.py` | 在线 DiagnosisRail |
| `jiuwensymbiosis/trace_feedback/analysis.py` | 离线 load/extract/signature/cluster |
| `jiuwensymbiosis/trace_feedback/report.py` | 离线 json/markdown 渲染 |
| `jiuwensymbiosis/trace_feedback/patches.py` | 离线 SkillPatchProposal |
| `jiuwensymbiosis/trace_feedback/skill_match.py` | 可选：用 trace 里的技能加载记录填写 target_skill |
| `scripts/analyze_traces.py` | 离线 CLI |
| [执行轨迹参考](../reference/tracing.md) | 采集层（TraceRail）手册 |
| [Trace Feedback Loop 设计](../../../design/trace-feedback-loop.md) | 设计原理 |

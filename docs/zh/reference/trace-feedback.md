# Trace Feedback 离线参考

[English](../../en/reference/trace-feedback.md)

本页是离线 trace 反馈的参考材料：`scripts/analyze_traces.py` 的参数、退出码、失败聚类规则和补丁建议模板。
怎么跑这条反馈闭环（在线诊断 + 离线分析）见[使用 Trace Feedback Loop](../how-to/use-trace-feedback.md)；
采集层（`TraceRail` / trace JSON 格式 / 回放）见[执行轨迹参考](tracing.md)；
设计原理见 [Trace Feedback Loop 设计](../../../design/trace-feedback-loop.md)。

- [CLI 参数](#cli-参数)
- [退出码](#退出码)
- [聚类规则（FailureSignature 怎么算）](#聚类规则failuresignature-怎么算)
- [补丁建议模板（SkillPatchProposal）](#补丁建议模板skillpatchproposal)

## CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--trace-dir <DIR>` | — | trace JSON 目录（取顶层 `*.json`，不递归） |
| `--trace <FILE>` | — | 单条 trace JSON（调试用，与 `--trace-dir` 二选一） |
| `--out <DIR>` | `reports/trace_feedback/latest` | 输出目录 |
| `--min-cluster-size <N>` | `3` | 聚类最小样本数，低于此不报告 |
| `--context-steps <N>` | `2` | 失败 step 前后保留的上下文步数（evidence 的 before/after_context） |

## 退出码

| 退出码 | 含义 |
|--------|------|
| `0` | 正常完成。包括「有合法 trace 但没失败 step」——输出空报告，不是错误 |
| `1` | 输入错误：路径不存在或加载后无合法 trace（含目录有 JSON 但全部损坏） |
| `2` | 参数错误，例如未提供 `--trace` 或 `--trace-dir`，或同时提供两者 |

## 聚类规则（FailureSignature 怎么算）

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

## 补丁建议模板（SkillPatchProposal）

每类 cluster 生成一条 proposal，按 failure pattern 选模板：

| pattern | 建议方向 |
|---------|----------|
| SafetyRail/reject，reason 含 z/floor/below | SKILL.md 补 `z ≥ env.z_min_safe` 预检 |
| 同上，含 x/y/out of bounds | 补 workspace XY 边界约束 |
| 同上，含 joint/limit/q | 补 `move_joint` 的 `q` 长度/范围校验 |
| 视觉工具（`analyze_scene`/`get_grasp_info_simple`/`pixel_to_base_xyz`）失败 | 补视觉确认步骤或 prompt/target 消歧 |
| 兜底 | 复核 reason_norm，加 guard/retry/参数约束 |

**全局 post-process**：任何 cluster 的 examples 里出现 `RecoveryRail/recover` 事件，都追加「建议在『## 失败处理』补『动作失败后重新 `get_observation` 确认末端空载与位姿再继续』」。

`target_skill` 第一版恒为 `<unresolved>`——trace 不记录激活的 skill 名，且 tool_name→skill 映射不可靠（`goto_xyzr` 多 skill 共用），错配比留空更有害。人审时定 skill。

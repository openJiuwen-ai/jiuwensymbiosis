# 验收任务的最终状态

回零动作返回后，如何确认机械臂最后仍在起始位？给单次任务传入 `outcome`。省略该参数时，保留原有结果并跳过终态采样。

执行、恢复和回调全部结束后，框架在原会话内请求新的测量，即使某个执行器没有移动也一样。抬升前确认过抓取，仍需在抬升后测量是否持物。若工具调用意外中断且未确认拒绝或完成，或设备仍有未完成的工作，框架跳过终态读取。此时即使执行成功，验收也会返回 `insufficient_evidence`。

## 无硬件试运行

从仓库根目录执行。Piper 的 `--mock` 使用内存模拟臂和离线模型。

```bash
mkdir -p outputs/outcomes
printf '%s\n' 'outcome:' '  requires: [body.home]' > outputs/outcomes/home.yaml
python examples/run_task.py --config configs/piper/piper.yaml --mock \
    --query "回到初始位" --outcome outputs/outcomes/home.yaml
```

预期退出码为 0。模拟臂从起始位启动，离线模型可能答复 `mock: no real model, task skipped`。此例只检查最终的 `x/y/z/r` 是否仍与起始位一致，不能证明曾经派发过 `home`。即使某次 `home` 已到位，后续移动也可能改变结论。

将条件改为 `requires: [payload.held]` 可验证预检失败，退出码为 1，模拟臂不会执行任务。完整退出码见[命令行参考](../reference/cli.md)。

## 描述验收条件

CLI 的 JSON 或 YAML 文件只能有一个根键 `outcome`。Python 的 `run_robot_task`、`run_fast_task` 和 `Runtime.submit_task` 直接接收该键的值。以下是一个已配置模拟会话的调用示例，调用方负责连接和清理。

```python
from jiuwensymbiosis.agent import run_robot_task

with session:
    result = run_robot_task(session, "回到初始位", config, outcome={"requires": ["body.home"]})
    verdict = result.get("outcome")
    if verdict:
        print(verdict["status"], verdict["task_success"], verdict["checks"])
```

读取超时后，退出 `with session` 或调用 `session.close()` 会在最后一项后台工作结束后自动清理。请保留设备占用，直到 `session.cleanup_report().released` 为真。若后台工作已结束但清理失败，请检查报告的 `errors`，对可重试的故障再次调用 `session.disconnect()`。单独调用 `disconnect()` 只尝试一次清理。

`requires`、`forbids` 和 `entities` 至少有一项非空。条件必须全部满足。重复键、未知字段、重复条件或互斥的必需状态会导致配置错误。

| 字段 | 含义 |
|---|---|
| `requires` / `forbids` | 状态名列表，分别要求状态为真或为假。同一状态不能同时出现于两项中。缺测不能证明状态为假。 |
| `effector` | 可选的执行器名称，限定所有 `payload.*` 条件。省略时按整机判定，例如任一夹爪持物即可证明持有，所有执行器均有空载证据才能证明全空。 |
| `sequence_ok` | 可选，只能为 `true`。附加检查 FastAgent 的序列结果。StepAgent 没有该证据，不能通过此项。 |
| `entities` | 仿真实体条件列表。每项用 `entity_id` 或唯一的 `name` 指定实体，必须声明 `evidence: simulation.truth`。 |

以下条件要求方块存在，且其中心在世界坐标系中的高度至少为 180 mm、距指定中心不超过 10 mm。仅适用于已授权且含该实体的仿真场景。

```yaml
outcome:
  entities:
    - name: cube
      evidence: simulation.truth
      min_height_mm: 180
      center_mm: [200, 0, 190]
      tolerance_mm: 10
```

`exists` 默认为 `true`。检查不存在时写 `exists: false`，省略所有几何条件。`center_mm` 为三个有限坐标，必须与非负的 `tolerance_mm` 成对出现，按三维欧氏距离判定。高度和距离检查都使用实体中心，末端到位不能替代实体测量。

## 确认证据来源

| 环境 | 内置状态证据 | 实体证据 |
|---|---|---|
| CLI Piper `--mock` | `body.home` | 不带场景，不支持 |
| `SimulationEnv` | 启用真值且绑定场景和执行器时支持 `payload.held`、`payload.clear` | 需启用并授权 `simulation.truth` |
| 内置硬件适配器 | 默认未声明 | 禁止使用仿真真值 |

`payload.stowed` 属于共享词表，内置环境目前都不提供该测量。自定义适配器通过 [Env 终态契约](../reference/adapter-reference.md)声明可测状态。实体查询另需显式设置 `RobotSession(environment="simulation")` 或 `"mock"`，提供授权、能力及查询接口。默认值 `"unknown"` 无法授权实体查询。

缺少状态提供方（`final_state_unavailable`）或不支持仿真真值（`simulation_truth_unavailable`）时，预检拒绝执行，`execution_ok` 为 `None`。如果环境能提供状态但本次样本缺失或过期，验收可能为 `insufficient_evidence`。请检查 [TaskOutcome 和 Runtime 状态](../reference/framework-api.md)，不要仅根据模型答复判断任务成功。

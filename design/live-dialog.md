# 单臂实时指令

工作台「对话」页勾选「实时指令」，再点「开始对话」。模式使用 Piper 的腕部 RGB-D 相机、已加载的手眼标定和启用的检测器。配置的回位姿态也是观察位和抓放姿态，应从上方看全桌面。抓放继续使用 Piper 的 `grasp_z_offset_mm` 和 `place_z_offset_mm`，按工位、物体和容器校核后使用。

对话模型需要支持 OpenAI 兼容的 `/chat/completions` 和图像输入。桌面观测帧会发给选中的模型服务，图中的物体属性和操作者指令会发给决策服务。Jev 服务由操作者独立部署。参考实现是 OpenJev Flash 9B v1 的 `/v1/systemone` helper（Apache-2.0），默认模型名为 `openjev-flash-9b`。OpenJev Flash 9B v1 权重采用 CC BY-NC 4.0，商业使用需要上游另行授权。上游版本和版权见 [OpenJev Flash 9B 模型卡](https://huggingface.co/openjev/OpenJev-Flash-9B#licence) 和仓库的 `Open_Source_Software_Notice.txt`。对话模型的鉴权继续使用工作台的模型设置。

决策服务通过任务 YAML 的 `live` 块设置。省略该块时，以下两项为默认值。

```yaml
live:
  decision_url: http://127.0.0.1:8364
  decision_model: openjev-flash-9b
```

全部字段、默认值和范围见 [实时指令配置](../docs/zh/reference/agent-config.md#实时指令配置)。`reviewer_timeout_s` 用于文本复核与答复，`vlm_timeout_s` 用于图像清单。指令等待新观测的时限为 `vlm_timeout_s + 15` 秒。

## 执行流程

1. 工作台复用 `ChatEngine` 对 Runtime 硬件租约、会话取消和清理的管理。决策服务预检成功后，实时模式开放输入，从观察位获取一帧腕部图像和深度。
2. `Reviewer` 生成图像清单，Piper 在同一帧上运行分割、按框重叠关联并投影。缺少分割或有效深度的物体没有动作坐标，画面截断的目标和容器不会用于抓放。若归一化框和像素框分别匹配不同对象，则该条不参与定位。尺寸门使用同一帧掩码的三维投影，尺寸不足的容器会被筛除。
3. `Decider` 通过 `/v1/systemone` 分类指令，快速更新 `TaskBelief`。云端复核确定完整目标集，只有当前场景和任务仍匹配时才合并复核结果。观察失败会使旧坐标失效，观察期间取消的任务也不会从旧清单恢复。操作者可在运动中改目标、暂停、继续或取消任务。点「结束对话」会停止发送目标，并在进行中的硬件调用结束后释放租约。
4. `LiveExecutor` 通过 `ServoBinding` 逐点校验并下发 TIP 目标。Piper 驱动检查实际下发姿态对应的工作空间和 TIP 地板。配置 URDF 和 `.[reach]` 时，执行前还可调用 PR3 的姿态 IK。IK 未收敛表示未知，由驱动校验和失速超时继续约束。夹持使用 PR3 的接触证据，恢复保留已知或可能仍在夹爪中的载荷时结束实时对话。

这条路径使用直线过渡和固定观察姿态，工位需要有足够净空。它使用逐点 `SafetyRail.validate_pose` 和共享恢复流程。普通对话的工具步长限制、Trace 和诊断 rail 属于 stepagent 路径。平行夹爪专用抓取规划、近看重测、避障路径以及按住说话属于后续功能。

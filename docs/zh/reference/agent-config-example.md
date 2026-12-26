# Agent 配置示例

[English](../../en/reference/agent-config-example.md) | [文档中心](../../README.md)

本页用于复制粘贴：下面给出最小配置和完整示例；字段默认值、约束与依赖见 [Agent 全量配置参考](agent-config.md)。

## 最小配置与默认行为

```yaml
agent:
  execution:
    mode: fastagent
```

fastagent 默认使用技能规划，必要时退回动作组合；技能关闭后直接进行动作组合，动作执行通道仍然存在。
安全检查与恢复默认开启，跟踪默认允许并按可用能力选取动作，tracing 默认关闭。
逐步视觉反馈和失败诊断目前只支持 stepagent，不能在 fastagent 中显式启用。

切换到 stepagent 且未显式设置模块开关时，skills 默认 false、visual_feedback 默认 true。其他默认值不变。
仅修改 Python 对象的执行模式不会重置已经解析的模块值；切换模式时可重新解析配置或显式修改模块。

## 完整配置示例

下面列出所有可序列化字段及 fastagent 默认值。`execution.stepagent` 可以保存逐步模式参数，但不会影响 fast 规划。
`workspace: null` 展示 Python/CLI 的完整字段；通过 Runtime/工作台提交时省略该键，工作区由绑定提供。
这些是软件默认值，不能替代本体的控制约束。

```yaml
agent:
  execution:
    mode: fastagent
    stepagent:
      mode: hybrid
      max_iterations: 15
      system_prompt: null
      parallel_tool_calls: false
    fastagent:
      max_replans: 2
      tracking:
        enabled: true
        detect_hz: 5.0
        first_target_timeout_s: 8.0
        settle_grip_s: 0.5
        max_re_align_iters: 1
        max_grasp_retries: 1
        servo:
          control_hz: 30.0
          max_lin_step_mm: 6.0
          max_ang_step_deg: 5.0
          pos_tol_mm: 4.0
          ang_tol_deg: 3.0
          settle_ticks: 3
          timeout_s: 20.0
          absolute_timeout_s: 60.0
          progress_pos_epsilon_mm: 0.5
          progress_ang_epsilon_deg: 0.5
          lost_target_grace_s: 3.0
        mask_tracking:
          enabled: true
          min_score: 0.35
          dilation_px: 4
          static_containment: 0.85
          min_visible_ratio: 0.25
          occlusion_area_ratio: 0.98
          max_static_centroid_shift_px: 3.0
          max_static_depth_delta_mm: 10.0
          max_depth_span_mm: 40.0
          min_valid_depth_ratio: 0.5
          motion_min_area_ratio: 0.65
          motion_confirm_frames: 2
          max_motion_step_mm: 35.0
  modules:
    skills:
      enabled: true
    safety:
      enabled: true
    recovery:
      enabled: true
    visual_feedback:
      enabled: false
    diagnosis:
      enabled: false
      max_chars: 1500
      history_steps: 3
      history_kinds:
      - reject
      - recover
    tracing:
      enabled: false
      max_entries: 200
      max_frames: 50
      save_frames: false
      console: false
      dir: null
      capture_loggers:
      - jiuwensymbiosis
  logging:
    level: INFO
    openjiuwen_level: null
    dir: ./logs
    motion_dir: null
  workspace: null
  strict_capabilities: false
```

# Agent Configuration Examples

[中文](../../zh/reference/agent-config-example.md) | [Documentation](../README.md)

This page is for copy-paste: it holds the minimal configuration and the complete example. Field defaults, constraints and dependencies live in the [Complete Agent Configuration Reference](agent-config.md).

## Minimal configuration and defaults

```yaml
agent:
  execution:
    mode: fastagent
```

Fastagent uses skill composition with action-composition fallback. Disabling skills selects action composition without removing the action dispatcher.
Safety checks and recovery default on, tracking is authorized subject to available capabilities, and tracing defaults off.
Per-step visual feedback and failure diagnosis currently support stepagent only; explicitly enabling them for fastagent is rejected.

When stepagent is selected and module switches are omitted, skills defaults to false and visual_feedback to true. Other defaults stay the same.
Changing the execution mode on an existing Python object does not reset its resolved module values; reparse or explicitly update them when switching modes.

## Complete example

All serializable fields are shown with fastagent defaults. `execution.stepagent` may store step-mode parameters but does not change fast planning.
`workspace: null` shows the complete Python/CLI schema; omit this key in Runtime/workbench submissions, where the binding supplies the workspace.
These software defaults do not replace the body's control constraints.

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

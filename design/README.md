# 设计文档

本目录保存**设计记录**：目标设计、取舍理由、迁移过程与验收依据。它和 [docs/](../docs/README.md) 分工不同：

- `docs/` 写"现在怎么用"——安装、操作、参考与架构解释，随行为变化更新。
- `design/` 写"为什么这样做"——方案对比、分期计划、实现状态，作为历史记录保留，不随每次行为变化重写。

新功能的设计稿放在这里，不要放进 `docs/`。使用说明写进 `docs/zh/`（英文跟随 `docs/en/`），设计稿留在本目录并在下面登记。

## 架构与 GUI

| 文档 | 内容 | 状态 |
| --- | --- | --- |
| [gui-task-manager-migration.md](gui-task-manager-migration.md) | 任务管理从工作台移到公共层：`runtime/` 与运行引擎的职责切分 | 已实现 |
| [pluggable-gui.md](pluggable-gui.md) | GUI 迁移与插件化接入：插件契约、安装与启动路径 | 步骤 1–7 已实现 |
| [logging.md](logging.md) | 日志模块职责边界：级别来源、handler 归属与 Piper 命令日志生命周期 | 已实现 |

## 感知、仿真与服务

| 文档 | 内容 | 状态 |
| --- | --- | --- |
| [offline-scene-assistant-overview.md](offline-scene-assistant-overview.md) | 统一 Chat 的角色分工与最小扩展方向（面向沟通的简版） | 目标设计 |
| [offline-scene-assistant.md](offline-scene-assistant.md) | 统一 Chat 完整设计：SceneContext、执行委托、接口与验收 | 目标设计，未实现 |
| [remote-vision-and-speech.md](remote-vision-and-speech.md) | 外挂 HTTP 推理服务：视觉与语音的接口、生命周期与部署边界 | 已实现 |

## 轨迹与反馈

| 文档 | 内容 | 状态 |
| --- | --- | --- |
| [tracing.md](tracing.md) | 执行轨迹模块：事件模型、落盘与回放 | 已实现 |
| [trace-feedback-loop.md](trace-feedback-loop.md) | 轨迹反馈闭环：失败聚类与改进建议的生成路径 | 已实现 |

## 维护约定

- 一个设计一篇文章，标题即主题；同一设计的简版与完整版用 `-overview` 后缀区分，并在正文互相链接。
- 正文开头写清**状态**（目标设计 / 部分实现 / 已实现）与**修订日期**，实现状态变化时更新这两行，而不是重写全文。
- 设计稿引用的图片放在 [docs/images/](../docs/images/)；引用的代码请写相对路径链接，便于核对。
- 设计稿不追求中英双语：`docs/` 下的中英文页面才要求对称。

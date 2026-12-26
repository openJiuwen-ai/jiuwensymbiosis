# 参考（Reference）导读

> 本目录是 Reference 类文档：查询型，契约、参数与默认值以代码为准。
> 全部页面的索引见[中文文档索引](../README.md)；操作步骤见[操作指南](../how-to/README.md)。

## 按问题选页

| 你想查什么 | 页面 |
|---|---|
| 有哪些能力字符串、动作契约有哪些字段 | [机器人环境、能力与工具 API 参考](robot-api.md) |
| 适配器要实现哪些文件与协议 | [机器人适配器参考](adapter-reference.md) |
| Agent、会话与公开导出签名 | [Agent 与框架 API 参考](framework-api.md) |
| 有哪些命令行入口 | [命令行参考](cli.md) |
| 配置项与默认值 | [Agent 全量配置参考](agent-config.md)、[Agent 配置示例](agent-config-example.md) |
| 某个能力是否已实现、哪些适配器支持 | [特性矩阵](feature-matrix.md) |
| 轨迹事件、回放与离线分析口径 | [执行轨迹参考](tracing.md)、[Trace Feedback 离线参考](trace-feedback.md) |
| Piper 坐标与安全边界 | [Piper 坐标、安全边界与迁移说明](piper-coordinates.md) |

## 维护约定

- 本目录只写可查询的事实（字段、默认值、错误码），流程与教学放到 tutorial / how-to。
- 契约随代码变化时，同一 PR 内更新中英两份页面，并核对 `feature-matrix.md` 是否仍然准确。
- 页面命名使用 kebab-case，最多四个词；正文标题不超过 20 个（`make docs-check` 会校验）。

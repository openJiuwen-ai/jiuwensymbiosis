# 操作指南（How-to）导读

> 本目录是 How-to 类文档：面向"我要完成某件事"的步骤，不解释原理、不复述参数表。
> 全部页面的索引见[中文文档索引](../README.md)；原理与取舍见[架构指南](../explanation/architecture.md)，
> 契约与参数见[参考](../reference/README.md)。

## 按目标选页

| 你的目标 | 从这里开始 |
|---|---|
| 把 Mock 适配器换成真实机器人 | [移植机器人硬件适配器](port-hardware-adapter.md) |
| 在仿真里跑通一次任务 | [仿真指南](simulation-guide.md)（机械臂规划见 [Genesis 机械臂规划](genesis-arm-planning.md)） |
| 把检测与语音放到独立服务器 | [使用远程 HTTP 视觉与语音服务](remote-inference.md) |
| 让仿真模型通过碰撞准入 | [准备和审计机器人碰撞模型](audit-robot-models.md) |
| 采一组手眼标定 | [手眼标定指南](calibrate-hand-eye.md)、[SO-101 固定相机手眼标定](calibrate-so101-hand-eye.md) |
| 使用浏览器图形界面 | [图形界面使用指南](configure-gui.md) → [接入一个 GUI 插件](add-gui.md) |
| 切换 Agent Core 后端 | [切换 Python Core 和 Rust Core](switch-agent-core.md) |
| 调日志级别 | [配置和使用日志](configure-logging.md) |
| 记录并回放一次执行 | [记录和回放执行轨迹](use-tracing.md) → [使用 Trace Feedback Loop](use-trace-feedback.md) |
| 使用持久空间证据 | [空间记忆使用指南](spatial-memory.md) |

## 维护约定

- 新增操作指南时，同步在同路径的英文页面补一份，并把两页都登记到各自的 `README.md`。
- 步骤里的命令必须可直接复制执行；需要真机的步骤要显式标注前置条件。
- 参数表、字段含义、退出码这类查询内容放到 `../reference/`，本目录只保留"怎么做"。

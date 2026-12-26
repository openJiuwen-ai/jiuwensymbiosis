# JiuwenSymbiosis 中文文档

> 本页是 `docs/zh/` 全部页面的索引，中文为权威源；英文跟随版本见 [docs/en/README.md](../en/README.md)。
> 文档分类口径、覆盖范围与维护约定见 [文档中心](../README.md)。

## 推荐阅读路径

1. 第一次接触：从[安装与快速开始](tutorial/01-quick-start.md)开始，用 `--mock` 在 30 分钟内跑通一次任务。
2. 要接自己的机器人：读[移植机器人硬件适配器](how-to/port-hardware-adapter.md)，再查[机器人适配器参考](reference/adapter-reference.md)。
3. 要查接口或配置：直接从[参考](#参考reference)入手，不必按顺序读。

## 教程（Tutorial）

按顺序学习，每篇都能独立跑通。

- [安装与快速开始](tutorial/01-quick-start.md) — 无机器人、无 GPU、无真实 LLM 跑通第一条命令
- [构建第一个机器人适配器](tutorial/02-build-first-adapter.md) — 从零实现一个可被规划器调用的适配器

## 操作指南（How-to）

面向具体目标的步骤，按任务查阅；本类导读见 [how-to/README.md](how-to/README.md)。

- [移植机器人硬件适配器](how-to/port-hardware-adapter.md) — 把跑通的 Mock 适配器换成真实硬件，含七步完整接入流程
- [仿真指南：安装、资产与启动](how-to/simulation-guide.md) — Genesis / MuJoCo 环境安装、资产准备、操作与接口
- [Genesis 机械臂规划与抓持证据](how-to/genesis-arm-planning.md) — cuRobo 臂规划与命名夹爪配置
- [使用远程 HTTP 视觉与语音服务](how-to/remote-inference.md) — 把检测与 ASR/TTS 部署到独立推理服务器
- [准备和审计机器人碰撞模型](how-to/audit-robot-models.md) — 准备 URDF 资源并做 fail-closed 的模型准入
- [手眼标定指南](how-to/calibrate-hand-eye.md) — 采集、求解、质检与复验手眼标定
- [SO-101 固定相机手眼标定](how-to/calibrate-so101-hand-eye.md) — SO-101 eye-to-hand 的实操步骤
- [图形界面使用指南](how-to/configure-gui.md) — 安装、启动并操作浏览器 GUI
- [接入一个 GUI 插件](how-to/add-gui.md) — 用插件契约扩展工作台
- [切换 Python Core 和 Rust Core](how-to/switch-agent-core.md) — 选择后端并验证切换结果
- [配置和使用日志](how-to/configure-logging.md) — Symbiosis 与 openjiuwen 的日志级别与迁移
- [记录和回放执行轨迹](how-to/use-tracing.md) — 开启 TraceRail 并回放一次执行
- [使用 Trace Feedback Loop](how-to/use-trace-feedback.md) — 把轨迹聚类成可复现的问题与补丁建议
- [空间记忆使用指南](how-to/spatial-memory.md) — 持久 RGB-D 证据、实体与回访视图任务

## 参考（Reference）

查询型文档，契约与参数以代码为准；本类导读见 [reference/README.md](reference/README.md)。

- [机器人环境、能力与工具 API 参考](reference/robot-api.md) — 能力词表、动作契约与工具契约
- [独立仪器接入](reference/instruments.md) — 直连、MCP、资源锁与恢复
- [机器人适配器参考](reference/adapter-reference.md) — 适配器稳定契约、参数与实现位置
- [Agent 与框架 API 参考](reference/framework-api.md) — Agent、会话与公开导出签名
- [命令行参考](reference/cli.md) — 全部控制台入口与参数
- [Agent 全量配置参考](reference/agent-config.md) — 分组配置项与默认值
- [Agent 配置示例](reference/agent-config-example.md) — 最小配置与完整配置样例
- [特性矩阵](reference/feature-matrix.md) — 已实现能力、内置适配器与启用条件
- [执行轨迹参考](reference/tracing.md) — 轨迹字段、事件与回放契约
- [Trace Feedback 离线参考](reference/trace-feedback.md) — CLI 参数、退出码、聚类规则与模板
- [Piper 坐标、安全边界与迁移说明](reference/piper-coordinates.md) — 工具偏移修复后的坐标契约

## 解释（Explanation）

理解设计取舍与运行机制。

- [架构指南](explanation/architecture.md) — 七层结构、两级规划、能力门控与关键设计原则

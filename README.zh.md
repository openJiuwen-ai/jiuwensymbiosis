# JiuwenSymbiosis

[English](README.md) | 中文

JiuwenSymbiosis 是基于 openjiuwen 的具身智能体框架，让一套安全、可审计的 Agent 工作流适配不同机器人本体。

## 核心特性

- **构型无关**：一套共享动作契约（`ActionSpec`）加 Capability 门控，由适配器桥接；机器人几何与厂商 SDK 不进入 Agent 工作流，新增本体只需一份 YAML 配置和 6 个适配器模块。
- **任务组合而非写死序列**：规划器用动作契约与技能组合任务；观测状态与下一步前提冲突时自动重规划，而不是照本宣科地执行既定流程。
- **执行记忆**：动作契约执行时自动写入与作废状态（目标位置、`payload.held`），规划器始终知道"已知什么"；缺失状态一律视为未知，不当作 false。
- **安全闭环**：运动边界检查、异常恢复、视觉反馈与执行诊断包住每一次物理执行；只有 API 与 Env 都具备的能力才会变成工具。
- **可审计执行**：可复用的感知管线（开放词汇检测、深度、像素到基座投影、标定）加上结构化轨迹、帧保存、回放与反馈分析，让每次运行可复现、可排障。

可达性推理、主动搜索、实时跟踪伺服与技能库见[架构解释](docs/zh/explanation/architecture.md)。

## 架构设计

![JiuwenSymbiosis 架构](docs/images/architecture-layers.zh.svg)

运行时形成“**感知 → 规划 → 执行 → 观测 → 反馈**”闭环。图中六层表示职责分工。技能和状态为规划提供输入，Rails 在工具、模型和异常事件上执行检查并采集反馈。普通动作经工具分派到 API、Env 和驱动，追踪伺服另有控制路径。见[架构指南](docs/zh/explanation/architecture.md)。

## 相关文档

- [文档中心](docs/README.md) / [中文文档索引](docs/zh/README.md) — 教程、操作指南、API 参考与设计解释
- [示例工程](examples/README.md) — 无硬件 Mock 示例和真机示例
- [特性矩阵](docs/zh/reference/feature-matrix.md) — 内置适配器与能力支持状态
- [设计记录](design/README.md) — 已实现设计与目标设计的取舍记录
- [贡献指南](CONTRIBUTING.md) — 开发、测试和提交要求

## 环境要求

| 依赖 | 版本或要求 |
| --- | --- |
| 操作系统 | Ubuntu 22.04（当前已验证平台） |
| Python | `>=3.11,<3.14`；SO-101 适配器需要 Python 3.12 |
| 核心依赖 | `openjiuwen==0.1.17`，用于工具调用超时控制和按 Agent 实例注册、清理工具；其他版本以 `pyproject.toml` 的 `[project.dependencies]` 为准 |
| 视觉/GPU | `[full]` 使用 CUDA 13.0 对应的 PyTorch 2.11.0 构建，需要兼容 CUDA 13.0 的 NVIDIA 驱动（[release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-13-0)） |
| 真机 | 准备适配器所需的 CAN/串口、相机、标定、厂商 SDK，并验收安全边界 |

## 安装指南

```bash
git clone https://gitcode.com/openJiuwen/jiuwensymbiosis.git
cd jiuwensymbiosis
conda create -n jiuwensymbiosis python=3.12
conda activate jiuwensymbiosis
python -m pip install -e .
```

按需安装可选能力：

```bash
python -m pip install -e ".[dev]"       # 测试与开发工具
python -m pip install -e ".[instruments]"  # 独立仪器工具，机器人运行无需安装
python -m pip install -e ".[piper]"     # Piper SDK
python -m pip install -e ".[reach]"     # pinocchio：URDF 可达性判据（Piper 配置 urdf_path 时）
python -m pip install -e ".[so101]"     # SO-101 / LeRobot；Python 3.12
python -m pip install -e ".[cruzr]"     # Cruzr 双臂（pinocchio 臂 IK；rclpy 由 ROS 工作区提供，非 pip 依赖）
python -m pip install -e ".[voice]"     # ASR 与录音
python -m pip install -e ".[gui]"       # 现有工作台 GUI（NiceGUI 浏览器界面）
python -m pip install -e ".[calib]"     # 手眼标定
python -m pip install -e ".[full]" \
  --extra-index-url https://download.pytorch.org/whl/cu130  # 视觉/GPU 栈
```

组合安装和固定版本运行依赖见[安装与快速开始](docs/zh/tutorial/01-quick-start.md)。

工作台支持选择 Genesis 或 MuJoCo 仿真后端。后端安装、Jumper/Microduck 外部资产接入、
手动与 Agent 控制、启动与关闭统一见 [仿真指南](docs/zh/how-to/simulation-guide.md)。

统一启动器通过 GUI 插件 key 选择界面；本仓库当前提供 `workbench`：

```bash
jiuwensymbiosis-gui --list-guis
jiuwensymbiosis-gui --gui workbench
# 等价模块入口
python -m jiuwensymbiosis_gui --gui workbench
```

`.[gui]` 安装现有工作台的依赖。单独发布的 GUI 插件按各自说明安装到同一 Python
环境，再通过 `--gui <key>` 选择。

## 内置适配器

| 适配器 | 状态 | 主要能力 | 可选依赖 |
| --- | --- | --- | --- |
| Piper | 内置真机适配器 | 6-DoF 运动、平行夹爪、眼在手上 RealSense 视觉 | `[piper]`；视觉另加 `[full]` |
| SO-101 | 内置真机适配器 | 5-DoF 运动、平行夹爪、眼在手外 RealSense 视觉 | Python 3.12 + `[so101]`；视觉另加 `[remote,camera]`（HTTP 检测 + RealSense），检测服务用 `[full]`/`[vision-server]` |
| Cruzr | 内置真机适配器 | 移动双臂（底盘 + 升降 + 腰部）、夹板夹取、腰/头双路相机 | `[cruzr]`；视觉另加 `[full]`；运行时需 source ROS 工作区 |

`MockArmEnv` 仍作为内置内存模拟 Env 提供，并用于 `--mock`（仅 Piper），但它不是硬件适配器。

SCARA 和吸盘属于框架已支持的扩展契约，但仓库目前没有经过真机验收的对应内置适配器。准确的启用条件见[特性矩阵](docs/zh/reference/feature-matrix.md)。

## Quick Start

两个真机验证过的运行示例。先在配置里填入自己的串口、序列号和端点，并完成安全边界验收。

SO-101 —— 桌面抓放：

```bash
python examples/run_task.py \
  --config configs/robots/so101/so101.yaml \
  --query "把香蕉放到盘子里" \
  --api-key "$OPENJIUWEN_API_KEY"
```

Cruzr —— 优必选轮式人形机器人移动搬运（先 source ROS 2 + Cruzr 工作区）：

```bash
python examples/run_task.py \
  --config configs/robots/cruzr/cruzr.yaml \
  --query "把棕色箱子上的白色箱子搬到有香蕉的白桌子上" \
  --api-key "$OPENJIUWEN_API_KEY"
```

`examples/run_task.py` 是通用任务入口：用 `--config` 选机器人（YAML 顶层 `adapter:` 字段从注册表选中），用 `--query`（或 `--voice`）给任务，任务不在 config 里。`--mock` 仅对 Piper 提供无硬件干跑；选择其他本体时使用 `--mock` 会在设备绑定前退出（退出码 2）。各自完整的前置条件见[示例说明](examples/README.md)，配置目录结构见 [configs/README.md](configs/README.md)。

如需更换 Agent 后端，参见[切换 Python Core 和 Rust Core](docs/zh/how-to/switch-agent-core.md)。

自行编写 Python 入口时，必须在导入 `openjiuwen` 或间接导入它的模块前调用 `clear_proxy_env()`；仓库内置 CLI 和示例已处理。

## License

本项目基于 [Apache License 2.0](LICENSE) 开源。

本产品仅作为流程编排工具，不包含 AI 模型能力；用户在连接 AI 模型用于特定业务场景时，需自行承担欧盟 AI 法案等相关合规义务。

离线空间证据工具使用 `.[spatial-memory]`，本地外观特征另装 `.[spatial-memory-appearance]`。[用法](docs/zh/how-to/spatial-memory.md)

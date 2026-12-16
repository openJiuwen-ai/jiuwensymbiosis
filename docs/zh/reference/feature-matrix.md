# JiuwenSymbiosis 特性矩阵

> 类别：Reference。本页记录当前代码已经提供的框架能力、内置适配器支持和启用条件，不表示未来路线图。

矩阵以 `KNOWN_CAPABILITIES`、各 Env 的 `capabilities`、动作词表（`api/actions.py`）、`RobotAgentConfig` 和 `pyproject.toml` 为准。架构与调用关系见[架构指南](../explanation/architecture.md)，适配器接口定义见[机器人适配器参考](adapter-reference.md)。

## 1. 状态说明

| 标记 | 含义 |
|---|---|
| ✅ | 当前仓库有直接实现，可按对应配置使用 |
| ◐ | 条件支持，需要可选依赖、硬件、标定或显式开关 |
| ◇ | 框架已有词汇或扩展契约，但当前内置适配器未实现 |
| — | 当前对象不声明或不提供该能力 |

“支持”表示代码路径和接口存在，不等同于所有机器人、固件和工作区均已完成安全认证。真机仍需按[硬件移植指南](../how-to/port-hardware-adapter.md)验收。

## 2. 内置硬件适配器矩阵

| 特性 | MockArm | Piper | SO-101 | Cruzr |
|---|---|---|---|---|
| 定位 | 内存 4-DoF 仿真臂 | AgileX Piper 6-DoF CAN 机械臂 | LeRobot SO-101 5-DoF 欠驱动机械臂 | Cruzr 移动双臂（底盘 + 升降 + 腰部） |
| 会话入口 | `MockArmEnv` + Mock Api/Model | `build_piper_session` | `build_so101_session` | `build_cruzr_session` |
| 笛卡尔运动 | ✅ 内存位姿 | ✅ `goto_xyzr`（工具尖端 XYZ/R，标定倾角） | ✅ XYZ + 最佳努力姿态 IK | — |
| 关节运动 | — | ✅ 六关节 | ✅ 五个机械臂关节 | ✅ 双臂（named joint，弧度） |
| 实时伺服 | ✅ 仿真 sink | ✅ `servo_to_tip`/`servo_to_flange`（fast path 伺服 op 驱动） | ✅ `servo_to_tip`/`servo_to_flange`（fast path 伺服 op 驱动） | — |
| 移动底盘 | — | — | — | ✅ `navigate_relative`/`rotate_base`/`drive_arc`；连续 `base_servo` |
| 升降 / 腰部 | — | — | — | ✅ `set_lift_pose`/`lift_to_clearance`/`turn_waist` |
| 目标接近 | — | — | — | ✅ `approach_for_grasp`/`approach_for_place`（`motion.goal`） |
| 双臂协同 | — | — | — | ✅ `dual_arm_grasp`/`dual_arm_place`（`motion.dual_arm`） |
| 平行夹爪 | ✅ 仿真状态 | ✅ 两态开合，宽度/力由配置控制 | ✅ 百分比两态，带保守接触判断 | — |
| 夹板夹取 | — | — | — | ✅ `grasp.paddle`（双夹板各夹一面，接触力确认） |
| 吸盘 | ✅ `MockSuctionEnv`（仅测试；与夹爪 Mock 本体互斥） | — | — | — |
| 开合屏障 | ✅ 仅 Mock 闩，不是真机机构 | — | — | — |
| RGB | ✅ 合成图像 | ◐ 腕部 RealSense | ◐ 桌面 RealSense D405 | ✅ 腰部 + 头部双路 |
| 深度 | ◐ 测试场景可生成，但不声明 `vision.depth` | ◐ 相机启用时 | ◐ 相机启用时 | ✅ 腰部 RGBD |
| 开放词汇检测 | ✅ 测试/仿真路径 | ◐ 相机 + 检测服务 | ◐ 相机 + 检测服务 | ◐ 相机 + 检测服务 |
| 主动搜索 | — | — | — | ✅ `vision.search` + `search_target`（当前朝向检查头/腰相机并报方位） |
| 相机安装模型 | 合成场景 | eye-in-hand | eye-to-hand | eye-to-hand（腰部 + 头部随动） |
| 手眼变换 | 测试几何 | `T_base_flange(live) @ T_flange_cam` | 固定 `T_base_cam` | 实时 `T_base_cam`（TF 查找，静态标定回退；头部按关节实时算） |
| 可达性（URDF） | — | — | — | ✅ `planning.reachability`（双臂 + 自适应升降判据） |
| HTTP 检测服务 | — | ◐ `detector.mode: remote/local` | ◐ `detector.mode: remote/local` | ◐ `detector.mode: remote/local` |
| 本地托管检测子进程（sidecar） | — | ◐ 仅 `mode: local` | ◐ 仅 `mode: local` | ◐ 仅 `mode: local` |
| 主要可选依赖 | `dev`（测试） | `piper`；HTTP 客户端 `remote`；RealSense `camera` | Python 3.12 + `so101`；HTTP 客户端 `remote`；RealSense `camera` | `cruzr`；HTTP 客户端 `remote`；运行时需 source ROS 工作区 |
| 配置目录 | 测试或示例内构造 | `configs/piper/` | `configs/so101/` | `configs/cruzr/` |

### 2.1 离线 Mock 双臂（不是硬件适配器）

`jiuwensymbiosis.env.mock_dual_arm` 是内存中的移动双臂，不是硬件适配器，所以不出现在上面的硬件矩阵里。
`MockArmEnv` 是另一套内存机械臂。从 `jiuwensymbiosis.env` 导入的 `build_mock_dual_arm_session` 是普通函数，
不是带 `from_yaml` / `from_dict` 的 Builder。它返回无配置的内存会话，默认未连接，需 `connect()` 或 `with`；
未连接时运动和感知会报错。`MockDualArmSession` 不是受支持的 builder 输入（没有 `globals_provider` /
`attach_trace_rail`）。要用于 agent 须写成 `RobotSession(env, api, name="mock_dual_arm")`。
省略 `name` 时默认为 `"robot"`。`describe()` 仍提供 `name`、`effective_capabilities` 和 `base_motion`，
供系统提示使用。`jiuwensymbiosis-actions --mock-dual-arm` 列出动作契约，不能和 `--config` 或
`--vocabulary` 一起用。这不是已经验收过的真机，Cruzr 列的含义不变。

| 特性 | 离线 Mock 双臂 |
|---|---|
| 定位 | 内存移动双臂，无 Cruzr / ROS；供规划与回归 |
| 会话入口 | `build_mock_dual_arm_session`；包装为 `RobotSession(env, api, name="mock_dual_arm")` |
| 移动底盘 | ✅ `navigate_relative` / `rotate_base` / `drive_arc`（内存位姿，无连续伺服） |
| 升降 / 腰部 | ✅ `set_lift_pose` / `lift_to_clearance` / `turn_waist` |
| 目标接近 | ✅ `approach_for_grasp` / `approach_for_place`（`motion.goal`） |
| 双臂协同 | ✅ `dual_arm_grasp` / `dual_arm_place`（`motion.dual_arm`） |
| 夹板夹取 | ✅ `grasp.paddle`（内存判定，无实测接触力） |
| RGB / 深度 | ✅ 合成前视 RGB-D，装在底盘上；声明 `vision.depth`（射线求交）。按物体名匹配时，图像必须是当前视角 |
| 主动搜索 | ✅ `vision.search` + `search_target` |
| 配置 | 代码构造，无 YAML 适配器。核心安装即可 |

视觉条件有一处实现差异：

- Piper Env 的类级能力包含视觉，`camera_serial` 未配置时不会创建相机；运行视觉任务仍必须提供相机、标定和检测服务。
- SO-101 根据 `camera_serial` 生成实例能力；未配置相机时不会声明视觉能力，已连接 Driver 若报告相机不可用还会进一步收窄能力。配置了相机但启动失败时，连接按 fail-closed 处理。
- Cruzr 声明腰部 + 头部双路相机与深度；与其他正式适配器共用 `detector.mode` 和 HTTP 客户端。
- 离线 Mock 双臂见上文 2.1，不是硬件矩阵的一列。它用合成前视 RGB-D 覆盖 `vision.depth` / `vision.detection` / `vision.search`，`motion.base` 含 `drive_arc`。它不声明 `vision.camera`，也不接 HTTP 检测。

三个适配器的检测配置缺省为 `disabled`。`local` 表示由 Session 管理的本地托管子进程
（sidecar）；`remote` 表示外部管理的 HTTP 推理服务，包含独立运行在 `localhost` 的服务。
Session 退出只关闭 remote 客户端，不停止外部服务。模型依赖安装在实际运行模型的环境，
Agent 主机的本体接入方式不变。SO-101 的 LeRobot 仍可能引入 Torch。
配置与兼容迁移见[远程推理指南](../how-to/remote-inference.md)。

客户端通过 `InferenceServiceError` 和 `inference_*` 错误码报告连接、超时、协议或
结果过期；感知动作保留 `error_code` 并返回 `reason="detector_unavailable"`。
服务错误不转换为空结果或 `no_detection`，后者只表示成功推理没有目标。

## 3. 框架 Capability 矩阵

能力轴**正交、可自由组合**：运动（cartesian/joint/servo/base/base_servo/lift/waist/goal/dual_arm）、传感（camera/depth/detection/search/eye_to_hand）、末端（parallel/suction/paddle）、通路（manipulation.access）、规划（reachability）各是各的。末端轴（`grasp.parallel` / `grasp.suction` / paddle）作为框架能力彼此正交，但单个 Env 本体不能同时声明 `grasp.parallel` 与 `grasp.suction`（`set_end_effector` 用 if/elif 分发）。下表 Mock 列覆盖两个互斥测试本体：`MockArmEnv`（夹爪）与 `MockSuctionEnv`（吸盘）。

| Capability | 框架接口 | 动作（`ActionSpec`） | MockArm[^mock-bodies] | Piper | SO-101 | Cruzr | 离线 Mock 双臂 |
|---|---|---|---|---|---|---|---|
| `motion.cartesian` | `CartesianDriver` | `goto_xyzr`、`goto_pose`、`move_direction`、`get_pose`、`get_home_pose` | ✅ | ✅ | ✅ | — | — |
| `motion.joint` | `JointDriver`/`NamedJointDriver` | `move_joint`、`move_named_joint`、`get_joint_positions` | — | ✅ | ✅ | ✅ | — |
| `motion.tool_pose` | Genesis planner | `move_tool_poses` | — | — | — | — | — |
| `motion.servo` | `ServoDriver` + fast controller hook | —（无独立公共动作，由 fast path 实时伺服 op 驱动） | ✅ | ✅ | ✅ | — | — |
| `motion.base` | Env 动词 `navigate_relative`/`navigate_arc` | `navigate_relative`、`rotate_base`、`drive_arc` | — | — | — | ✅ | ✅ |
| `motion.base_servo` | Env 动词 `start_base_drive` 等 | —（连续底盘驱动原语） | — | — | — | ✅ | — |
| `motion.lift` | Env 动词 `set_lifter` | `set_lift_pose`、`lift_to_clearance` | — | — | — | ✅ | ✅ |
| `motion.waist` | Env 动词 `turn_waist` | `turn_waist` | — | — | — | ✅ | ✅ |
| `motion.goal` | `motion/approach`、`motion/target_approach` 与导航契约 | `approach_for_grasp`、`approach_for_place`、`approach_target`、`navigate_to_pose`、`navigate_to_entity` | — | — | — | ✅ | ✅ |
| `motion.dual_arm` | `motion/dual_arm` | `dual_arm_grasp`、`dual_arm_place` | — | — | — | ✅ | ✅ |
| `grasp.parallel` | `GripperDriver` | `open_gripper`、`close_gripper` | ✅ | ✅ | ✅ | — | — |
| `grasp.paddle` | 本体 `dual_arm_grasp` | —（经 `dual_arm_grasp` 实现） | — | — | — | ✅ | ✅ |
| `grasp.suction` | `SuctionDriver` | `activate_suction`、`deactivate_suction` | ✅ | — | — | — | — |
| `manipulation.access` | 无 Driver。泛型默认 fail-closed（`reason="no mechanism"`），真机必须覆盖；测试闩只在 Mock | `open_access`、`close_access` | ✅ | — | — | — | — |
| `vision.camera` | `grab_rgb`/`grab_calibrated_frame` | `get_image`、`pixel_to_base_xyz` | ✅ | ◐ | ◐ | ✅ | — |
| `vision.depth` | `grab_calibrated_frame` | —（不单独生成动作） | — | ◐ | ◐ | ✅ | ✅ |
| `vision.detection` | 标定 `CameraFrame` + 检测器钩子 + `perception/scene3d` | `get_grasp_info_simple`、`locate_for_grasp`、`locate_for_place`、`analyze_scene`、`locate_target` | ✅ | ◐ | ◐ | ◐ | ✅ |
| `vision.eye_to_hand` | 相机安装标记 | —（不生成独立动作） | — | — | ◐ | — | — |
| `vision.search` | `motion/approach.search_target` | `search_target` | — | — | — | ✅ | ✅ |
| `planning.reachability` | `Reachability`（派生） | —（规划期判据） | — | — | — | ✅ | — |
| `sorting.command` | 词表和适配器扩展点 | —（无内置通用工具） | — | — | — | — | — |
| `speech.tts` | 词表标记；语音前端独立提供 TTS | —（无内置机器人动作） | — | — | — | — | — |
| `simulation.truth` | 显式仿真快照契约 | `sim_list_entities`、`sim_get_robot_state`、`sim_get_entity_state` | ◐¹ | — | — | — | — |

¹ 仅 MockArm，且只在测试中。`MockSceneTruthApi`（`tests.mocks.mock_api`）与场景暴露了 `objects` 的
`MockArmEnv` 配对，例如 `tests.mocks.mock_scene.MockScene`。它不随安装包分发。生产 `--mock`
构造的是不带场景的 `MockArmEnv()`，没有真值入口。

新增目标感知/接近和导航动作目前提供契约及共享算法，生产绑定后续接入；现有本体标记
不代表已支持这些新动作，详见 [RGB-D 绑定前提](robot-api.md#rgb-d-目标定位与接近)。

能力列的 ✅ 表示提供该能力下的动作，不表示实现动作列中的全部动作。Piper 的笛卡尔动作包括 `goto_xyzr`、`move_direction`、`get_pose` 和 `get_home_pose`，其中 `goto_xyzr` 使用标定倾角；完整姿态动作 `goto_pose` 当前由 SO-101 实现。

`grasp.suction` 已有完整框架契约。`MockSuctionEnv`（仅测试）在其五项能力中声明该能力，与 `MockSuctionApi` 配对后规划器可以调用 `activate_suction` / `deactivate_suction`。在 `grasp.*` 中，夹爪 `MockArmEnv` 只声明 `grasp.parallel`。Piper / SO-101 / Cruzr 没有内置吸盘真机适配器。Tutorial 中的 SCARA + 吸盘是教学实现，不应视为经过真机验收的内置硬件支持。


[^mock-bodies]: MockArm 列汇总两个互斥的内存本体：`MockArmEnv`（`grasp.parallel`）与 `MockSuctionEnv`（`grasp.suction`）。同一个 Env 不能同时声明两者。

只有场景暴露 `objects` 时，Mock 臂才声明 `simulation.truth`。调用方可以按名称或种类分页查询物体，
并在同一 `snapshot_id` 下把固定臂基座（authored root，原点、yaw 为 0，基座与世界重合）与实体的
authored origin（`position_m` 在桌面平面，`position_reference` 为 `authored_origin`）以及几何中心
（`center_m`）对照。`frame="base"` 会绕该基座旋转四元数，并重算包围盒和尺寸。快照最多保留 16 份、
60 秒内有效，`reset` 后立即失效。Mock 没有积分器。`step` 是命令次数：每次 `move`、`home`，以及每次
`env.servo_to_flange` 调用，都记一步。`sim_time` 的单位是秒（`units.time` 为 `"s"`），`advance` 把该次
调用的 `dt` 累加进去。默认 `dt` 是 1 秒，只有这时 `step` 和 `sim_time` 的数值才相同。查询不推进这两项，
`reset` 把它们清零。实时路径里，没有 target、位姿已在容差内（含 settle 和 reached）、以及 target-lost
的 tick 不会调用 `env.servo_to_flange`。warm-up（`progress_pose is None`）只跳过进度预算；只要 target
已经存在且误差仍超出容差，这一 tick 仍会下发并记一步。这两项都不是墙钟，也不是 ServoController 的 tick 数。
这三条动作就是上面脚注里的、仅测试使用的 `MockSceneTruthApi`。
Piper、SO-101、Cruzr 不提供该能力。

## 4. 执行与工具策略矩阵

| 特性 | 状态 | 默认 | 启用或约束 |
|---|---|---|---|
| fastagent 编译一次执行 | ✅ | `execution.mode="fastagent"` | 一次模型规划（技能组合 + 动作组合两级）后顺序执行，无逐 step LLM；`--stepagent` 强制逐步 |
| 运行时重规划 | ✅ | 每步前 | 世界反驳下一步前置条件时重新规划，上限 `execution.fastagent.max_replans` |
| 独立工具模式 | ✅ | 可选 | stepagent 下设置 `execution.stepagent.mode="tool"`，每个 `@implements` 方法成为一个工具 |
| 代码模式 | ✅ | 可选 | stepagent 下设置 `execution.stepagent.mode="code"`，提供 `InProcessCodeTool` |
| Hybrid 模式 | ✅ | `execution.stepagent.mode="hybrid"` | stepagent 同时提供独立工具和代码工具 |
| fastagent 技能规划 | ◐ | `modules.skills.enabled=True` | 规划器直接读取技能库，不挂载 `SkillUseRail`。能力门之后，技能数大于 `execution.fastagent.recall.k`（默认 8）时先按长度无关的词面分召回再交给 Tier 1；不超过 `k` 时整库进入。`recall.enabled: false` 关闭截断。关闭技能后直接组合动作 |
| stepagent 技能工作流 | ◐ | `modules.skills.enabled=False` | 单机器人 builder 开启技能后添加 `SkillUseRail` 和 `RobotControlTool` |
| 自定义工具/Rail | ✅ | 无 | 通过 `extra_tools`、`extra_rails` 注入 |
| 并行工具调用 | ◐ | `execution.stepagent.parallel_tool_calls=False` | 仅适合审计后的非驱动工具；运动、抓取或开合屏障会拒绝，且不能与 Trace 同开 |
| 无硬件/无模型干跑 | ✅ | `--mock` 时 | `MockArmEnv` + `MockModelClient`（工厂 `build_mock_model`，仅 Piper），不访问 CAN、相机或模型端点 |

`fastagent` 要求显式 `model_spec` 用于模型规划。`robot_control` 始终注册；关闭 `modules.skills.enabled` 后直接组合动作。仅提供 `model` 时应使用 `stepagent`。
内置技能包括 `visual_pick`、`visual_place`、`transport`。见 [API 最小配置](framework-api.md#fast-path-最小配置)及 [Agent 全量配置](agent-config.md)。

## 5. Rails、Trace 与反馈矩阵

| 能力 | 状态 | 默认 | 自动启用条件或依赖 |
|---|---|---|---|
| SafetyRail | ✅ | 开 | Env 具有任一运动能力（cartesian/joint/base/lift/waist）；按声明能力派生检查 |
| RecoveryRail | ✅ | 开 | Env 具有运动、吸盘或夹爪；失败后尝试 Home 与释放 |
| StepReachRail | ◐ | 仅工作台对话 | 「对话」页挂载；`goto_xyzr`/`goto_pose`/`move_direction` 单步末端位移超过上限（`gui.chat_max_step_mm`，默认 350 mm）即拒绝（读不到当前位姿时不判断）；`move_joint` 等关节运动不受此限制；仅当本体声明了 `joint_limits` 时才受 SafetyRail 关节软限位检查 |
| VisualFeedbackRail | ◐ | stepagent 开；fastagent 不支持 | `modules.visual_feedback.enabled=True` 且具有 `vision.camera`；动作后帧进入下一轮上下文 |
| SkillUseRail | ◐ | 关 | 单机器人 stepagent 下 `modules.skills.enabled=True`；fastagent 不挂载 |
| TraceRail | ◐ | 关 | `modules.tracing.enabled=True`；记录工具、观测、Rail 事件、日志和可选帧 |
| DiagnosisRail | ◐ | 关 | 仅 stepagent；`modules.diagnosis.enabled=True` 且必须同时开启 Trace |
| WARNING+ 日志入 Trace | ◐ | 随 Trace | `modules.tracing.capture_loggers` 默认 `jiuwensymbiosis` |
| Trace HTML/文本回放 | ✅ | 按需 | `jiuwensymbiosis-replay <trace.json>`，默认生成自包含 HTML |
| 离线 Trace Feedback | ✅ | 按需 | `scripts/analyze_traces.py` 聚类失败并生成需人工审核的建议 |
| 中央日志 | ✅ | INFO + `./logs` | 控制台和轮转文件；`logging.dir=None` 时仅控制台 |

## 6. 视觉与感知矩阵

| 特性 | 状态 | 实现或条件 |
|---|---|---|
| RGB + 对齐深度 | ◐ | RealSense/适配器 Driver；深度边界统一为米 |
| GroundingDINO 文本检测 | ◐ | Agent 安装 `remote` 连接 HTTP 推理服务；模型环境按需安装 `vision-server` |
| SAM2 mask | ◐ | 推理服务端启用 SAM2；local 对应 `detector.local.use_sam2=true` |
| HTTP 客户端生命周期 | ✅ | `managed_detector=True` 时由 Session 注入并关闭；remote 服务由外部管理 |
| 本地托管子进程生命周期 | ✅ | `mode: local` 时 `make_detector_sidecar()` 随 Session 启停 |
| mask 质心与中值深度 | ✅ | `scene3d.locate_for_grasp`/`analyze_scene` |
| eye-in-hand 投影 | ✅ | Piper 提供实现；需要 `T_flange_cam` 与实时法兰位姿 |
| eye-to-hand 投影 | ✅ | SO-101 使用固定 `T_base_cam`；Cruzr 优先使用实时 TF，静态标定回退 |
| XY 多点/平移校正 | ✅ | `apply_xy_correction()`，多点变换优先 |
| 抓取与放置高度 | ✅ | 视觉抓放统一应用 `grasp_z_offset_mm`（相对物体顶面）与 `place_z_offset_mm`；Cruzr 双夹板夹持的 `grasp_z_offset_mm` 以箱体竖直中线为参照，抓与放共用 |
| 主动搜索 | ✅ | `motion/approach.search_target`：当前朝向各看一眼、报方位、不移动本体；扫视寻靶由 `approach_*` 内部完成 |
| 可达性先验 | ◐ | 本体带 URDF + 臂链时派生 `planning.reachability`；Cruzr 提供双臂 + 升降判据 |
| 手眼标定脚本 | ◐ | 安装 `calib`；Piper 见[手眼标定指南](../how-to/calibrate-hand-eye.md)，SO-101 见[SO-101 固定相机标定指南](../how-to/calibrate-so101-eye-to-hand.md) |

## 7. 用户入口与可选依赖

| 入口或功能 | 状态 | 安装/命令 |
|---|---|---|
| Python API | ✅ | 核心安装后 import `jiuwensymbiosis` |
| 通用任务运行器 | ✅ | `jiuwensymbiosis-run --config <robot>.yaml --query "<任务>"` |
| Piper Adapter | ◐ | `pip install -e ".[piper]"` |
| SO-101 Adapter | ◐ | Python 3.12；`pip install -e ".[so101]"` |
| Cruzr Adapter | ◐ | `pip install -e ".[cruzr]"`；运行时需 source ROS 工作区 |
| 远程 HTTP 推理客户端 | ◐ | `pip install -e ".[remote]"`；不安装视觉/语音模型 |
| 可选视觉模型服务 | ◐ | 在模型主机安装 `.[vision-server]`，选择匹配的 Torch/CUDA；Agent 仅在 `mode: local` 时托管子进程 |
| 浏览器 GUI | ◐ | `pip install -e ".[gui]"`；`jiuwensymbiosis-gui --gui workbench`，默认 `127.0.0.1:8770`；`--list-guis` 列出已安装插件 |
| 语音前端 | ◐ | 远程使用 `.[remote,voice-io]`；ASR 默认 disabled，TTS 默认 null；本地 FunASR/ChatTTS 显式可选 |
| 手眼标定 | ◐ | `pip install -e ".[calib,piper]"` 或 `.[calib,so101]` |
| 动作/技能/状态自省 | ✅ | `jiuwensymbiosis-actions` / `-skills` / `-state`；`--mock-dual-arm` 列出离线双臂动作契约 |
| 技能金丝雀校验 | ✅ | `jiuwensymbiosis-canary` |
| Trace 回放 | ✅ | `jiuwensymbiosis-replay` |
| 核心测试 | ✅ | `pip install -e ".[dev]"`；`make test-core` |
| GUI 测试 | ◐ | `pip install -e ".[dev,gui]"`；`make test-gui` |

`make test` 默认只运行核心测试，仅需 `.[dev]`。运行两套无硬件测试时，安装
`.[dev,gui]` 后执行 `make test test-gui`。`make test-all` 还会包含集成测试，
需准备相应依赖及运行环境。
`.[gui]` 提供工作台的界面依赖；其它已安装的 GUI 插件各自提供所需的界面依赖。

矩阵维护时应同时核对以下权威源：

- [`env/base.py`](../../../jiuwensymbiosis/env/base.py)：Capability 词表；
- [`api/actions.py`](../../../jiuwensymbiosis/api/actions.py)：动作词表（`ActionSpec`）；
- [`adapters/_common/capability_spec.py`](../../../jiuwensymbiosis/adapters/_common/capability_spec.py)：能力→动作映射；
- [Piper Env](../../../jiuwensymbiosis/adapters/piper/env.py)、[SO-101 Env](../../../jiuwensymbiosis/adapters/so101/env.py)、[Cruzr Env](../../../jiuwensymbiosis/adapters/cruzr/env.py)：适配器声明；
- [离线 Mock 双臂](../../../jiuwensymbiosis/env/mock_dual_arm.py)：无硬件移动双臂，不参加 YAML 适配器发现；
- [`agent/config.py`](../../../jiuwensymbiosis/agent/config.py) 与 [`agent/builder.py`](../../../jiuwensymbiosis/agent/builder.py)：执行和 Rail 开关；
- [`pyproject.toml`](../../../pyproject.toml)：Python、可选依赖和 CLI 入口。

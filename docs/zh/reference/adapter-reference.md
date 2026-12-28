# 机器人适配器参考

> 类别：Reference。本页集中查询适配器的稳定契约、参数和实现位置。

第一次实现适配器请阅读[构建第一个机器人适配器](../tutorial/02-build-first-adapter.md)；从 Mock 接入厂商 SDK 和真机请阅读[移植机器人硬件适配器](../how-to/port-hardware-adapter.md)。本页不提供顺序操作流程。

## 1. 适配器文件

```text
jiuwensymbiosis/adapters/<name>/
├── __init__.py
├── config.py
├── lowlevel.py
├── env.py
├── api.py
├── session.py
└── config_template.yaml

# 可选：手眼标定 wrapper（模板 calibration.py 拷贝到独立目录）
jiuwensymbiosis/calibration/adapters/<name>.py
```

| 文件 | 稳定职责 | 不应包含 |
|---|---|---|
| `__init__.py` | 导出命名后的 Session builder，作为适配器包入口 | 硬件或业务实现 |
| `config.py` | 配置 dataclass、`from_dict()`、`from_yaml()` | 硬件连接和任务文本 |
| `lowlevel.py` | 厂商 SDK、CAN、串口、Socket、相机和执行器 I/O | Agent、Rail、`@implements` |
| `env.py` | 能力、生命周期、观测、安全属性、Driver 包装 | 提示词和厂商流程编排 |
| `api.py` | `@implements(SPEC)` 绑定、机型几何、相机/标定/检测钩子 | 重复的检测/校正流水线 |
| `session.py` | Config/Env/Api、HTTP 客户端、可选本地进程和附加对象接线 | 大段业务实现 |
| `config_template.yaml` | 可部署起点及字段注释 | 用户任务和秘密凭据 |
| `calibration.py`（可选） | 手眼标定 wrapper，暴露 `CALIBRATION_ADAPTER_SPEC` | 标定求解/质检逻辑（归 calibration 子系统） |

模板位于 `templates/xxx_adapter/`。

## 2. 动作词表、能力与工具

动作契约由 `api/decorators.py:ActionSpec` 声明，共享词表实例集中在 `jiuwensymbiosis/api/actions.py`；能力词表由 `jiuwensymbiosis/env.base.KNOWN_CAPABILITIES` 定义。每个 `ActionSpec` 声明：名字、描述、能力门、参数名、结果形状、前置条件与效果（含屏障开/闭 `opens_access`/`closes_access`）、位置新鲜度、是否对规划器可见。

| Capability | 动作（`ActionSpec`） |
|---|---|
| `motion.cartesian` | `goto_xyzr`、`goto_pose`、`move_direction`、`get_pose`、`get_home_pose` |
| `motion.joint` | `move_joint`、`move_named_joint`、`get_joint_positions` |
| `motion.tool_pose` | `move_tool_poses` |
| `motion.servo` | （无独立公共动作；由 fast path 实时伺服 op `track_detect`/`track_grasp` 经 `api.servo_to_tip`/`env.servo_to_flange` 驱动） |
| `motion.base` | `navigate_relative`、`rotate_base`、`drive_arc` |
| `motion.base_servo` | （连续底盘驱动原语） |
| `motion.lift` | `set_lift_pose`、`lift_to_clearance` |
| `motion.waist` | `turn_waist` |
| `motion.goal` | `approach_for_grasp`、`approach_for_place`、`approach_target`、`navigate_to_pose`、`navigate_to_entity` |
| `motion.dual_arm` | `dual_arm_grasp`、`dual_arm_place` |
| `grasp.parallel` | `open_gripper`、`close_gripper` |
| `grasp.suction` | `activate_suction`、`deactivate_suction` |
| `manipulation.access` | `open_access`、`close_access` |
| `grasp.paddle` | （经 `dual_arm_grasp` 实现） |
| `vision.camera` | `get_image`、`pixel_to_base_xyz` |
| `vision.detection` | `get_grasp_info_simple`、`locate_for_grasp`、`locate_for_place`、`analyze_scene`、`locate_target` |
| `vision.search` | `search_target` |
| `simulation.truth` | `sim_list_entities`、`sim_get_robot_state`、`sim_get_entity_state` |

声明 `manipulation.access` 即声明本体有真实开合机构（门、抽屉或盖），必须覆盖泛型默认。`defaults.open_access` / `defaults.close_access` 是 fail-closed（`ok=False`，`reason="no mechanism"`），不会打开任何东西，也不是一行转发就算实现。测试用的内存闩在 Mock 上，不在 `api/defaults.py`。

新增 RGB-D、导航、仿真契约不会自动为旧适配器提供实现，绑定前提见
[目标定位与接近](robot-api.md#rgb-d-目标定位与接近)。

Env 手动声明硬件能力；Api 的能力**反推自它实现的动作的 spec**（加上声明的 marker 能力类属性）；有效工具能力为二者交集。Env 可声明无对应动作的标记能力，Api 有而 Env 无的能力不会生成工具。`MockSuctionEnv` 是 **仅测试用** 的吸盘本体（在 `tests/mocks/`）：与 `MockArmEnv` 一样有五项能力轴，但在 `grasp.*` 中只声明 `grasp.suction`（不声明 `grasp.parallel`）。需与 `MockSuctionApi` / `make_suction_session` 配对；不从安装包导出，`--mock` 仍构造 `MockArmEnv`。Piper、SO-101、Cruzr 仍不实现吸盘。Tutorial 的 SCARA + 吸盘仍是教学实现。

`adapters/_common/capability_spec.py` 提供能力→动作、能力→Driver 成员映射（`CAPABILITY_ACTIONS`、`CAPABILITY_DRIVER_MEMBERS`），供验证器与生成器共用，与 `api/defaults.py`、`env/protocol.py` 保持一致。

## 3. Driver Protocol 契约

Protocol 定义在 `jiuwensymbiosis/env/protocol.py`，**按能力切片**——一个能力一个协议，移动双臂本体没有 flange pose，台架臂没有轮子，单一"上帝协议"会把其中一方逼成 `NotImplementedError` 桩；`RobotDriver` 因此只有每个驱动都有的 `close()`，各能力加自己的兄弟协议。具体 Driver 使用结构化类型（`typing.Protocol`），不要求继承这些类。

| Protocol | 对应能力 | 必需成员 |
|---|---|---|
| `RobotDriver` | 所有驱动 | `close()`（幂等） |
| `CartesianDriver` | `motion.cartesian` | `home_pose`、`z_min_safe`、`flange_z_min_safe`、`tool_offset_mm`、`home()`、`get_pose()`、`move_to_pose_blocking(pose, ...)` |
| `JointDriver` | `motion.joint`（索引式，整向量） | `get_angles()`、`move_joint_blocking(q, timeout_s=...)` |
| `NamedJointDriver` | `motion.joint`（命名式，可部分命令） | `get_joint_positions()`、`move_joints_blocking(targets, timeout_s=...)` |
| `ServoDriver` | `motion.servo` | `servo_to_pose(pose)`（非阻塞） |
| `BaseDriver` | `motion.base`/`motion.goal` | `navigate_relative(dx_m, dy_m=0, dyaw_rad=0)`、`navigate_arc(radius_m, dyaw_rad)` |
| `MeasuredBaseDriver`（可选） | RGB-D 目标接近扩展 | `navigate_relative(...) -> MeasuredBaseMotionResult`，零位移请求也须实测停车 |
| `ContinuousBaseDriver` | `motion.base_servo` | `start_base_drive()`、`base_drive_running(handle)`、`steer_base_drive(handle, bearing_rad)`、`hold_base_drive(handle)`、`stop_base_drive(handle)` |
| `LifterDriver` | `motion.lift` | `set_lifter(q_lifter)` |
| `WaistDriver` | `motion.waist` | `turn_waist(delta_rad)` |
| `DualArmDriver` | `motion.dual_arm` | `home()`（双臂归位；具体协同由共享实现 + 本体钩子完成） |
| `CameraDriver` | `vision.camera` | `intrinsics`、`grab_frames()` |
| `SuctionDriver` | `grasp.suction` | `suction_state`、`suction_di_last`、`set_suction(on)` |
| `GripperDriver` | `grasp.parallel` | `set_gripper(on)`、`gripper_state` |
| `VisionDriver` | eye-in-hand `vision.detection` | `tf_flange_cam`、`calibration` |
| `HandGuidingDriver`（可选） | 人工拖动示教 | `hand_guiding(*, include_end_effector=False)` 上下文管理器（释放力矩→人工摆位→恢复前先同步目标，失败抛 `HandGuidingRecoveryError`） |

关键语义：

- 用 `isinstance(env.low_level, HandGuidingDriver)` 判断驱动是否支持手引导。夹持标定板示教时保持 `include_end_effector=False`，只释放机械臂力矩。**设为 `True` 会同时释放支持该操作的末端执行器，所持物体会掉落。**
- `ManualGuidance` 和 `GuidanceHold` 是 `calibration/domain/ports.py` 中的可选标定端口。需要手动示教或中途保持姿态时，由 `jiuwensymbiosis/calibration/adapters/<name>.py` 中的标定包装器调用驱动实现相应端口。不要向 Env 添加这些接口。
- `navigate_relative` 和 `navigate_arc` 用 `dispatched` 报告非零运动命令的下发情况。`True` 表示确认已下发，`False` 表示确认未下发（如进程启动失败），`None` 表示无法确认。该字段与执行结果 `ok`、实测停车状态 `settled` 相互独立。只有 `True` 能作为自动恢复的派发依据。
- Cruzr 内置轮速 worker 的结果必须包含布尔型 `ok` 和 `dispatched`。字段缺失或类型错误时，适配器返回 `ok=False` 和 `reason="wheel_bad_output"`，保留有效的派发标记以及 `skip_recovery`、`recovery_managed`，无法确认派发时用 `None`。通用 `ResidentWorker.request_json()` 仅在坏回包中提供 `ok` 和 `reason`，由 Cruzr 适配器补齐派发状态。`MeasuredBaseMotionResult` 允许旧驱动省略派发标记。
- 常驻轮速 worker 在尝试写入请求前不可用时，Cruzr 可以回退到单次执行。尝试写入后不重发。回包无法解析，或丢失回包后已确认 worker 停止时，返回 `wheel_bad_output` 和 `dispatched=None`。无法确认停止时，当前请求抛出 `RuntimeError`，后续运动和 `close()` 抛出 `HardwareCleanupError`。
- 单次轮速 worker 启动失败返回 `wheel_worker_error` 和 `dispatched=False`，允许下次调用。启动后通信失败、超时、异常退出或缺少有效 JSON 对象时抛出 `HardwareCleanupError`，阻止后续运动。
- `stop_base_drive(handle)` 应幂等，成功和失败都返回布尔值 `ok`、`dispatched`。后者覆盖该句柄的整个驱动过程，保持和停车命令不计入。接近流程对缺失或非布尔的派发标记记录告警，按 `None` 处理。合并多步派发状态时，只要有一次确认下发就返回 `True`，全部确认未下发才返回 `False`，其余情况返回 `None`。
- 空停车结果按 `drive_failed` 处理。Cruzr 的 `--forward` 和 `--spin` 超时均返回 `ok=False`。连续前进接近流程将 `drive_timeout` 和 `sigterm` 视为失败，并保留原始原因。
- `get_pose()`/`home_pose` 返回厂商 Pose，可为 SCARA 的 `(x,y,z,r)` 或六轴的 `(x,y,z,rx,ry,rz)`；
- `defaults.goto_xyzr` 接受完整且有限的 XYZ 读数。对不提供 `rx` 和 `ry` 的本体，`preserve` 使用固定倾角 `(180°, 0°)`。未指定偏航时保留 `rz` 或 `r`，仅提供 XYZ 的本体使用 `0°`。空样本、无效读数或只提供一个倾角的 `preserve` 请求会在下发前被拒绝。
- `move_to_pose_blocking()` 接收 FLANGE 目标，必须阻塞至完成或失败；TIP↔FLANGE 转换属于 Api 层（`goto_xyzr`）；
- `move_joint_blocking()` 的单位由适配器约定，但必须与 `joint_limits` 一致；
- `servo_to_pose()` 非阻塞，显式 `False` 表示本周期未推进，`True` 或兼容的 `None` 表示已接受；
- 底盘动词用**米**（检测用毫米），返回 `{ok, reason, ...}`；
- `grab_frames()` 返回对齐的 `(rgb_uint8, depth_m_float32)` 或 `None`；
- `close()` 必须幂等。
- 安全护栏拒绝越界目标时抛出 `SafetyViolationError`。API 层的参数预检使用 `ValueError` 子类 `PreDispatchRefusal`，默认错误码同为 `"safety_rejected"`。
- 下发前如果无法读取或解析必需的起始状态，从 `jiuwensymbiosis.errors` 导入 `PreDispatchRefusal` 和相应的错误码常量。关节反馈用 `JOINT_FEEDBACK_UNAVAILABLE`（`joint_feedback_unavailable`），笛卡尔位置或朝向用 `POSE_FEEDBACK_UNAVAILABLE`（`pose_feedback_unavailable`）。工作台分别提示检查关节读数或当前位姿。RecoveryRail 不会因这条未下发的指令释放或归位。
- 可以直接抛出 `PreDispatchRefusal(message, code=JOINT_FEEDBACK_UNAVAILABLE)`，也可以用同模块的 `pre_dispatch_feedback(message, code=...)` 上下文管理器仅包裹下发前的读取和解析。目标校验、指令下发和到位检查须放在该范围外。
- 已下发指令后才发现反馈丢失或未到位时，按运行期故障处理。若异常继承了跳过恢复的标记，必须显式设置 `skip_recovery=False`，保留恢复流程。
- fastagent 跟踪动作中的预检拒绝只针对当前指令。`SafetyViolationError` 和 `PreDispatchRefusal` 都设置了 `skip_recovery=True` 和 `pre_dispatch_only=True`。自定义预检异常应使用相同标记。若适配器要求本次跟踪保持原位，可单独设置 `skip_recovery=True`。继承预检异常时还应显式设置 `pre_dispatch_only=False`。

当前具名的 `VisionDriver` Protocol 只覆盖 eye-in-hand 标定。SO-101 等 eye-to-hand 适配器以机型专属的结构化接口暴露 `tf_base_cam` 和 `calibration`，并声明 `vision.eye_to_hand` 标记能力；目前还没有独立命名的 eye-to-hand Protocol。

多能力驱动可定义组合 Protocol 收紧 `low_level` 类型；`PiperFullDriver` 是
`CartesianDriver + JointDriver + CameraDriver + GripperDriver + VisionDriver` 的现有示例。

## 4. BaseRobotEnv 契约

`BaseRobotEnv` 的抽象方法：

| 方法 | 语义 |
|---|---|
| `connect()` | 打开硬件连接，必须幂等 |
| `disconnect()` | 释放硬件，任何状态调用都应安全 |
| `get_observation()` | 最佳努力快照，瞬时传感器缺口不应导致整次调用失败 |
| `home()` | 回到本体的安全姿态；`home` 是唯一无条件动作，不允许由笛卡尔默认代劳，故声明为抽象方法 |

`RobotObservation` 字段：

| 字段 | 类型 | 约定 |
|---|---|---|
| `pose` | `Optional[dict]` | SCARA 常用 `x,y,z,r`；六轴常用 `x,y,z,rx,ry,rz` |
| `joints` | `Optional[list[float]]` | 单位按机器人约定 |
| `rgb` | `Optional[np.ndarray]` | H×W×3 `uint8` |
| `depth` | `Optional[np.ndarray]` | H×W `float32` 米，与 RGB 对齐 |
| `extra` | `dict` | 夹爪、力矩或状态标志等轻量信息 |

Env 属性：

| 属性 | 默认 | 消费者 |
|---|---|---|
| `low_level` | `None` | Env 默认动词和视觉受控穿透 |
| `z_min_safe` | `None` | SafetyRail 的 TIP Z 下限 |
| `workspace_bounds` | `None` | SafetyRail，顺序 `(xmin,ymin,xmax,ymax)` |
| `joint_limits` | `None` | SafetyRail，按关节名匹配；不在映射中的关节不检查 |
| `joint_names` | `joint_limits` 的键序 | 索引式驱动的完整关节顺序。名称必须非空且唯一，与驱动读写向量同序。只配置部分限位时必须显式声明完整的 `joint_names` |
| `home_pose` | `None` | `Api` 的 `get_home_pose()` |
| `tool_offset_mm` | `0.0` | TIP↔FLANGE 几何；非数值或非有限则拒绝 |
| `joint_units` | `None` | `move_joint`/观测关节的单位（`"deg"`/`"rad"`；未声明视为未知） |
| `default_orientation_policy` | `None` | `goto_xyzr` 省略时的默认倾角 |
| `base_step_limits` | `None` | SafetyRail，底盘单命令 `(max_abs_translation_m, max_abs_turn_rad)` |
| `lift_limits` | `None` | SafetyRail，`set_lifter` 的软限位 |
| `waist_step_limit_rad` | `None` | SafetyRail，`turn_waist` 单命令上限 |
| `cameras` | `(None,)` | 可感知相机列表（最佳优先）；`grab_calibrated_frame(camera)` |
| `holding_payload` | 无 | 世界状态及恢复逻辑。RecoveryRail 对已确认持物的 `motion` 动作失败保留夹持，仍尝试归位（优先 `recovery_home`） |
| `urdf_path`/`arm_chains`/`arm_joints` | `None` | 派生 `planning.reachability`；双臂各自驱动的关节 |

上表中由 SafetyRail 消费的包线属性：`None` 才表示不检查；非 `None` 但畸形或非有限会直接拒绝（fail-closed），不会降级为跳过。

已有默认委托：

| Env 动词 | Driver 目标 |
|---|---|
| `get_flange_pose()` | `driver.get_pose()` |
| `move_to_flange(pose)` | `driver.move_to_pose_blocking(pose)` |
| `move_joint(targets)` | 命名式直达 `move_joints_blocking`。索引式按 `joint_names` 组装完整向量后调用 `move_joint_blocking(q)` |
| `set_end_effector(True/False)` | 按能力调用 `set_gripper()` 或 `set_suction()` |
| `grab_rgb()` | 默认返回 `get_observation().rgb` |

`move_joint(targets)` 接收非空的关节名到绝对位置映射。每个位置以及 `move_named_joint` 的 `position_rad` 必须是可表示为有限浮点数的实数。布尔值、数字字符串、`null`、`NaN`、无穷大和转换溢出的数值均在下发前拒绝。旧调用方若使用 `"0.2"`，请改传 `0.2`。

索引式驱动显式声明了完整的 `joint_names` 且目标覆盖全部关节时，Env 无需先读回。部分目标需要先用 `get_angles()` 读取完整的一维有限向量，保留其余关节的位置。沿用 `joint_limits` 键序的旧适配器即使目标覆盖全部限位键，也要读回并核对向量长度。读回失败、长度不符或名称未知时拒绝下发。

Cruzr 的 `move_joints_blocking` 在当前连接从未收到状态帧时才允许已知关节开环，`open_loop=True` 不能证明已到位。收到过状态帧后，所有目标关节都必须有有效初始读数。空帧、名称重复或名称与位置数量不匹配时拒绝启动。到位判断需要在渐变运动结束后收到新的反馈帧。最终反馈缺失、无效或超出容差会报错。

**Piper 配置迁移**　`joint_limits` 可以省略、设为 `null` 或空映射，也可以只列部分关节。旧键 `J1` 至 `J6` 会归一为 `j1` 至 `j6`。请删除重复的大小写别名并修正未知关节。上下界须为有限数值且下界不大于上界。旧版会跳过的错误条目现在会导致配置加载失败。

`reset()` 和软件 `emergency_stop()` 默认无操作。物理急停始终属于硬件安全系统。

### 运动反馈与已知地图导航

驱动应区分命令发布、到达和停稳。Cruzr 保留开环模式的发布回执，调用方应检查 `reached`。没有关节反馈时，即使 `ok=True`，也会返回 `open_loop=True` 和 `reached=False`。通过 `parse_chain_xml(xml, root_link, leaf_link).limits()` 可以直接读取 URDF 文本中声明的关节范围。原有文件入口 `parse_chain` 仍可使用。缺少关节名、类型或父子链接时，解析会抛出 `ValueError`。

主进程可安装 `pip install -e ".[navigation]"` 读取地图图像。下例仅核验本地地图和生成速度配置，不会启动 ROS 或下发运动。将 `run_dir` 指向包含 `map/map.yaml` 和其 `image` 字段指定的灰度图 的目录。

```python
from jiuwensymbiosis.motion.exploration.options import SPEEDS
from jiuwensymbiosis.motion.navigation.map_binding import MapBinding

binding = MapBinding.from_run_dir(run_dir, scene_id="room")
parameters = SPEEDS["standard"].navigation(rate="1x")
```

将下例保存为地图目录旁的 `nav2.yaml`，按实际场景和采集批次修改标识。构建器相对会话文件解析地图 YAML，图像必须位于地图目录内。创建会话时不会连接设备。三值图像的 205 像素按 Nav2 Jazzy 的闭区间阈值处理，`free_thresh: 0.25` 时为空闲，0.196 时为未知。

```yaml
adapter: nav2
scene_id: room
source_run_id: survey_01
map_reference_yaml: map/map.yaml
ros_domain_id: 0
use_sim_time: true
endpoints:
  base_frame: base_footprint
  camera_frame: camera_optical_frame
  odom_topic: /odom
  amcl_topic: /amcl_pose
  initial_pose_topic: /initialpose
  rgb_topic: /camera/color/image_raw
  depth_topic: /camera/depth/image_raw
  camera_info_topic: /camera/color/camera_info
  camera_info_qos: sensor
  e_stop_topic: /e_stop
```

```python
from jiuwensymbiosis.adapters.nav2 import build_nav2_session

session = build_nav2_session.from_yaml("nav2.yaml")
```

独立解释器需安装 ROS 2 Jazzy、Nav2、TF2、NumPy、PyYAML 和 Pillow。另行启动地图服务与导航栈，系统时钟使用 `use_sim_time: false`。worker 加载 Fast DDS 配置时会选择对应中间件。里程计、AMCL 和相机订阅默认采用 best-effort、volatile。如果 CameraInfo 发布端使用 reliable、transient-local，可设 `camera_info_qos: latched`。收到缺少样本的提示时，请核对话题名和发布端 QoS。

显式连接会话。StepAgent 在每轮首次调用模型前登记地图和定位版本，不会为此启动未连接的环境。定位不可用时可继续对话，导航返回 `missing_navigation_plan`。若回合内重新定位，旧目标会被拒绝。下一轮会重新登记，普通观测不能解除本轮拒绝。

FastAgent 调用 `prepare_navigation(snapshot=world)` 绑定规划时的 `WorldState`，缺少定位数据会报告 `missing_planning_localization`。重规划前的状态探测失败时，动作仍须独立通过实时定位校验。定位版本改变时会在预算内重规划。只有通过校验的非空替代计划才能使用新版本，重规划失败或预算耗尽时仍会拒绝过期目标。

直接调用 API 时，在规划前调用 `session.api.prepare_navigation()`。首次有效观测也会登记，后续普通观测不会刷新已有计划。三参数动作 `session.api.navigate_to_pose(x_m, y_m, yaw_rad)` 拒绝缺少登记或版本过期的计划。重新定位后需要重新登记并规划。已有显式计划可通过 `session.api.navigate_with_plan_guard` 传入 `expected_map_binding` 和 `expected_localization_epoch`。在 `finally` 中执行 `session.disconnect()` 并保留清理异常，断连后必须显式重连。

只有目标成功、存在最终位姿且里程计连续停稳，导航才会返回成功。取消任务会中止后续自动恢复；已确认持物的运动故障会跳过释放。若收到 `stop_confirmation="unknown"`，停止追加动作。显式调用 `cancel_navigation()` 并取得新的实测停稳回执后，才可继续运动。急停锁存不会因取消而解除。

## 5. Api、`@implements` 与覆写规则

Api 子类化 `BaseRobotApi`，用 `@implements(SPEC)` 绑定每条动作。内置默认行为由 `api/defaults` 提供，覆盖常见运动、关节、抓取、取图和视觉流程。

| 情况 | 处理 |
|---|---|
| 行为与公共语义一致 | `@implements(SPEC)` 后 `return defaults.<action>(self, ...)` 一行转发 |
| TIP/FLANGE、姿态或字段名不同 | 覆写方法体 |
| 需要机型专属语义 | 仍是 `@implements(SPEC)`，契约来自 spec；实现只写"怎么做" |
| 硬件有词表外的新能力 | 先完成能力扩展契约，再新增动作（在 `api/actions.py` 加 `ActionSpec` + 在 Api 上加 `@implements`） |

`BaseRobotApi.flange_to_tip(flange)` 是 tip 换算的契约入口：入参是 SafetyRail / `direction_target` 解析出的法兰目标对象，返回值必须是含数值 `x` / `y` / `z` 的映射。基类默认把 `env.tool_offset_mm` 沿法兰局部 +Z 旋到基座坐标系（与共享的 `tip_offset_in_base` 相同）；对竖直下垂工具（rx=180、ry=0）数值仍是 `z - tool_offset_mm`。默认欧拉约定是 extrinsic xyz（`R = Rz@Ry@Rx`，SciPy `Rotation.from_euler("xyz", …, degrees=True)`）；缺 `rx`/`ry` 时按 180/0 处理。工具轴或欧拉约定不同的本体必须覆写。没有可调用的 `flange_to_tip` 时（例如测试桩不是 `BaseRobotApi`），有工具偏移的 `move_direction` 仍会被拒绝。Rail 审批的同一目标只会在动作走 `defaults.move_direction`（或显式传入 `resolved_target=`）时交给动作；自行覆写 `move_direction` 且不消费该目标的实现，不会自动获得这一保证。

构造 `SafetyRail` 时若传入 `watch_tools`，会完全替换按能力推导的监控集合；传入空集合表示不监控任何动作。把 `move_direction` 排除出去等于关掉它在 rail 侧的绝对包线检查，该动作仍会执行并自行解析目标。

`@implements` 将 `ToolMeta`（spec + 由这个本体签名推导的 `input_params`）挂到方法上；签名接不下 spec 承诺的参数时，导入即抛 `ContractViolation`。bring-up、标定与调试视图**不是动作**：不加装饰器，用 `scripts/` 下的脚本驱动。

视觉适配器实现 `@implements(PIXEL_TO_BASE_XYZ)` 的 `pixel_to_base_xyz(u, v, depth_m)` 投影动作：eye-in-hand 可转发 `perception/vision.default_pixel_to_base_xyz`（提供 `pose_to_tf` 回调，组合实时 `T_base_flange @ T_flange_cam`，并按标定应用 XY 校正），eye-to-hand 使用 `T_base_cam`。`locate_for_grasp`/`locate_for_place`/`analyze_scene` 已由 `perception/scene3d` 共享实现（`api/defaults` 转发），直接消费标定 `CameraFrame` 与检测器钩子；`search_target`/`approach_for_grasp`/`approach_for_place` 已由 `motion/approach` 共享实现——适配器只提供相机/标定/检测钩子，并在需要机型专属几何时覆写。

### 抓取证据（grasp evidence）

`close_gripper` / `activate_suction` 指令成功**不等于**已持物：fastagent 只在拿到实测证据时才建立 `payload.held`，证据未知即失败关闭（fail closed）。证据按以下优先级聚合，任一否定证据（矛盾）优先：

1. 结果字典里的显式证据字段：`grasp_confirmed`、`holding_payload`、`contact`（`contact` 双向计数——`False` 表示空闭合，`True` 表示停在物体上；见 `contracts.CloseEffectorResult`）。
2. Api 上的可选钩子 `is_grasp_confirmed(result) -> bool`（so101 风格：由驱动给出保守的接触判定）。

Piper 的 `close_gripper` 属于第 1 类。固件没有速度设置，因此合爪是一串按时钟开环下发的宽度命令：从合爪开始时已生效的命令（最后下发的宽度；连接时下发的是 0）按 `gripper_close_speed_mm_s` 匀速降到 0，每条都用 `gripper_effort`，最后一条恰为 0。命令宽度从不变大，因此对已夹住的物体再合一次不会把它放松；反馈不改变任何命令：斜坡不等手指，宿主卡顿之后斜坡一步跳到时钟走到的位置。夹持力就是固件在 0 目标下、力度上限 `gripper_effort` 以内施加的力，软物体会被压进去，直到它承受住这个力。接管一个仍在进行的张开时，合爪从该张开的宽度起步，而不是从滞后的实测开口起步。刚连接时已生效的命令是使能命令的 0，所以在任何张开之前下发的合爪会立即命令 0，和单条命令合爪一样。夹爪反馈帧按 SDK 时间戳区分，但按本机读到的时刻计时，因此 CAN 时间戳与本机时钟的偏差既不会让帧一直新鲜，也不会让帧一直过期；帧到达后 0.5 s 内算新鲜。命令到 0 之后，合爪在第一条显示手指静止至少 0.15 s 的新鲜读数处结束，或者在合爪开始时确定的截止时间结束：斜坡自身用时加 `gripper_settle_s`（默认设置下从 70 mm 起为 1.75 s + 0.8 s），任何情况都不延长。结论取自这条静止读数，其开口与力度必须一致：手指张开超过 2 mm 且力度读数的大小（SDK 的读数带符号）至少为手指所能显示力度的一半时，`contact` 为 `True`；手指合拢在 2 mm 以内（空闭合停在 0-0.9 mm）且力度低于这一半时为 `False`；此时结果附带 `width_mm`。手指所能显示的力度是 `gripper_effort`，但最多取 2000：无论上限设多少，力度读数都在约 2.08 N·m 处不再上升（台架：上限 3000 和 5000 时读数为 2058-2086），所以超过约 2000 后夹持力不会更大，接触按这个封顶值判断。其余情况结果未知：命令已执行，结果仍为 `ok: true`，但 `width_mm` 和 `holding_payload` 为 `null`，`reason` 说明持物情况未知，结果不含 `contact`，抓取按未确认处理。fast runner 随即以 `error_code` 为 `grasp_unconfirmed` 让这一步失败；抓取重试中的合爪也是如此，而且重试就此结束：只有空闭合才会重试，每次合爪都是空闭合时这一步以 `grasp_not_confirmed` 失败。工作台随后提示操作者检查夹爪的反馈通道，并说明物体多半在哪里：开启失败恢复（默认）时，runner 在回零之前先张开夹爪，物体通常已在抓取位置附近松开；关闭失败恢复时，物体可能仍被夹着。未知的情况包括：手指张开却未压紧（半空停住、CAN 总线丢帧）；手指合拢却在压紧；没有力度读数；截止时间前没有静止读数（没有反馈、反馈过期、手指慢于斜坡、物体持续变形）。静止读数要求最后一条命令之后、`gripper_settle_s` 之内有两帧相隔至少 0.15 s 的新鲜反馈，约为两个反馈周期：最小值 0.3 s 需要约 10 Hz 以上的反馈（4 Hz 需要 0.5 s，2 Hz 需要 0.8 s），反馈相对该设置太慢时每次合爪都是未知。这一判据有两个盲区：手指在半空以上限力度压在不在两指之间的东西上（手指卡住、手指压在桌面上）时会被判为抓到；`gripper_effort` 很小时，手指空闲时的力度读数可能已达到压紧所需的份额（尚未在台架上测量）。完全没有反馈时，合爪同样以命令 0、力度不超过上限结束。合爪被其他夹爪命令接管时返回 `ok: false`、`state: "unknown"`、`holding_payload: null`，与张开被接管时一致。任何其他夹爪命令都会结束另一线程正在进行的合爪，关闭驱动也会。夹爪命令使用发起它的任务令牌，包括在已连接的会话上调用 `run_robot_task(cancel_token=...)` 时传入的令牌。令牌取消后才开始的合爪或张开不会下发，返回与被其他命令接管时相同的结果。正在执行的命令即使在任务已退出后，也会在下一次轮询时用原令牌检查取消状态。共享恢复逻辑在调用松开和归位时也绑定会话令牌，包括工作台对话中的恢复。直接调用适配器的宿主可用 `session.task_scope` 或 `bind_cancel_token` 绑定令牌。以这种方式被拒绝的松开不会被报告为已松开：张开被其他夹爪命令或已取消的运行拒绝时，`env.set_end_effector(False)`（RecoveryRail 的兜底路径）会抛出异常。夹爪配置必须是数值（不接受布尔值、字符串或 `None`）：`gripper_settle_s` 不得小于 0.3 s，这是能判定合爪的最短等待；`gripper_close_speed_mm_s` 取 10 到 100；`gripper_effort` 为 1 到 5000 的整数，即 SDK 的范围（超过约 2000 后夹持力不再增大，见上文）；`gripper_open_mm` 须大于 0 且不超过夹爪行程：张开到手指到不了的宽度永远报不到位，手中无物也就永远无法确知。`gripper_open_mm` 和 `gripper_settle_s` 都没有上限，因为 SDK 没有给出。宽度命令自带的力度（驱动的 `set_gripper_width(width, effort=...)`）只对这一条命令有效：之后的合爪用 `gripper_effort`。是否确知手中无物由驱动记录：它发出的每条夹爪命令，不论来自谁（Api、`env.set_gripper_width`、驱动本身、连接时的使能命令），都先把它置为未知；只有合爪的结论（持物或空）和到位的宽度命令会重新确立它：完全张开（宽度恰为 `gripper_open_mm`）使手中为空；手中已确知无物时，不使已生效命令变窄的宽度命令也保持为空。持物或未知时，其他到位的宽度命令都使状态保持未知：夹住的物体会把手指挡在原处，目标落在那里 1 mm 以内的命令会在物体仍被夹着时到位。较窄的宽度命令会这样；手指已经比 `gripper_open_mm` 更宽时被抬高到手指所在宽度的张开（见下文）也会这样，它到位时手指根本没有移动。因此重新连接后从未知开始。只有驱动层比 `gripper_open_mm` 更宽的宽度命令（代码模式、脚本）会让手指张得比它更宽，Api 和 `PiperEnv` 都不会把手指张到它以上。实测开口或已生效的命令略高于 `gripper_open_mm` 时（读数偏差，或 `gripper_open_mm` 精细到微米以下、命令按微米取整后偏高），张开同样会被抬高。原先持物或未知时，此后 Api 的张开和 RecoveryRail 的兜底张开都使手中保持未知，直到下一次合爪。随附的 `piper.yaml`（90 mm，比台架上手指能到的读数 89.1-89.7 mm 都宽）两种情况都不会出现。第一种情况还留有一个缺口：比 `gripper_open_mm` 更宽的手指合爪时可能把软物体压到 `gripper_open_mm` 以下，完全张开于是发往 `gripper_open_mm` 本身；物体回弹越过它不足 1 mm 时，这次张开到位，手中被认为无物（`holding_payload: false`），而手指仍压着物体。`open_gripper(width_mm)` 只在确知手中无物且实测开口已知时才按该宽度张开，而且宽度须为大于 2 mm 的有限值；实测开口和已生效的命令都是下限，手指不会因此合拢。持物或持物情况未知时完全张开：合爪把物体压进去多少、物体回弹多少都没有测量。张开不会让已经比 `gripper_open_mm` 更宽的手指变窄，经 `env.set_end_effector(False)`（RecoveryRail 的兜底路径）张开时也是如此；没有实测开口时，由已生效的命令判断手指可能张得多宽。这样的张开发往手指所在的宽度，松不开手指夹着的东西：原先确知无物的仍为无物，否则为未知。张开命令之后的新鲜读数显示手指离目标宽度不超过 1 mm 时，张开即为到位，返回 `settled: true`；张开后确知手中无物时 `holding_payload` 为 `false`，否则为 `null`。`gripper_settle_s` 内未到位（手指停在半路，或没有反馈）的张开返回 `settled: false` 和 `holding_payload: null`，Api 和执行记忆都不会因此认为手中无物；张开在到位前被其他夹爪命令接管时返回 `ok: false`，持物情况同样变为未知。

`env.holding_payload` 将驱动依据实测反馈得出的持物状态提供给世界状态和恢复逻辑。原有的 `gripper_state` 字段记录最近的开合命令。

末端没有实测通道的本体，在 Api 类上声明 `trust_command_grasp = True`：指令成功即被接受为证据（运行时打 warning 日志，可审计）。这是**显式降级声明**——默认 fail closed 不变；驱动获得反馈通道后删除该声明并改为提供实测证据。`env.holding_payload` 可能滞后，不能替代本次抓取的反馈。明确的否定证据优先于命令信任，结果中 `holding_payload: null` 表示未知。

## 6. Config 与 Session Builder

路径字段由 Config 的 `path_fields: ClassVar[tuple[str, ...]]` 声明（无路径可省略）。`from_yaml` 使用 `adapters._common.config.load_yaml_config`，与 Runtime、smoke 共用 `parse_config`；解析支持扁平及历史嵌套配置，不因文件暂不存在而退回当前工作目录。

Config 至少提供 `from_dict(data)` 和 `from_yaml(path)`。常用字段按能力选择：

| 分组 | 常用字段 |
|---|---|
| 基本与连接 | `name`、CAN/串口/网络地址、速度、超时 |
| 运动学 | Home 位姿、`tool_offset_mm`、姿态约定 |
| 安全 | `z_min_safe_mm`、XY 边界、`joint_limits` |
| 末端 | 开口、力、吸盘 I/O |
| 相机 | serial、分辨率、FPS、内参/标定路径 |
| 检测 | `detector.mode`；remote 的 `endpoint`；local 的模型、设备与阈值 |
| 抓放几何 | `z_correction_mm`、`grasp_z_offset_mm`、`place_z_offset_mm` |

`make_builder()` 签名：

```python
def make_builder(
    cfg_cls,
    env_cls,
    api_cls,
    *,
    config_factory=None,
    resource_keys=None,
    api_kwargs_from_cfg=None,
    sidecar_builders=None,
    managed_detector=False,
    decorate=None,
): ...
```

| 参数 | 作用 |
|---|---|
| `cfg_cls` | 带 `from_yaml`/`from_dict` 的 Config 类 |
| `config_factory` | 可选配置工厂，覆盖 cfg_cls 的加载方法；builder 以 `.config_factory` 公开实际工厂 |
| `resource_keys` | 有效 cfg → 设备资源键；builder 公开 `.resource_keys(cfg)`，供 Runtime/官方维护准入使用 |
| `env_cls` | 以 `cfg` 构造的 Env 类 |
| `api_cls` | 以 `env` 和可选 kwargs 构造的 Api 类 |
| `api_kwargs_from_cfg` | `list[str]` 声明式映射或兼容的 `cfg -> dict` 回调 |
| `sidecar_builders` | 每项接收 cfg，返回 context manager、零参工厂或 `None` |
| `managed_detector` | 默认 `False`；为视觉适配器设为 `True`，由 Session 创建、注入并关闭 `detector_client` |
| `decorate` | 最终 Session 装饰回调，普通适配器通常不用 |

声明式字段映射：

| 写法 | 结果 |
|---|---|
| `"z_correction_mm"` | `cfg.z_correction_mm` 传给同名 Api 参数 |
| `"camera_calib_path:calibration_path"` | 配置字段重命名后传入；目标名称须与 Api 构造参数一致 |

返回的 Builder 支持 `build(cfg)`、`.from_yaml(path)` 和 `.from_dict(data)`。
Config 的 `detector` 使用 `DetectorConfig`，加载器用 `parse_detector_config(data)` 解析完整
配置，缺省为 `disabled`。`managed_detector=True` 时 Api 构造方法须接受 `detector_client`
关键字参数，并复用该可调用客户端；只传 URL 的方式仅用于旧调用方兼容。

GroundingDINO/SAM2 提供 HTTP 推理服务。`make_detector_sidecar(cfg_attr="detector")`
只在 `detector.mode: local` 时启动本地托管子进程（sidecar），并随 Session 关闭。
`remote` 通过 `detector.endpoint` 连接外部管理的 HTTP 服务，包含独立运行的 `localhost`
服务；Session 只关闭自己的客户端，不停止该服务。`disabled` 不发起推理请求。
三个构造入口均接受 `include_sidecars=False`：维护连接跳过本地进程启动和客户端凭据解析，
仍注册客户端清理，显式推理时才按需连接。若适配器提供了 `decorate(session, cfg)`，构造器在维护模式下仍会调用它。
配置示例见[远程推理指南](../how-to/remote-inference.md)。

资源键与实际连接必须使用同一份有效配置。Cruzr 的 `ros_domain_id` 可在 YAML 中显式指定；
省略时在 Config 构建时捕获 `ROS_DOMAIN_ID`（默认 0）。ROS 初始化和命令 worker 使用该值，
已有 ROS context 的域不一致时拒绝连接。本地托管子进程的退出失败必须传播；若启动失败但已完成回滚，
可提供 `cleanup_report() -> CleanupReport` 确认释放，否则 Session 保留未知清理状态。

## 7. 共享感知与几何模块

| 模块 | 主要接口 | 用途 |
|---|---|---|
| `adapters/_common/builder.py` | `make_builder()`、`make_detector_sidecar()` | Session 客户端所有权与可选 local 子进程装配 |
| `adapters/_common/capability_spec.py` | `CAPABILITY_ACTIONS`、`CAPABILITY_DRIVER_MEMBERS` | 能力→动作/Driver 成员映射（验证器与生成器共用） |
| `perception/config.py` | `DetectorConfig`、`parse_detector_config()` | remote / local / disabled 配置及兼容归一化 |
| `perception/detector_client.py` | `create_detector_client()`、`segment_image()`；兼容 `init_detector()` | 可关闭的 HTTP 推理客户端 |
| `perception/detector_sidecar.py` | `detector_subprocess()` | 仅本地托管检测子进程的生命周期 |
| `perception/scene3d.py` | `locate_for_grasp()`、`locate_for_place()`、`analyze_scene()` | 标定帧→检测→掩膜点云→物体/表面几何（3-D 场景感知） |
| `perception/vision.py` | `detect_and_centroid()`、`apply_xy_correction()`、`default_pixel_to_base_xyz()`、`default_get_grasp_info_simple()` | 检测/校正/eye-in-hand 投影共享函数 |
| `perception/calibration.py` | `load_calibration()` | 版本化手眼标定加载 |
| `motion/approach.py` | `search_target()`、`approach_target_for_grasp()`、`approach_target_for_place()` | 寻靶→对准目标面→收敛到工作位姿（基础接近） |
| `motion/dual_arm.py` | `dual_arm_grasp()`、`dual_arm_place()` | 双臂协同抓/放（含接触力确认） |
| `contracts.py` | `GraspResult`、`ObjectGeometryResult`、`SPATIAL_RELATIONS` 等 | 动作结果类型 + 空间关系集（不归属任何层） |

### `create_detector_client`

```python
from jiuwensymbiosis.perception.config import parse_detector_config
from jiuwensymbiosis.perception.detector_client import create_detector_client

detector_cfg = parse_detector_config({
    "detector": {
        "mode": "remote",
        "endpoint": {"url": "http://127.0.0.1:8114"},
    },
})
# 独立脚本拥有客户端；适配器使用 Session 注入的 detector_client。
with create_detector_client(detector_cfg) as seg_fn:
    results = seg_fn(image_ndarray, text_prompt="blue box")
```

结果项包含布尔 `mask`、`box=[x1,y1,x2,y2]`、score 和 label。空列表表示成功推理没有检测结果。
服务不可达、超时、无效响应和结果过期抛出 `InferenceServiceError`，其 `code`
为对应的 `inference_*` 值；不会自动启动本地模型。

`init_detector(url)` 保留原 Python 调用方式，统一连接当前 `/v1` 接口，返回同样需要关闭的客户端，
也会显式抛出服务异常。新适配器使用 `managed_detector=True` 注入客户端，新脚本使用上面的上下文。

### `detect_and_centroid`

```python
with create_detector_client(detector_cfg) as seg_fn:
    result = detect_and_centroid(
        rgb=rgb_ndarray,
        depth_img_m=depth_ndarray,
        seg_fn=seg_fn,
        object_name="red block",
        tcp_at_grab=pose_at_grab,
        captured_monotonic_s=capture_started,  # 在采集开始前记录的 time.monotonic()
    )
```

成功结果包含 `u`、`v`、`depth_m`、best、mask shape 和 image shape。`depth_m` 取 mask
质心处小窗口内的深度中值；质心落在 mask 外（环形物的孔、弯折物的内侧）时，只取物体自身的像素：
以离质心最近的、有有效深度的 mask 像素为中心取同样大小的窗口，对窗口内有有效深度的 mask 像素取中值。观测失败原因包括
`no_detection`、`empty_mask`、`no_valid_depth`。HTTP 服务异常被报告为 `ok=False`、
`reason="detector_unavailable"`，并保留 `error_code="inference_*"`；取消继续向上传播。

### `apply_xy_correction`

```python
xyz_final, description = apply_xy_correction(
    xyz_raw=raw_base_xyz,
    xy_transform=calibration.get("xy_transform"),
    xy_correction_mm=calibration.get("xy_correction_mm"),
)
```

`xy_transform` 优先于旧式平移量。常规适配器不直接调用；共享流程统一调用。

## 8. Capability 扩展契约

只有现有字符串无法描述真实硬件功能时才扩展词表。一次扩展必须同步：

1. 在 `env/base.py:KNOWN_CAPABILITIES` 添加字符串；
2. 需要动作时在 `api/actions.py` 添加 `ActionSpec`，在 Api 加 `@implements`（仅当 `api/defaults` 真的完成该动作时才转发；`manipulation.access` 是 fail-closed，必须覆盖）；
3. 能统一委托时增加 Env 公共动词，否则由适配器实现；
4. Env 声明能力，Api 实现动作；
5. 更新 `capability_spec.py`、验证器和工具生成测试；
6. 涉及动作安全时增加对应 Rail 检查或明确由控制器负责；
7. 按 `KNOWN_CAPABILITIES` 更新[机器人 API 参考](robot-api.md#已知-capability)中的能力表，并同步[英文版](../../en/reference/robot-api.md#known-capabilities)。架构说明直接引用这份表。

不要为了绕过未知能力错误而随意增加字符串。标记能力可以没有动作，但应有明确消费者。

## 9. 验证器与测试入口

| 入口 | 作用 |
|---|---|
| `scripts/validate_adapter.py --module ...` | 静态检查目录、签名、能力对齐和 Driver 成员 |
| `scripts/smoke_test_adapter.py --module ...` | 使用桩驱动检查调用和 JSON 序列化，允许 NumPy 数组和标量转换。`ok=False` 也可能通过，缺少安全默认参数的动作标为 `skip` |
| `tests/unit_tests/env/` | Env、能力和安全属性参考测试 |
| `tests/unit_tests/api/` | 动作词表、`@implements` 和 capability 推导 |
| `tests/unit_tests/agent/` | Session、Builder、Rails 和工具装配 |
| `tests/mocks/` | API、双臂环境与会话、检测器和场景的测试替身 |

常见验证结果（验证器实际输出为中文+编号，此处按含义归纳）：

| 现象 | 含义 |
|---|---|
| 未知能力（如 E-04） | Env 字符串不在词表 |
| Api 能力不在 Env.capabilities 中（A-08） | 工具被能力交集过滤 |
| 驱动缺少能力所需方法（如 D-14） | 声明的能力与 Driver Protocol 不一致 |

## 10. 内置适配器实现位置对照

| 关注点 | Piper | SO-101 | Cruzr |
|---|---|---|---|
| 能力与 Env | `adapters/piper/env.py` | `adapters/so101/env.py` | `adapters/cruzr/env.py` |
| 厂商驱动 | `adapters/piper/lowlevel.py` | `adapters/so101/lowlevel.py` | `adapters/cruzr/lowlevel.py` |
| 几何 | `adapters/piper/geometry.py` | `adapters/so101/geometry.py` | `adapters/cruzr/geometry.py` |
| 标定 | `adapters/piper/_calibration.py` + `calibration/adapters/piper.py` | `adapters/so101/_calibration.py` + `calibration/adapters/so101.py` | `adapters/cruzr/_calibration.py`（仅相机标定加载） |
| Api（`PiperApi` / `So101Api` / `CruzrApi`） | `adapters/piper/api.py` | `adapters/so101/api.py` | `adapters/cruzr/api.py` |
| Config | `adapters/piper/config.py` | `adapters/so101/config.py` | `adapters/cruzr/config.py` |
| Session | `adapters/piper/session.py` | `adapters/so101/session.py` | `adapters/cruzr/session.py` |

Piper 的 30° 倾斜工具、历史嵌套 YAML 和临时 Z 校正都属于机型特例；新适配器只在硬件确有相同约束时复用。工具偏移修复的坐标契约、边界和升级影响见 [Piper 坐标与迁移说明](piper-coordinates.md)。Cruzr 的双臂 + 升降可达性（`Reachability` 覆写）、头/腰双路相机、ROS 2 驱动也属于机型特例，通用机制（`scene3d`/`approach`/`dual_arm` 共享实现）不要复制到别处。

## 11. 模板与新硬件文件职责

`templates/xxx_adapter/` 提供六个 Python 文件及一份 YAML 模板，另有可选标定模板。模板减少重复配置和装配代码，实际工作量取决于驱动、几何、传感器及行为差异。

| 文件 | 适配器负责的内容 |
|---|---|
| `__init__.py` | 导出适配器公共入口 |
| `config.py` | 配置结构及 YAML/dict 解析 |
| `config_template.yaml` | 硬件、感知和安全参数示例 |
| `lowlevel.py` | 厂商 SDK 或通信协议；实现设备支持的 Driver 协议 |
| `env.py` | 生命周期、观测、能力声明、单位、几何与安全属性 |
| `api.py` | 动作绑定；复用通用函数或实现设备特有语义 |
| `session.py` | 用 `make_builder` 装配配置、Env、API、客户端和可选本地进程 |
| `calibration.py`（可选模板） | 标定适配包装；按模板说明放入 `calibration/adapters/<本体>.py` 并暴露 `CALIBRATION_ADAPTER_SPEC` |

能满足共享实现假设的动作直接转发 `defaults`。坐标、传感器、末端控制或恢复语义不同的动作，需要适配器实现与验证。若已有动作词表不能表达新需求，应先设计共享契约，再增加实现。

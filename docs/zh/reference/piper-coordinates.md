# Piper 坐标、安全边界与迁移说明

本页描述 Piper 工具偏移修复后的契约。位置单位为 mm，角度单位为度；TIP 是工具尖端，FLANGE 是法兰原点，两者的位置均以基座坐标系表达。

## 工具变换

`tool_offset_mm = L` 是沿 **flange-local +Z** 的非负工具长度。所有读写和驱动安全检查共用 `utils/geometry.py:tip_offset_in_base`（Piper 的 `adapters/piper/geometry.py` 只做 re-export）：

```text
R = Rz(rz) @ Ry(ry) @ Rx(rx)
offset = R @ [0, 0, L]
tip = flange + offset
flange = tip - offset
```

这是 extrinsic xyz 约定，即 SciPy `Rotation.from_euler("xyz", ..., degrees=True)`。厂商 SDK 的矩阵转 RPY 公式与此一致，参见 [Piper SDK FK](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/kinematics/piper_fk.py) 和 [SciPy 欧拉角约定](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_euler.html)。软件约定的一致性不等于安装工具及具体固件已经通过真机验收。

`goto_xyzr` 固定 `rx=180, ry=30`，使用指定或当前的 yaw。`servo_to_tip` 接受可选 `rx` 和 `ry`，各自缺省或为 `None` 时使用对应的默认值 180° 和 30°。采用默认倾角时的偏移如下。

```text
offset = (-0.5*L*cos(rz), -0.5*L*sin(rz), -sqrt(3)/2*L)
```

例如 `L=95`，TIP 目标 `(200, 20, 100)`：yaw=0 时法兰为 `(247.5, 20, 182.2724...)`；yaw=90 时法兰为 `(200, 67.5, 182.2724...)`。`get_pose()` 使用实时的完整姿态，支持任意 rx/ry/rz。

## 接口和 home

| 接口 | 坐标语义 |
|---|---|
| `api.get_pose()` / `api.get_home_pose()` | TIP；home 使用存储目标的姿态进行变换 |
| `api.goto_xyzr()` | TIP 目标，使用上述固定倾角 |
| `api.servo_to_tip()` | TIP 目标，接受可选 `rx/ry`，角度为度 |
| `api.move_direction()` | 保持当前完整姿态进行基座轴向平移；预检和返回的 `pose` 均为 TIP；SafetyRail 在 rail 路径上解析同一 TIP 目标并做包线检查 |
| `env.get_observation().pose` | TIP，与规划状态、状态 CLI 和 trace 中的位姿一致 |
| `env.get_observation().extra["flange_pose"]` | 同一次采样的原始 FLANGE 位姿 |
| `env.get_flange_pose()` / `env.home_pose` / `driver.home_pose` | FLANGE |
| `env.move_to_flange()` / `env.servo_to_flange()` | FLANGE 目标，驱动再检查工具尖端 |

没有校准锚点时，`home_pose_xyzrxryrz_mm_deg` 已是 FLANGE 配置。有旧版 `object.xyz_base_mm` 锚点时，home 的法兰 Z 保持旧物理目标：`anchor_z + home_lift_mm + L`，XY 为锚点位置，姿态继承连接时的读数。`home_use_init_pose=True` 优先选择连接时的完整法兰位姿。摄像头标定文件是否存在，不决定 home 的坐标语义；是否有锚点才决定配置来源。

`get_home_pose()` 只读取配置目标，不驱动硬件；未连接或已断开时抛出说明未连接的 `RuntimeError`。`home()` 下发存储的法兰目标，并经过与其他笛卡尔运动相同的检查。超出这些目标限制的 home 会被拒绝。

初始化会提前诊断 home 是否满足同一套目标边界及指令量化要求：静态配置 home 在 CAN 预检查前检查；启动快照或继承实时朝向的 home 在读数完成后检查。超界会警告具体原因，并提示普通及自动恢复回位将被拒绝，但保留连接用于观测或关节标定。配置格式、非有限值等错误仍会拒绝初始化。诊断不修改 home，也不替代每次 `home()` 的运行时检查；通过检查不保证 IK 可达或回位轨迹无碰撞。

`move_direction()` 从一次实时法兰采样推导目标，保留 rx/ry/rz，再换算 TIP 进行预检；走 SafetyRail 时由 rail 解析同一目标并做包线检查，再交给动作。`env.move_to_flange()` 与原始法兰伺服共用位姿归一化：接受原生 `FlangePose`、`Mapping`（含只读映射）及属性对象；字段为 `x/y/z/rx/ry/rz`，`r` 是 yaw 别名，同时提供时 `rz` 优先。阻塞运动要求完整位置和朝向；伺服只允许缺失朝向从一次实时读数补齐。完整目标的归一化不依赖回读。标定仍使用独立的法兰读写接口。

`api.servo_to_tip()` 要求映射中包含完整且非 `None` 的 XYZ；缺失字段会在回读和下发前明确报错。两种入口共用偏航别名解析。TIP 伺服在 `rz` 和 `r` 都缺失或为 `None` 时读取实时偏航。驱动按实际下发的姿态检查 TIP 地板和工作空间。

观测中的 TIP `pose` 与 `extra["flange_pose"]` 成对发布，来自同一次法兰采样。读取或 TIP 转换失败时，两者均为 `None` 并记录诊断日志；相机和关节观测独立采集。

笛卡尔运动当前始终使用 MOVE_P，不承诺直线轨迹。驱动的 `joint` 参数仅为兼容旧调用保留，已废弃且不影响运动模式。

## 安全边界

- `z_min_safe` 始终是 **TIP 目标点的 Z 下限**。有锚点时取 `anchor_z + z_safe_margin_mm`；否则取 `z_min_safe_mm`，与 home 的存储方式无关。它不是整个机械臂的碰撞安全平面，也不必等于对象顶面。工具朝上时，只要 TIP 满足下限及其他目标限制，法兰低于该数值本身不会导致拒绝。
- 驱动按**目标姿态**计算 TIP 并检查 Z 下限；倾斜工具不再被全长 L 的固定补偿误拒绝。
- 驱动检查指尖是否同时高于水平下限 `z_min_safe` 和可选桌面平面 `tip_floor_plane: [a, b, c]`（基座系，`z = a*x + b*y + c`）。桌面在机械臂坐标系中不水平时，可填触碰测得的平面加余量。`tool_tip_radius_mm = r` 将指尖建模为垂直于工具轴、半径为 r 的圆盘。相对于水平下限，工具偏离竖直 t 时 TIP 须抬高 `r*sin(t)`。相对于桌面平面，抬高量为 `(a, b, -1)` 在圆盘平面上的投影长度乘以 r，因此可能随工具偏航角变化，工具竖直时也可能需要抬高。驱动取两者要求的较高高度。驱动在下发前对每条笛卡尔命令检查该地板，`get_grasp_info_simple()` 按 `goto_xyzr` 的倾角和探测时采样的实时偏航角，在物体 XY 处钳位 `grasp_z` 和 `place_z`。使用任一高度时，请把结果中的 `tip_floor_yaw_deg` 传给 `goto_xyzr` 的 `r`。主动换偏航角，或省略 `r` 时实时偏航已经改变，都可能要求更高的 Z。驱动会拒绝低于目标偏航所需地板的命令。`place_z` 被抬高意味着手中物体会比计划更高处松开：此时结果带 `place_z_clamped_from_mm`（被地板抬高之前的高度），并记录一条警告。平面斜率 `hypot(a, b)` 不得超过 1（45°）。SafetyRail 仍只检查常数 `z_min_safe`；平面和指尖圆头只由驱动检查。
- 配置的 X/Y 边界同时约束 TIP 和 FLANGE；`z_max_mm` 约束 FLANGE。单侧 `None` 关闭该侧检查；两侧都配置时须满足 `min <= max`，反向边界在 CAN 连接前被拒绝。越界在 `EndPoseCtrl` 之前抛出 `SafetyViolationError`，错误码为 `SAFETY_REJECTED`（字面量 `"safety_rejected"`），不再静默钳位。伺服循环将报告 `stopped` 和该错误码。
- `flange_z_min_safe = z_min_safe + hypot(L, r)` 是在任意姿态下满足常数 TIP 下限的保守参考值：`hypot(L, r)` 是圆头指尖在任意倾角下低于法兰的最大距离（`r = 0` 时即全长 L）。`tip_floor_plane` 可能在局部把地板抬到它之上。它不是根据法兰或夹爪外形计算的避障高度。实际命令使用完整目标姿态，因此可接受比它低、仍满足 TIP 下限的法兰目标。
- 编码后的角度回绕到 (-180°, 180°]：固件对 -180.000° 报 `TARGET_POS_EXCEEDS_LIMIT` 且不动，尽管它与 +180° 是同一姿态；伺服循环跨越 ±180° 接缝时也会产生超出 ±180° 的角度。
- SDK 指令精度为 0.001 mm / 0.001°。先检查原始请求，再检查量化后的实际目标；贴近 TIP 下限时，Z 按量化后的姿态向安全侧取整。若取整导致越过上限或 XY 边界，拒绝发送，不移动其他轴补偿。
- 原始法兰伺服支持 `FlangePose`、`Mapping`（含只读映射）及属性对象。映射/属性对象必须提供完整 XYZ，只允许省略的姿态字段从实时位姿补齐；回读失败时拒绝执行。缺少 XYZ 或无法识别的对象直接报错，不再用当前位姿替代请求；完整目标不依赖回读。
- 标定文件加载、有效 home 配置及 TIP 下限推导和有限性校验发生在 CAN 预检查、SDK 构造和使能之前。锚点覆盖的配置回退值不参与校验；`home_use_init_pose=True` 时不解析被覆盖的 home 配置，但仍校验有效安全下限。依赖实时姿态的初始化在连接后完成。

这些是笛卡尔**目标点**检查；它们不验证 MOVE_P 的整段轨迹、工具整体碰撞或关节运动的扫掠体积。完整碰撞检测需要机器人和环境几何模型、IK 构型及实际执行轨迹的校验；当前 Piper 的 IK 和 MOVE_P 运动由固件处理，本适配器不提供这些保证。

## 可达性先验

固件对 IK 落在或超出关节限位的笛卡尔目标不执行，机械臂原地不动。把 `urdf_path` 设为 AgileX 不含夹爪的机械臂 URDF，即 [piper_ros](https://github.com/agilexrobotics/piper_ros) 中 `src/piper_description/urdf/` 下的 `piper_no_gripper_description.urdf`（本仓库不附带），并安装 pinocchio（`pip install -e ".[reach]"`）后，Env 提供模型和 `base_link`→`link6` 臂链，本体派生 `planning.reachability`。相对路径的 `urdf_path` 相对 YAML 所在目录解析。配置的路径下没有文件属于配置错误；未安装 pinocchio 时 Env 记录一条警告，不派生可达性。模型在首次使用时加载；加载失败、臂关节缺少位置限位或不是单一角度（`continuous` 关节）的 URDF 只报告一次，之后结果保持未知。该判据假设 URDF 对 SDK 读到的关节角做正运动学的结果就是固件的 EndPose。这对当前固件成立，其运动学带有 SDK 默认 `dh_is_offset=1` 所描述的 J2/J3 2° 偏置；需要 `dh_is_offset=0` 的旧固件与之相差这一偏置，判据的结论对它不成立。

`PiperApi.check_reachable(target)` 接受带 `position` 或 `center_mm` 的映射，或 xyz 点（mm）。它判断 TIP 位于该点、工具按 `rx=180, ry=30` 朝下时的情况。低于 TIP 地板的点按地板高度判断，即 `get_grasp_info_simple()` 钳位 `grasp_z` 和 `place_z` 所用的高度；`goto_xyzr` 本身拒绝低于地板的目标。规划器世界状态传入已感知位置的 `position`，即检测到的物体顶面。Piper 规划前的场景物体（`analyze_scene`）只有像素坐标，不参与判断。

- 仅当任何 yaw 都够不着该点时为 `False`：TIP 的 XY 或法兰的 Z 越过工作区框某个已配置的边（每条边都按命令同样的方式判断），或在任何 yaw 下法兰都在机械臂可达球之外（以第一个关节为球心、半径为 URDF 各相邻关节间距之和）。yaw 转动时，法兰以工具的水平伸出量为半径绕 TIP 转圈。
- 在实时 yaw（`goto_xyzr` 省略 yaw 时保持的值）下，驱动会下发该目标，且共享的 pinocchio 位姿 IK 从实时关节角、将 J1 转向目标方位后的实时关节角以及 8 个固定种子的随机构型迭代，找到距各 URDF 限位至少 3° 的关节角时为 `True`。
- 其余情况为 `None`（未知）：IK 不收敛（不能说明够不着）、只在实时 yaw 下被工作区框拒绝、缺少 URDF 或 pinocchio、未连接，或读不到位姿或关节角。结果未知时，规划器不给该位置标注可达性，也不把它当作够不着。

判据的关节限位取自 URDF。公开的 `piper_no_gripper_description.urdf` 中 joint1 的上限是 2.168 rad（124°），看起来是 2.618 rad（150°，即 SDK 的 J1 限位）的数字颠倒。用它时，加上判据 3° 的余量，需要 J1 超过约 121° 的目标永远得不到 `True`，只会是未知，不会是 `False`。若你的机械臂 J1 范围与 SDK 一致，可自行修正本地的 URDF 副本。

它不提供可达范围包络：`describe_reach()` 返回 `None`。该判据只是规划先验，不检查碰撞或固件实际走的路径。

## 升级时的数值变化

1. 旧 `get_pose()` 近似返回 `(flange_x, flange_y, flange_z-L)`；现在返回 `flange + R@[0,0,L]`。在 `rx=180, ry=30, yaw=0, L=95` 时，同一物理构型的读数相对旧版变化为 `(-47.5, 0, +12.7276)` mm；yaw=90 时变化为 `(0, -47.5, +12.7276)` mm。使用旧读数记录的目标需要按来源和姿态重新核对。
2. 旧 `get_home_pose()` 直接暴露驱动存储值，随配置混合了旧版 home 坐标与 FLANGE。现在统一返回实际 home 的 TIP，物理 home 目标保持原值。需要法兰坐标的脚本应改读 `env.home_pose`。
3. yaw=0 的 `goto_xyzr` 偏移方向保持原实现；非零 yaw 现在旋转工具的 XY 偏移。检查脚本是否额外添加过旧版补偿，避免重复补偿。已有手眼标定矩阵不应仅因 API 读数变化而手工平移。
4. 无锚点的原始 FLANGE 运动现在也检查工具尖端；以前通过的低位目标可能被拒绝。边缘目标以前会被驱动钳位，现在报错，需要重新选择同时满足 TIP/FLANGE 边界的目标。
5. `get_observation().pose`、WorldState、状态 CLI 和新 trace 中的位姿从 FLANGE 改为 TIP。在 `L=135.8、RPY=(180,30,0)` 时，相对旧观测变化为 `(-67.9, 0, -117.60625)` mm；这与上面新旧 `get_pose()` 的差值不同。旧 trace 不自动转换，分析历史数据时须区分版本；新观测的原始法兰值可从 `extra["flange_pose"]` 获取。
6. `move_direction()` 修复了传参类型导致的驱动崩溃，并统一返回 TIP 目标；它保留当前完整姿态，不采用 `goto_xyzr()` 的固定倾角。
7. `servo_to_tip()` 同时收到 `r` 和 `rz` 时，改为优先使用非 `None` 的 `rz`，与法兰位姿归一化一致；`rz=None` 时使用 `r`，两者都缺失或为 `None` 时才回读当前 yaw。旧脚本若携带相互冲突的两个值，实际偏航目标会变化；`rz=0` 是有效目标。若脚本构造的 TIP 字典携带 `rx/ry`，这两个值现在参与目标姿态与边界计算。需要原默认倾角时省略它们。
8. fast 跟踪的 `track_detect` 按回读格式生成偏航目标：Piper 使用 `rz`，仅回读 `r` 的接口继续使用 `r`。这样入场偏航会参与角度限速和到位判断，避免伺服合并位姿时 live `rz` 覆盖目标 `r`。

无锚点时，旧驱动实际把 `z_min_safe_mm` 直接用于法兰 Z；SafetyRail 原本按 TIP 检查。现在两层统一为 TIP 下限，这修复了原始法兰运动绕过工具高度检查的问题。没有自动换算旧配置：升级时应按实际安全平面核对该值，同时检查配置 home 或启动 home 的 TIP 高度。

例如 `z_min_safe_mm=50`、`L=135.8`、`RPY=(180,30,0)` 时，法兰 Z=100 对应 TIP Z≈−17.606 mm，必须拒绝；满足该 TIP 下限的法兰 Z 至少为约 167.60625 mm，按 SDK 精度向上取整为 167.607 mm，还需满足其他边界及可达条件。RecoveryRail 的自动 home 也经过相同检查；失败会被捕获、记录为 `home_ok=False`，不会绕过安全限制，也不保证恢复成功。不要仅为维持旧运动范围而自动降低 TIP 下限。

连接完成后，可先只读检查两个坐标表示：

```python
flange_home = session.env.home_pose
tip_home = session.api.get_home_pose()
print("FLANGE home:", flange_home.as_tuple())
print("TIP home:", tip_home)
obs = session.env.get_observation()
print("TIP observation:", obs.pose)
print("FLANGE observation:", obs.extra.get("flange_pose"))
```

## 标定轨迹与工作框

GUI 内置 Piper profile 默认使用 `trajectory.space: joint`。示教采集关节角，执行时走关节命令，不经过本页的笛卡尔 XY/Z 检查；因此默认关节标定路径不受笛卡尔钳位改为拒绝的影响。`z_min_safe_mm` 也不构成对关节轨迹桌面净空的验证。

改用或导入 Cartesian 轨迹时，执行器按轨迹档案的空间分派，驱动会拒绝框外法兰目标，异常会中止该次采集。若已确认标定需要更大的工作区，应显式调整 Piper 的 `x_min_mm/x_max_mm/y_min_mm/y_max_mm` 及所需高度限制；SO-101 的 `workspace_bounds: null` 不是 Piper 的配置字段。旧版静默钳位并不保证回到示教位置。

## 真机验收记录

本次自动测试使用假 CAN，覆盖独立数值预期、命令量化、越界拒绝和伺服错误传播，不能证明物理工具轴或固件姿态解释正确。验收时应记录 SDK/固件版本、工具长度和局部轴方向；在确认可达且具有足够净空的区域，分步验证 yaw=0、正负 yaw（包括可达的 ±90°）下的工具位置。位置证据应来自独立测量或已验收的相机标定，不能仅依赖命令回显与 `get_pose()` 相等。仓库中的初始手眼参数及仅覆盖 yaw=0 的触碰记录不构成 yaw 扫描验收。

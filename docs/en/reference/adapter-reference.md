# Robot Adapter Reference

> Category: Reference. This page is the stable contract, parameters, and implementation locations for an adapter. The [Chinese source](../../zh/reference/adapter-reference.md) is authoritative.

For your first adapter read [Build Your First Robot Adapter](../tutorial/02-build-first-adapter.md); for bringing a vendor SDK and real hardware in from a Mock, read [Port a Robot Hardware Adapter](../how-to/port-hardware-adapter.md). This page is not a sequential procedure.

## 1. Adapter files

```text
jiuwensymbiosis/adapters/<name>/
├── __init__.py
├── config.py
├── lowlevel.py
├── env.py
├── api.py
├── session.py
└── config_template.yaml

# Optional hand-eye calibration wrapper (copy template calibration.py here)
jiuwensymbiosis/calibration/adapters/<name>.py
```

| File | Stable responsibility | Must not contain |
|---|---|---|
| `__init__.py` | Export the renamed Session builder as the adapter package entry point | Hardware or business implementations |
| `config.py` | Config dataclass, `from_dict()`, `from_yaml()` | Hardware connection and task text |
| `lowlevel.py` | Vendor SDK, CAN, serial, socket, camera and actuator I/O | Agent, Rail, `@implements` |
| `env.py` | Capabilities, lifecycle, observation, safety properties, driver wrapping | Prompts and vendor workflow orchestration |
| `api.py` | `@implements(SPEC)` bindings, body geometry, camera/calibration/detector hooks | Duplicated detection/correction pipelines |
| `session.py` | Config/Env/Api, HTTP clients, optional local processes and extra-object wiring | Large business implementations |
| `config_template.yaml` | Deployable starting point with annotated fields | User tasks and secrets |
| `calibration.py` (optional) | Hand-eye wrapper exposing `CALIBRATION_ADAPTER_SPEC` | Calibration solving/quality logic (owned by the calibration subsystem) |

Template lives in `templates/xxx_adapter/`.

## 2. Action vocabulary, capabilities, and tools

The `ActionSpec` contract class is defined in `api/decorators.py`, while shared vocabulary instances live in `jiuwensymbiosis/api/actions.py`; the capability vocabulary is `jiuwensymbiosis.env.base.KNOWN_CAPABILITIES`. Each `ActionSpec` declares: name, description, capability gate, parameter names, result shape, pre-conditions and effects (including `opens_access`/`closes_access`), location freshness, and whether it is visible to the planner.

| Capability | Actions (`ActionSpec`) |
|---|---|
| `motion.cartesian` | `goto_xyzr`, `goto_pose`, `move_direction`, `get_pose`, `get_home_pose` |
| `motion.joint` | `move_joint`, `move_named_joint`, `get_joint_positions` |
| `motion.tool_pose` | `move_tool_poses` |
| `motion.servo` | (no standalone public action; fast-path `track_detect`/`track_grasp` ops drive `api.servo_to_tip`/`env.servo_to_flange`) |
| `motion.base` | `navigate_relative`, `rotate_base`, `drive_arc` |
| `motion.base_servo` | (continuous base-drive primitive) |
| `motion.lift` | `set_lift_pose`, `lift_to_clearance` |
| `motion.waist` | `turn_waist` |
| `motion.goal` | `approach_for_grasp`, `approach_for_place`, `approach_target`, `navigate_to_pose`, `navigate_to_entity` |
| `motion.dual_arm` | `dual_arm_grasp`, `dual_arm_place` |
| `grasp.parallel` | `open_gripper`, `close_gripper` |
| `grasp.suction` | `activate_suction`, `deactivate_suction` |
| `manipulation.access` | `open_access`, `close_access` |
| `grasp.paddle` | (implemented via `dual_arm_grasp`) |
| `vision.camera` | `get_image`, `pixel_to_base_xyz` |
| `vision.detection` | `get_grasp_info_simple`, `locate_for_grasp`, `locate_for_place`, `analyze_scene`, `locate_target` |
| `vision.search` | `search_target` |
| `simulation.truth` | `sim_list_entities`, `sim_get_robot_state`, `sim_get_entity_state` |

Declaring `manipulation.access` declares that the body has a real open/close mechanism (a door, drawer, or lid) and must override the generic default. `defaults.open_access` / `defaults.close_access` fail closed (`ok=False`, `reason="no mechanism"`) and open nothing. They are not one-line success forwarders. The in-memory latch used by tests lives on the mock, not in `api/defaults.py`.

New RGB-D/goal/simulation contracts do not automatically bind existing adapters.
See [target approach binding prerequisites](robot-api.md#rgb-d-target-location-and-approach).

The Env manually declares hardware capabilities; the Api **derives** its own from the specs of the actions it implements (plus declared marker-capability class attributes); the effective tool set is their intersection. An Env may declare marker capabilities with no corresponding action; an Api capability absent from the Env never becomes a tool. `MockSuctionEnv` is a **tests-only** suction body (in `tests/mocks/`): it keeps the same five capability axes as `MockArmEnv`, but among `grasp.*` it declares only `grasp.suction` (not `grasp.parallel`). Pair it with `MockSuctionApi` / `make_suction_session`; it is not exported from the installed package and `--mock` still builds `MockArmEnv`. Piper, SO-101, and Cruzr still do not implement suction. The Tutorial SCARA-with-suction example remains educational.

`adapters/_common/capability_spec.py` provides capability→action and capability→driver-member maps (`CAPABILITY_ACTIONS`, `CAPABILITY_DRIVER_MEMBERS`), shared by the validator and generator, mirroring `api/defaults.py` and `env/protocol.py`.

## 3. Driver Protocol contract

Protocols are defined in `jiuwensymbiosis/env/protocol.py`, **sliced by capability** — one protocol per capability. A mobile dual-arm body has no flange pose; a bench arm has no wheels; a single god-protocol would force one of them into `NotImplementedError` stubs. `RobotDriver` therefore holds only what every driver has (`close()`), and each capability adds its own sibling protocol. Drivers use structural typing (`typing.Protocol`), not a base class.

| Protocol | Capability | Required members |
|---|---|---|
| `RobotDriver` | Every driver | `close()` (idempotent) |
| `CartesianDriver` | `motion.cartesian` | `home_pose`, `z_min_safe`, `flange_z_min_safe`, `tool_offset_mm`, `home()`, `get_pose()`, `move_to_pose_blocking(pose, ...)` |
| `JointDriver` | `motion.joint` (indexed, whole vector) | `get_angles()`, `move_joint_blocking(q, timeout_s=...)` |
| `NamedJointDriver` | `motion.joint` (named, partial command) | `get_joint_positions()`, `move_joints_blocking(targets, timeout_s=...)` |
| `ServoDriver` | `motion.servo` | `servo_to_pose(pose)` (non-blocking) |
| `BaseDriver` | `motion.base`/`motion.goal` | `navigate_relative(dx_m, dy_m=0, dyaw_rad=0)`, `navigate_arc(radius_m, dyaw_rad)` |
| `MeasuredBaseDriver` (optional) | RGB-D target approach extension | `navigate_relative(...) -> MeasuredBaseMotionResult`, including measured stopping for zero-distance requests |
| `ContinuousBaseDriver` | `motion.base_servo` | `start_base_drive()`, `base_drive_running(handle)`, `steer_base_drive(handle, bearing_rad)`, `hold_base_drive(handle)`, `stop_base_drive(handle)` |
| `LifterDriver` | `motion.lift` | `set_lifter(q_lifter)` |
| `WaistDriver` | `motion.waist` | `turn_waist(delta_rad)` |
| `DualArmDriver` | `motion.dual_arm` | `home()` (both arms home; the coordination itself is shared, taking a body hook) |
| `CameraDriver` | `vision.camera` | `intrinsics`, `grab_frames()` |
| `SuctionDriver` | `grasp.suction` | `suction_state`, `suction_di_last`, `set_suction(on)` |
| `GripperDriver` | `grasp.parallel` | `set_gripper(on)`, `gripper_state` |
| `VisionDriver` | eye-in-hand `vision.detection` | `tf_flange_cam`, `calibration` |
| `HandGuidingDriver` (optional) | Manual pose teaching | `hand_guiding(*, include_end_effector=False)` context manager; synchronize targets before restoring torque, raising `HandGuidingRecoveryError` on recovery failure |

Key semantics:

- Check hand-guiding support with `isinstance(env.low_level, HandGuidingDriver)`. Keep `include_end_effector=False` when teaching with a clamped calibration board so only the arm loses torque. **Setting it to `True` also releases the end effector on drivers that support release. Anything it holds will drop.**
- `ManualGuidance` and `GuidanceHold` are optional calibration ports in `calibration/domain/ports.py`. For manual teaching or holding a pose during a pause, implement the corresponding port in the wrapper at `jiuwensymbiosis/calibration/adapters/<name>.py` by delegating to the driver. Keep these interfaces off the Env.
- For `navigate_relative` and `navigate_arc`, `dispatched=True` confirms a nonzero motion command was sent, `False` confirms none was sent (for example, launch failed), and `None` means dispatch is unknown. This is independent of operation success (`ok`) and measured stopping (`settled`). Only `True` supplies dispatch evidence for automatic recovery.
- The bundled Cruzr wheel worker must return boolean `ok` and `dispatched`. For missing or mistyped fields, the adapter returns `ok=False` and `reason="wheel_bad_output"`. It preserves `skip_recovery`, `recovery_managed` and any valid dispatch flag, using `None` for unknown dispatch. The generic `ResidentWorker.request_json()` reports only `ok` and `reason` for unreadable replies. Cruzr adds the dispatch state. Legacy drivers using `MeasuredBaseMotionResult` may omit the flag.
- Cruzr can fall back to a one-shot worker only before attempting to write a request to the resident wheel worker. An unreadable reply or a lost reply followed by a confirmed stop returns `wheel_bad_output` and `dispatched=None`. An unconfirmed stop raises `RuntimeError` on the current request and `HardwareCleanupError` on later motion requests and `close()`.
- A one-shot launch failure returns `wheel_worker_error` and `dispatched=False`, allowing a later call. After launch, communication failure, timeout, nonzero exit or a final line that lacks a valid JSON object raises `HardwareCleanupError` and blocks later motion.
- `stop_base_drive(handle)` is idempotent and returns boolean `ok` and `dispatched` on success and failure. The flag covers the entire drive for that handle and excludes hold and stop commands. Approach logs a warning and uses `None` for a missing or non-boolean flag. Across steps, one confirmed dispatch yields `True`. Only confirmed negatives throughout yield `False`. All other combinations yield `None`.
- An empty stop result fails with `drive_failed`. Cruzr's `--forward` and `--spin` return `ok=False` on timeout. Continuous forward approach treats `drive_timeout` and `sigterm` as failures and preserves the reason.
- `get_pose()`/`home_pose` return the vendor Pose — `(x,y,z,r)` for SCARA or `(x,y,z,rx,ry,rz)` for six-axis;
- For bodies that omit both `rx` and `ry`, `defaults.goto_xyzr` accepts a complete, finite XYZ sample and uses a fixed tilt of `(180°, 0°)` for `preserve`. If the caller omits yaw, the action keeps `rz` or `r` and uses `0°` for XYZ-only bodies. Empty samples, invalid readings and a single tilt axis under `preserve` cause a refusal before dispatch.
- `move_to_pose_blocking()` takes a FLANGE target and must block until completion or failure; TIP↔FLANGE conversion belongs to the Api layer (`goto_xyzr`);
- `move_joint_blocking()` units are the adapter's convention but must match `joint_limits`;
- `servo_to_pose()` is non-blocking; explicit `False` means the controller did not advance this tick, `True` or legacy `None` means accepted;
- base verbs use **metres** (detections are millimetres) and return `{ok, reason, ...}`;
- `grab_frames()` returns aligned `(rgb_uint8, depth_m_float32)` or `None`;
- `close()` must be idempotent.
- The safety rail raises `SafetyViolationError` for out-of-bounds targets. API parameter checks use the `ValueError` subclass `PreDispatchRefusal`, which defaults to the same error code, `"safety_rejected"`.
- If a required starting sample is missing or invalid before dispatch, import `PreDispatchRefusal` and the relevant constant from `jiuwensymbiosis.errors`. Use `JOINT_FEEDBACK_UNAVAILABLE` (`joint_feedback_unavailable`) for joint readings and `POSE_FEEDBACK_UNAVAILABLE` (`pose_feedback_unavailable`) for Cartesian position or orientation. The workbench suggests checking the corresponding readings. RecoveryRail skips release and homing for this unsent command.
- Raise `PreDispatchRefusal(message, code=JOINT_FEEDBACK_UNAVAILABLE)` directly or use the same module's `pre_dispatch_feedback(message, code=...)` context manager around the initial read and decoding only. Keep target validation, dispatch and settling checks outside that scope.
- Treat lost feedback or failure to reach a target after dispatch as a runtime failure. If the exception inherits a recovery opt-out, explicitly set `skip_recovery=False` to keep recovery enabled.
- For fastagent tracking, `SafetyViolationError` and `PreDispatchRefusal` set both `skip_recovery=True` and `pre_dispatch_only=True`. Use the same flags for a custom refusal of the current command. To hold position for the entire attempt, set `skip_recovery=True` alone. If the exception inherits a pre-dispatch marker, explicitly set `pre_dispatch_only=False` to override it.

The named `VisionDriver` Protocol currently covers only eye-in-hand calibration. Eye-to-hand adapters such as SO-101 expose `tf_base_cam` and `calibration` through body-specific structured interfaces and declare the `vision.eye_to_hand` marker; there is no standalone named eye-to-hand Protocol yet.

A multi-capability driver may define a composite Protocol to tighten `low_level`'s type; `PiperFullDriver` is `CartesianDriver + JointDriver + CameraDriver + GripperDriver + VisionDriver`.

## 4. BaseRobotEnv contract

Abstract methods on `BaseRobotEnv`:

| Method | Semantics |
|---|---|
| `connect()` | Open the hardware connection; must be idempotent |
| `disconnect()` | Release hardware; safe to call in any state |
| `get_observation()` | Best-effort snapshot; transient sensor gaps must not fail the whole call |
| `home()` | Return the body to its safe posture; `home` is the one unconditional action, so a Cartesian default is not allowed — it is abstract |

`RobotObservation` fields:

| Field | Type | Convention |
|---|---|---|
| `pose` | `Optional[dict]` | SCARA commonly `x,y,z,r`; six-axis `x,y,z,rx,ry,rz` |
| `joints` | `Optional[list[float]]` | Units per robot |
| `rgb` | `Optional[np.ndarray]` | H×W×3 `uint8` |
| `depth` | `Optional[np.ndarray]` | H×W `float32` metres, aligned to RGB |
| `extra` | `dict` | Lightweight gripper/force/status flags |

Env properties:

| Property | Default | Consumer |
|---|---|---|
| `low_level` | `None` | Env default verbs and controlled vision access |
| `z_min_safe` | `None` | SafetyRail TIP Z floor |
| `workspace_bounds` | `None` | SafetyRail, `(xmin,ymin,xmax,ymax)` |
| `joint_limits` | `None` | SafetyRail, matched by joint name; joints absent from the mapping are not range-checked |
| `joint_names` | `joint_limits` key order | Complete order for an indexed driver. Use unique, nonempty names in the driver's read and write order. A partial limit map requires an explicit, complete `joint_names` list |
| `home_pose` | `None` | Api `get_home_pose()` |
| `tool_offset_mm` | `0.0` | TIP↔FLANGE geometry; non-numeric or non-finite values are refused |
| `joint_units` | `None` | `move_joint`/observed joint unit (`"deg"`/`"rad"`; unstated means unknown) |
| `default_orientation_policy` | `None` | Default tilt `goto_xyzr` applies when omitted |
| `base_step_limits` | `None` | SafetyRail, `(max_abs_translation_m, max_abs_turn_rad)` per base command |
| `lift_limits` | `None` | SafetyRail, `set_lifter` soft limits |
| `waist_step_limit_rad` | `None` | SafetyRail, `turn_waist` per-command cap |
| `holding_payload` | Not provided | World state and recovery. On failure of a `motion` action with confirmed payload, RecoveryRail retains the grip and attempts home (preferring `recovery_home`). |
| `cameras` | `(None,)` | Perceivable cameras (best-first); `grab_calibrated_frame(camera)` |
| `urdf_path`/`arm_chains`/`arm_joints` | `None` | Derive `planning.reachability`; joints each arm actuates |

For the SafetyRail envelope properties in the table above, `None` means the check is off; a non-`None` but malformed or non-finite value is refused (fail-closed), not degraded to a skip.

Default delegations:

| Env verb | Driver target |
|---|---|
| `get_flange_pose()` | `driver.get_pose()` |
| `move_to_flange(pose)` | `driver.move_to_pose_blocking(pose)` |
| `move_joint(targets)` | Named drivers receive `move_joints_blocking(targets)`. Indexed drivers receive `move_joint_blocking(q)` in `joint_names` order. |
| `set_end_effector(True/False)` | `set_gripper()` or `set_suction()` by capability |
| `grab_rgb()` | default `get_observation().rgb` |

Pass `move_joint(targets)` a nonempty map of joint names to absolute positions. Each position and `move_named_joint`’s `position_rad` must be a real number representable as a finite float. The framework rejects booleans, numeric strings, `null`, `NaN`, infinities and overflowing values before dispatch. Update callers that pass `"0.2"` to pass `0.2`.

For an indexed driver, the Env can skip readback when `joint_names` explicitly declares the complete order and the targets cover every joint. Partial targets require a complete, finite, one-dimensional vector from `get_angles()` to hold omitted joints. Legacy adapters that rely on `joint_limits` key order must read back the vector to check its length even when the command covers all limit keys. An unreadable or wrong-length vector or an unknown name prevents dispatch.

Cruzr's `move_joints_blocking` permits open-loop motion only for known joints when the current connection has never received a state frame. A result with `open_loop=True` gives no evidence of arrival. Once feedback has been received, every target joint needs a valid starting position. An empty frame, duplicate names or mismatched name and position counts prevent starting a move. Arrival requires a new frame after the ramp. Missing, invalid or out-of-tolerance final readings raise errors.

**Piper configuration migration**　You can omit `joint_limits`, use `null` or an empty map, or list only joints that have limits. Legacy keys `J1` through `J6` normalize to `j1` through `j6`. Remove duplicate case aliases and correct unknown names. Each pair needs finite bounds with lower ≤ upper. Invalid entries that older versions skipped now fail configuration loading.

`reset()` and software `emergency_stop()` default to no-ops. Physical E-stop always belongs to the hardware safety system.

### Motion feedback and known-map navigation

Drivers distinguish command publication, arrival and a measured stop. Cruzr keeps the open-loop publication acknowledgement. Check `reached` for arrival. Without joint feedback, `open_loop=True` and `reached=False` even when `ok=True`. Use `parse_chain_xml(xml, root_link, leaf_link).limits()` for declared joint ranges in URDF text. The file-based `parse_chain` remains available. A missing joint name, type, parent link or child link raises `ValueError`.

Install `pip install -e ".[navigation]"` on the host to read map images. This example fingerprints local files and prepares speed settings without starting ROS or issuing motion. Set `run_dir` to a directory containing `map/map.yaml` and its referenced grayscale image.

```python
from jiuwensymbiosis.motion.exploration.options import SPEEDS
from jiuwensymbiosis.motion.navigation.map_binding import MapBinding

binding = MapBinding.from_run_dir(run_dir, scene_id="room")
parameters = SPEEDS["standard"].navigation(rate="1x")
```

Save the following defaults as `nav2.yaml` next to the map directory, adjusting the scene and survey identifiers. The builder resolves the YAML relative to the session file and requires the image to stay inside the map directory. It builds a disconnected session. A trinary pixel of 205 is free at `free_thresh: 0.25` and unknown at 0.196, following Nav2 Jazzy's inclusive thresholds.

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

Install ROS 2 Jazzy, Nav2, TF2, NumPy, PyYAML and Pillow for the worker interpreter. Start the external map server and navigation stack separately. Use `use_sim_time: false` for system time. The worker selects Fast DDS when installing its profile. Odometry, AMCL and camera subscriptions default to best-effort, volatile delivery. Set `camera_info_qos: latched` for a reliable transient-local CameraInfo publisher. Check the topic and publisher QoS if the worker reports missing samples.

Connect the session explicitly. StepAgent records the map and localization epoch before the first model call of each turn without starting a disconnected environment. If localization is unavailable, conversation can continue and navigation returns `missing_navigation_plan`. Relocalization during a turn invalidates its goals. The next turn prepares a new plan. Passive observations cannot authorize a failed turn.

FastAgent calls `prepare_navigation(snapshot=world)` with the planning `WorldState`. Missing localization data produces `missing_planning_localization`. If the drift probe fails, the action still requires a fresh localization check. FastAgent can replan within its budget when the epoch changes. Only a validated, nonempty replacement plan can use a new epoch. Stale goals remain blocked if replanning fails or the budget runs out.

For direct API calls, run `session.api.prepare_navigation()` before planning. The first valid observation also registers a guard. Later passive observations leave it unchanged. The three-argument `session.api.navigate_to_pose(x_m, y_m, yaw_rad)` rejects missing or stale guards. After relocalization, prepare and plan again. For explicit plans, pass `expected_map_binding` and `expected_localization_epoch` to `session.api.navigate_with_plan_guard`. Call `session.disconnect()` in a `finally` block and propagate cleanup errors. A closed environment requires an explicit reconnect.

Success requires a successful goal, a final pose and a continuous stationary odometry window. Cancellation stops subsequent automatic recovery. Motion failure with a confirmed payload skips release. On `stop_confirmation="unknown"`, stop issuing motion. Resume only after an explicit `cancel_navigation()` returns fresh measured stop evidence. Cancellation leaves an emergency stop latched.

## 5. Api, `@implements`, and override rules

The Api subclasses `BaseRobotApi` and binds each action with `@implements(SPEC)`. Built-in default behavior lives in `api/defaults`, covering common motion, joints, grasp, image, and visual procedures.

| Situation | Handling |
|---|---|
| Behaviour matches common semantics | `@implements(SPEC)` then `return defaults.<action>(self, ...)` one-line forward |
| TIP/FLANGE, pose, or field-name difference | Override the method body |
| Body-specific semantics needed | Still `@implements(SPEC)`; the contract comes from the spec, the implementation only says "how" |
| A capability outside the vocabulary | Complete the capability-extension contract first, then add the action (`ActionSpec` in `api/actions.py` + `@implements` on the Api) |

`BaseRobotApi.flange_to_tip(flange)` is the tip-conversion contract: its input is the flange target SafetyRail or `direction_target` resolved, and it must return a mapping with numeric `x`, `y` and `z`. The base default rotates `env.tool_offset_mm` along the flange's local +Z into the base frame (the same `tip_offset_in_base` math Piper uses). For a hanging tool (rx=180, ry=0) this is still numerically `z - tool_offset_mm`. The default Euler convention is extrinsic xyz (`R = Rz@Ry@Rx`, SciPy `Rotation.from_euler("xyz", …, degrees=True)`); missing `rx`/`ry` default to 180/0. A body whose tool axis or Euler convention differs must override it. SafetyRail still refuses `move_direction` when a tool offset is set and no callable `flange_to_tip` is available at all (for example a test double that is not a `BaseRobotApi`). The rail-approved target is handed to the action only through `defaults.move_direction` (or an explicit `resolved_target=`). An override of `move_direction` that does not consume that target does not get this guarantee.

When `watch_tools` is given to `SafetyRail`, it replaces the derived watch set entirely; an empty set watches nothing. Leaving `move_direction` out disables its rail-side absolute envelope check; the action still runs and resolves its own target.

`@implements` attaches a `ToolMeta` (spec + `input_params`, the call schema derived from this body's signature); a signature that cannot accept a parameter the spec promises raises `ContractViolation` at import time. Bring-up, calibration and debug views are **not** actions: leave them undecorated and drive them from `scripts/`.

A visual adapter explicitly binds `pixel_to_base_xyz(u, v, depth_m)` with `@implements(PIXEL_TO_BASE_XYZ)`: eye-in-hand bodies may forward to `perception/vision.default_pixel_to_base_xyz` with a `pose_to_tf` callback (combining live `T_base_flange @ T_flange_cam` and applying calibration XY correction), while eye-to-hand bodies implement it with `T_base_cam`. `locate_for_grasp`/`locate_for_place`/`analyze_scene` are shared by `perception/scene3d` and consume a calibrated `CameraFrame` plus detector hook directly; `search_target`/`approach_for_grasp`/`approach_for_place` are shared by `motion/approach`. An adapter supplies camera/calibration/detector hooks and overrides only body-specific geometry.

### Grasp evidence

A successful `close_gripper` / `activate_suction` command is **not** the same as holding: fastagent establishes `payload.held` only from measured evidence, and unknown confirmation fails closed. Evidence is aggregated with contradiction winning:

1. Explicit evidence fields in the result dict: `grasp_confirmed`, `holding_payload`, `contact` (`contact` counts in both directions — `False` means it closed on empty space, `True` that it stopped on something; see `contracts.CloseEffectorResult`).
2. The optional Api hook `is_grasp_confirmed(result) -> bool` (so101-style: the driver's conservative contact judgement).

Piper's `close_gripper` reports the first kind. The firmware has no speed setting, so the close is a ramp of width commands, open-loop by the clock: from the command in force (the width last sent; connecting sends 0) down to 0 at `gripper_close_speed_mm_s`, each at `gripper_effort`, the last exactly 0. The command never widens, so closing again on something already held never loosens it, and feedback changes no command: the ramp does not wait for the fingers, and after a host stall it makes one larger step, to where the clock has got. The hold force is what the firmware applies at 0 within the effort limit `gripper_effort`, so a soft object is pressed in until it bears that force. A close that takes over an open still under way starts from that open's width, not from the lagging measured opening. Right after connecting the command in force is the enable command's 0, so a close sent before any open commands 0 at once, as a single command would. Gripper feedback frames are told apart by their SDK time stamp but timed by when this host reads them, so a clock offset between the CAN stamps and this host can neither freeze nor age a frame; a frame counts as fresh for 0.5 s after it arrives. Once the command is 0 the close ends at the first fresh reading that shows the fingers still over 0.15 s, or at a deadline fixed when it starts, the ramp's own duration plus `gripper_settle_s` (from 70 mm at the defaults 1.75 s + 0.8 s), which nothing extends. The verdict comes from that still reading, and its opening and effort must agree: `contact` is `True` when the fingers stand more than 2 mm apart and the size of the effort reading (the SDK's value is signed) is at least half of the effort the fingers can show, and `False` when they stand closed within 2 mm (on nothing they stop at 0-0.9 mm) and press with less; the result then adds `width_mm`. The effort the fingers can show is `gripper_effort`, but at most 2000: the reading stops rising near 2.08 N·m whatever the limit (bench: 2058-2086 at limits 3000 and 5000), so above about 2000 the hold does not get stronger and contact is judged against that ceiling. Anything else is unknown: the command ran, so the result keeps `ok: true`, but `width_mm` and `holding_payload` are `null`, `reason` says that what is held is unknown and `contact` is left out, so the grasp counts as unconfirmed. The fast runner then fails the step with `error_code` `grasp_unconfirmed`, also when it is the close of a grasp retry, which ends the retries: only a close that found nothing is retried, and the step fails with `grasp_not_confirmed` once every close found nothing. The workbench then tells the operator to check the gripper's feedback channel and where the object likely is: with failure recovery enabled (the default) the runner opens the gripper before homing, so the object is usually released near the grasp position; with it disabled the object may still be clamped. Unknown are: fingers standing apart without pressing (stalled in mid-air, commands lost on the CAN bus), fingers pressing while closed, no effort reading, or no still reading by the deadline (no feedback, stale feedback, fingers slower than the ramp, an object that keeps giving way). The still reading needs two fresh frames at least 0.15 s apart within `gripper_settle_s` after the last command, about two feedback periods: at the 0.3 s minimum that takes feedback of about 10 Hz or more (4 Hz needs 0.5 s, 2 Hz 0.8 s), and feedback too slow for the setting leaves every close unknown. The rule has two blind spots: fingers stalled apart pressing at the limit on something that is not between them (a jammed finger, a finger on the table) read as a grasp; and at a very small `gripper_effort` the effort reading of fingers at rest on nothing may already reach the pressing share (not yet measured on the bench). Without any feedback the close still ends with the command at 0 within the effort limit. A close that another gripper command takes over returns `ok: false` with `state: "unknown"` and `holding_payload: null`, like such an open. Any other gripper command ends a close another thread is running, and so does closing the driver. A gripper command uses the token of the task that started it, including a token passed to `run_robot_task(cancel_token=...)` on an already connected session. A close or open started under a cancelled token sends nothing and returns the same result as a superseded command. An in-flight command checks that same token at its next poll, even if the task has already returned. The shared recovery path also binds the session token around release and home calls, including in workbench chat. A host calling adapters directly can bind its token with `session.task_scope` or `bind_cancel_token`. A release refused this way is not reported as released: `env.set_end_effector(False)`, RecoveryRail's fallback, raises when another gripper command or a cancelled run refused its open. The gripper settings must be numbers (not booleans, strings or `None`): `gripper_settle_s` at least 0.3 s, the shortest wait that can judge a close; `gripper_close_speed_mm_s` from 10 to 100; `gripper_effort` a whole number from 1 to 5000, the SDK's range (above about 2000 the hold gets no stronger, see above); `gripper_open_mm` greater than 0 and within the gripper's stroke: an open to a width the fingers cannot reach never reports `settled`, so the hand never becomes known empty. Neither `gripper_open_mm` nor `gripper_settle_s` has an upper bound, as the SDK documents none. The effort a width command carries (the driver's `set_gripper_width(width, effort=...)`) holds for that command only: a later close sends `gripper_effort`. Whether the hand is known empty is the driver's: every gripper command it sends, from whichever caller (the Api, `env.set_gripper_width`, the driver itself, connect's enable command), makes it unknown, and only a close's verdict (held or empty) or a width command that settled establishes it again: the full open, to `gripper_open_mm` itself, leaves the hand empty, and so does a width that does not narrow the command in force while the hand was already known empty. From held or unknown, any other width that settles leaves the hand unknown: a held object stops the fingers where they stand, and a width within 1 mm of that settles there with the object still clamped. A narrower width can, and so can an open raised above `gripper_open_mm` to fingers that already stand wider (see below), which settles without moving them. A reconnect therefore starts unknown. Only a driver-level width command wider than `gripper_open_mm` (code mode, a script) gets the fingers wider than it: the Api and `PiperEnv` never open them past it. An open is raised the same way when the measured opening or the command in force lies slightly above `gripper_open_mm` (a reading offset, or a `gripper_open_mm` finer than the micrometre a command is rounded to). From held or unknown, the Api's opens and RecoveryRail's fallback then leave the hand unknown until the next close. The shipped `piper.yaml` (90 mm, wider than any reading the fingers reach on the bench, 89.1-89.7 mm) gets into neither case. The first case also leaves a gap: fingers standing wider can close on a soft object and squeeze it below `gripper_open_mm`, so the full open is sent to `gripper_open_mm` itself, and if the object springs back less than 1 mm past it, that open settles and the hand is taken to be empty (`holding_payload: false`) while the fingers still press on the object. `open_gripper(width_mm)` honours the width only while the hand is known empty and the measured opening is known, and only a finite width above 2 mm; the measured opening and the command in force are lower bounds, so the fingers never close. While something is held, or that is unknown, it opens fully: how far the close pressed the object in, and so how far it springs back, is not measured. An open never narrows fingers that already stand wider than `gripper_open_mm`, also when it comes through `env.set_end_effector(False)`, RecoveryRail's fallback; without a measured opening, the command in force tells how wide they may stand. Such an open is sent to where the fingers stand, so it releases nothing they hold: the hand stays known empty if it was, and is otherwise unknown. An open has settled once a fresh reading from after its command shows the fingers within 1 mm of its width, and then returns `settled: true`, with `holding_payload: false` when the hand is known empty after it and `null` when it is not. One that has not within `gripper_settle_s` (the fingers stopped short of it, or no feedback) returns `settled: false` with `holding_payload: null`, so neither the Api nor the execution memory takes the hand to be empty; one that another gripper command takes over before it settles returns `ok: false` and leaves what is held unknown too.

`env.holding_payload` exposes the driver's measured verdict to the world state and recovery. The legacy `gripper_state` field records the last commanded open/closed state.

A body whose end effector has no measured channel declares `trust_command_grasp = True` on its Api class: a successful command is then accepted as evidence (logged as a warning at runtime, so the acceptance is auditable). This is an **explicit downgrade declaration** — the fail-closed default is unchanged; remove it and provide measured evidence once the driver gains a feedback channel. `env.holding_payload` can be stale. Use feedback from this grasp. Explicit negative evidence overrides command trust, and `holding_payload: null` in the result means unknown.

## 6. Config and Session builder

Declare source-relative mapping keys in Config `path_fields: ClassVar[tuple[str, ...]]` (omit for pathless configs). `from_yaml` uses `adapters._common.config.load_yaml_config`, sharing `parse_config` with Runtime and smoke. Flat and legacy nested layouts use the same rules; missing targets never revert to the working directory.

A Config provides at least `from_dict(data)` and `from_yaml(path)`. Common fields by capability:

| Group | Common fields |
|---|---|
| Basic & connection | `name`, CAN/serial/network address, speed, timeout |
| Kinematics | Home pose, `tool_offset_mm`, orientation convention |
| Safety | `z_min_safe_mm`, XY bounds, `joint_limits` |
| End effector | travel, force, suction I/O |
| Camera | serial, resolution, FPS, intrinsics/calibration path |
| Detection | `detector.mode`; remote `endpoint`; local model, device and thresholds |
| Grasp/place geometry | `z_correction_mm`, `grasp_z_offset_mm`, `place_z_offset_mm` |

`make_builder()` signature:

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

| Parameter | Role |
|---|---|
| `cfg_cls` | Config class with `from_yaml`/`from_dict` |
| `config_factory` | Optional loader replacing cfg_cls loading methods; exposed as builder `.config_factory` |
| `resource_keys` | Effective cfg → device resource keys; exposed as `.resource_keys(cfg)` for Runtime/official admission |
| `env_cls` | Env class built from `cfg` |
| `api_cls` | Api class built from `env` and optional kwargs |
| `api_kwargs_from_cfg` | `list[str]` declarative mapping or compatible `cfg -> dict` callback |
| `sidecar_builders` | Each receives cfg, returns a context manager, zero-arg factory, or `None` |
| `managed_detector` | Defaults to `False`; set `True` for a visual adapter so Session creates, injects and closes `detector_client` |
| `decorate` | Final Session decoration; normally unused |

Declarative field mapping:

| Form | Result |
|---|---|
| `"z_correction_mm"` | `cfg.z_correction_mm` to the same-named Api param |
| `"camera_calib_path:calibration_path"` | Rename a configuration field; the target must match an Api constructor parameter |

The returned Builder supports `build(cfg)`, `.from_yaml(path)`, and `.from_dict(data)`.
Config uses `DetectorConfig` for its `detector` field and passes the full runtime
mapping to `parse_detector_config(data)`; the default mode is `disabled`.
With `managed_detector=True`, the Api constructor must accept the `detector_client`
keyword argument and reuse that callable. Passing only a URL is a legacy compatibility path.

GroundingDINO/SAM2 provides an HTTP inference service.
`make_detector_sidecar(cfg_attr="detector")` starts an owned local subprocess (sidecar)
only for `detector.mode: local`, and Session stops it on exit. `remote` connects through
`detector.endpoint` to an externally managed HTTP service, including one on `localhost`.
Session closes only its own client, never that external service. `disabled` sends no
inference requests. All three construction forms accept `include_sidecars=False`:
maintenance skips local process startup and inference credential resolution, retains
client cleanup, and opens the client lazily only for an explicit inference request.
The builder still calls `decorate(session, cfg)` in maintenance mode if the adapter supplies it.
See the [remote inference guide](../how-to/remote-inference.md) for configuration.

Resource keys and actual connections must use the same effective configuration. Cruzr accepts an explicit
`ros_domain_id` in YAML; otherwise Config captures `ROS_DOMAIN_ID` when constructed (default 0). ROS
initialization and command workers use that value, and a pre-existing ROS context in another domain is rejected.
Owned local subprocesses must propagate shutdown failures. If startup fails after successful rollback, they may expose
`cleanup_report() -> CleanupReport` to confirm release; otherwise Session retains an unknown cleanup state.

## 7. Shared perception and geometry modules

| Module | Main interface | Purpose |
|---|---|---|
| `adapters/_common/builder.py` | `make_builder()`, `make_detector_sidecar()` | Session client ownership and optional local subprocess wiring |
| `adapters/_common/capability_spec.py` | `CAPABILITY_ACTIONS`, `CAPABILITY_DRIVER_MEMBERS` | capability→action/driver-member maps (validator & generator) |
| `perception/config.py` | `DetectorConfig`, `parse_detector_config()` | remote / local / disabled configuration and legacy normalization |
| `perception/detector_client.py` | `create_detector_client()`, `segment_image()`; legacy `init_detector()` | Closable HTTP inference client |
| `perception/detector_sidecar.py` | `detector_subprocess()` | Lifecycle of an owned local detector subprocess only |
| `perception/scene3d.py` | `locate_for_grasp()`, `locate_for_place()`, `analyze_scene()` | calibrated frame→detection→masked point cloud→object/surface geometry |
| `perception/vision.py` | `detect_and_centroid()`, `apply_xy_correction()`, `default_pixel_to_base_xyz()`, `default_get_grasp_info_simple()` | shared detection/correction/eye-in-hand projection functions |
| `perception/calibration.py` | `load_calibration()` | versioned hand-eye calibration loading |
| `motion/approach.py` | `search_target()`, `approach_target_for_grasp()`, `approach_target_for_place()` | search → face the target → converge to a work pose (base approach) |
| `motion/dual_arm.py` | `dual_arm_grasp()`, `dual_arm_place()` | two-arm coordinated grasp/place (with force confirmation) |
| `contracts.py` | `GraspResult`, `ObjectGeometryResult`, `SPATIAL_RELATIONS`, … | action result types + spatial-relation set (owned by no layer) |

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
# Standalone scripts own their client; adapters use the Session-injected client.
with create_detector_client(detector_cfg) as seg_fn:
    results = seg_fn(image_ndarray, text_prompt="blue box")
```

Result items carry boolean `mask`, `box=[x1,y1,x2,y2]`, score, and label. An empty list
means inference succeeded without detections. Unavailable services, timeouts,
invalid responses and expired results raise `InferenceServiceError`
with the corresponding `inference_*` code. Failures never enable local models automatically.

`init_detector(url)` preserves the original Python call form and uses the current `/v1` interface.
It also returns a client that must be closed and raises explicit service failures.
New adapters use Session injection with `managed_detector=True`; new scripts use
the context manager above.

### `detect_and_centroid`

```python
with create_detector_client(detector_cfg) as seg_fn:
    result = detect_and_centroid(
        rgb=rgb_ndarray,
        depth_img_m=depth_ndarray,
        seg_fn=seg_fn,
        object_name="red block",
        tcp_at_grab=pose_at_grab,
        captured_monotonic_s=capture_started,  # time.monotonic() recorded before capture
    )
```

Successful results include `u`, `v`, `depth_m`, best, mask shape, and image shape.
`depth_m` is the median depth in a small window at the mask centroid. When that centroid
falls off the mask (the hole of a ring, the inside of a bend), it comes from the object's
own pixels only: the median over the mask pixels with valid depth in the same window around
the one nearest the centroid. Observation failures include `no_detection`, `empty_mask` and
`no_valid_depth`.
HTTP service failures return `ok=False`, `reason="detector_unavailable"` and retain
the `inference_*` value in `error_code`; cancellation propagates to the caller.

### `apply_xy_correction`

```python
xyz_final, description = apply_xy_correction(
    xyz_raw=raw_base_xyz,
    xy_transform=calibration.get("xy_transform"),
    xy_correction_mm=calibration.get("xy_correction_mm"),
)
```

`xy_transform` takes priority over a legacy translation. Regular adapters never call it directly; the shared flow applies it once.

## 8. Capability extension contract

Extend the vocabulary only when no existing string describes the hardware's real capability. One extension must update together:

1. Add the string to `env/base.py:KNOWN_CAPABILITIES`;
2. If it needs an action, add an `ActionSpec` to `api/actions.py` and an `@implements` on the Api (forward to `api/defaults` only when that default actually performs the action; `manipulation.access` fails closed and must be overridden);
3. Add an Env common verb when the delegation is uniform, else implement in the adapter;
4. Env declares the capability, Api implements the action;
5. Update `capability_spec.py`, the validator, and the tool-generation tests;
6. Add the corresponding Rail check when the action carries motion risk, or state explicitly that the controller is responsible;
7. Update the capability table in the [Chinese Robot API reference](../../zh/reference/robot-api.md#已知-capability) and its [English counterpart](robot-api.md#known-capabilities) to match `KNOWN_CAPABILITIES`. The architecture guide links to this table.

Do not add strings casually to dodge an unknown-capability error. A marker capability may have no action, but it should have a clear consumer.

## 9. Validator and test entry points

| Entry | Purpose |
|---|---|
| `scripts/validate_adapter.py --module ...` | Static check of directory, signatures, capability alignment, and Driver members |
| `scripts/smoke_test_adapter.py --module ...` | Check stub calls and JSON serialization, including NumPy conversion. `ok=False` can pass. Actions without safe defaults are marked `skip`. |
| `tests/unit_tests/env/` | Env, capability, and safety-property reference tests |
| `tests/unit_tests/api/` | action vocabulary, `@implements`, and capability derivation |
| `tests/unit_tests/agent/` | Session, Builder, Rails, and tool assembly |
| `tests/mocks/` | API, dual-arm environment and session, detector, and scene doubles |

Common validation outcomes (the validator prints numbered Chinese messages; these are semantic summaries):

| Symptom | Meaning |
|---|---|
| Unknown capability (for example E-04) | Env string not in the vocabulary |
| Api capability missing from `Env.capabilities` (A-08) | Tool filtered by the capability intersection |
| Driver missing members required by a capability (for example D-14) | Declared capability disagrees with a Driver Protocol |

## 10. Built-in adapter implementation locations

| Concern | Piper | SO-101 | Cruzr |
|---|---|---|---|
| Capabilities & Env | `adapters/piper/env.py` | `adapters/so101/env.py` | `adapters/cruzr/env.py` |
| Vendor driver | `adapters/piper/lowlevel.py` | `adapters/so101/lowlevel.py` | `adapters/cruzr/lowlevel.py` |
| Geometry | `adapters/piper/geometry.py` | `adapters/so101/geometry.py` | `adapters/cruzr/geometry.py` |
| Calibration | `adapters/piper/_calibration.py` + `calibration/adapters/piper.py` | `adapters/so101/_calibration.py` + `calibration/adapters/so101.py` | `adapters/cruzr/_calibration.py` (camera calibration loading only) |
| Api (`PiperApi` / `So101Api` / `CruzrApi`) | `adapters/piper/api.py` | `adapters/so101/api.py` | `adapters/cruzr/api.py` |
| Config | `adapters/piper/config.py` | `adapters/so101/config.py` | `adapters/cruzr/config.py` |
| Session | `adapters/piper/session.py` | `adapters/so101/session.py` | `adapters/cruzr/session.py` |

Piper's 30° tilted tool, historical nested YAML, and temporary Z correction are body-specific; a new adapter should reuse them only when the hardware genuinely has the same constraint. See [Piper Coordinates and Migration](piper-coordinates.md) for the tool-offset fix's coordinate contract, bounds, and upgrade impact. Cruzr's dual-arm + lift reachability (`Reachability` override), head/waist dual cameras, and ROS 2 driver are also body-specific — the generic mechanisms (`scene3d`/`approach`/`dual_arm` shared implementations) must not be copied elsewhere.

## 11. Template and new-hardware file responsibilities

`templates/xxx_adapter/` provides six Python files and a YAML template, plus an optional calibration template. Templates reduce repeated configuration and assembly code; the actual work depends on driver, geometry, sensor, and behavior differences.

| File | Adapter responsibility |
|---|---|
| `__init__.py` | Export public adapter entry points |
| `config.py` | Configuration structure and YAML/dict parsing |
| `config_template.yaml` | Example hardware, perception, and safety parameters |
| `lowlevel.py` | Vendor SDK or communication protocol; implement supported Driver protocols |
| `env.py` | Lifecycle, observations, capability declarations, units, geometry, and safety properties |
| `api.py` | Action bindings; reuse shared functions or implement device-specific semantics |
| `session.py` | Assemble configuration, Env, API, clients, and optional local processes with `make_builder` |
| `calibration.py` (optional template) | Calibration adapter wrapper; follow the template instructions to place it in `calibration/adapters/<body>.py` and expose `CALIBRATION_ADAPTER_SPEC` |

Actions that satisfy shared implementation assumptions can delegate directly to `defaults`. Actions with different coordinate, sensor, end-effector, or recovery semantics need adapter implementations and validation. If the existing vocabulary cannot express a new requirement, design the shared contract before adding an implementation.

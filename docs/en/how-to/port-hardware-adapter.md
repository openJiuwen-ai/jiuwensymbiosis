# Port a Robot Hardware Adapter

> Category: How-to. This guide turns an already working mock adapter into production hardware integration.

If this is your first adapter, complete [Build Your First Robot Adapter](../tutorial/02-build-first-adapter.md) first.
This guide does not repeat the complete "6 required Python files + 1 YAML, plus an optional calibration wrapper" example. Use the
[Robot Adapter Reference](../reference/adapter-reference.md) for exact Capability, Protocol, Env, `@implements`, and
`make_builder()` contracts.

## Scope and completion criteria

The three adapter documents have distinct jobs:

| Goal | Start here |
|---|---|
| Build a runnable first adapter without hardware | [Build Your First Robot Adapter](../tutorial/02-build-first-adapter.md) |
| Integrate a vendor SDK, camera, and end effector | This guide |
| Look up contracts, fields, parameters, or Piper locations | [Robot Adapter Reference](../reference/adapter-reference.md) |

A production adapter is complete when:

- Env and Api capabilities align and generated tools represent real hardware;
- Driver connection, motion, end-effector, and sensor calls repeat safely and fail clearly;
- TIP, FLANGE, camera, and base frames are documented and verified;
- Config, Session, HTTP clients and optional local detector processes initialize and clean up correctly;
- software boundaries, controller limits, and the physical E-stop have been accepted;
- static validation, mock smoke tests, unit tests, and low-speed hardware acceptance pass.

Start from the Tutorial's mock adapter and replace one boundary at a time:

```text
capabilities and frames → Driver → Env/Api → vision → Session → safety and acceptance
```

## Complete integration flow (seven steps)

1. Copy `templates/xxx_adapter/`, fill in configuration, and rename public entry points.
2. Implement Driver protocols, Env lifecycle, and observations for the hardware's capabilities; specify units and safety limits.
3. Bind existing actions and check parameter/result contracts; supply perception, coordinate-transform, and recovery implementations.
4. Assemble the Session with `make_builder`; add a calibration wrapper if needed.
5. Run structural validation and a smoke test using a stub driver:

   ```bash
   python scripts/validate_adapter.py --module jiuwensymbiosis.adapters.acme
   python scripts/smoke_test_adapter.py --module jiuwensymbiosis.adapters.acme
   ```

6. Add adapter tests for units, geometry transforms, failure handling, and recovery with a payload. Passing a generic smoke test does not validate real hardware behavior.
7. Verify device behavior using the adapter's instructions; do not treat Piper's `--mock` as a simulator for arbitrary new hardware.

When reusing existing actions, changes are concentrated in the adapter. Adding shared actions, Driver protocols, or common algorithms requires corresponding changes to core contracts and tests. The sections below expand these seven steps.

## 1. Confirm hardware capabilities and coordinate conventions

Record the differences between the vendor manual, actual controller capabilities, and the mock adapter. Do not declare
a hardware capability merely because an Api `@implements` exists.

| Decision | Confirm |
|---|---|
| Motion | Cartesian, joint, or streaming servo; completion semantics; position and angle units |
| End effector | Suction or parallel gripper; open/close meaning; whether feedback is reliable |
| Camera | RGB, depth, frame alignment; eye-in-hand or eye-to-hand |
| Frames | Whether vendor poses describe TIP or FLANGE; Euler order, direction, and unit |
| Safety | TIP Z floor, XY workspace, joint soft limits, and controller hard limits |

Env declares only physical support:

```python
class MyEnv(BaseRobotEnv):
    capabilities = frozenset({
        "motion.cartesian",
        "grasp.parallel",
        "vision.camera",
        "vision.depth",
        "vision.detection",
    })
```

Api binds the actions the body supports from the shared vocabulary with `@implements(SPEC)`:

```python
from typing import Literal


class MyApi(BaseRobotApi):
    # Mandatory when the end effector has no measured channel: under fastagent a
    # successful command does not establish payload.held and unknown evidence fails
    # closed (see the grasp-evidence section of the adapter reference). A body with
    # a feedback channel implements is_grasp_confirmed or returns
    # grasp_confirmed/contact fields instead.
    trust_command_grasp = True

    @implements(GOTO_XYZR)
    def goto_xyzr(self, x: float, y: float, z: float, r: float | None = None,
                  *, orientation_policy: Literal["top_down", "preserve"] = "top_down") -> None:
        return defaults.goto_xyzr(self, x, y, z, r, orientation_policy=orientation_policy)

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None) -> dict:
        return defaults.close_gripper(self, force_n)
```

Tools are generated for `api.capabilities ∩ env.effective_capabilities`. Inspect the result after assembly:

```python
with session:
    print(session.describe()["effective_capabilities"])
```

Define public semantics before implementing the Driver: XYZ in `goto_xyzr(x, y, z, r)` identifies the tool TIP in the
base frame, while Driver `move_to_pose_blocking(pose)` accepts a FLANGE target. Tool offsets and tilted mounts are
body-specific Api geometry and must not be hidden in model prompts.

## 2. Replace the Mock Driver with the vendor SDK

`lowlevel.py` translates stable framework verbs into serial, CAN, socket, or vendor SDK operations. Agent prompts,
`@implements`, and Rail logic do not belong in the Driver.

```text
LLM tool → Api @implements/override → public Env verb → Driver → controller
evidence and failures ←──────── through the same boundaries ←────────
```

Motion and end-effector access goes through public Env verbs. Vision calibration, intrinsics, and raw frames may use
the Protocol-typed `env.low_level` penetration point.

### Production Driver requirements

- Make Driver `connect()`/`close()` idempotent and reconnectable after cleanup; Env exposes `disconnect()` and delegates
  teardown to Driver `close()`.
- Make `move_to_pose_blocking()` wait for completion or a clear failure, not only command acceptance.
- Document every frame and unit; depth uses meters at the acquisition boundary.
- Raise actionable errors for timeout, unreachable target, communication loss, and malformed state.
- Serialize motion, camera, and state access when the SDK is not thread-safe.
- Keep a final workspace guard in the Driver or controller; SafetyRail does not replace hard limits.
- Begin real motion at low speed with the physical E-stop reachable.

The minimal shape of a Cartesian Driver is below. See the
[Driver Protocol contract](../reference/adapter-reference.md#3-driver-protocol-contract) for all capability-specific
members.

```python
class MyDriver:
    def __init__(self, can_port: str) -> None: ...
    def connect(self) -> None: ...
    def close(self) -> None: ...
    def get_pose(self): ...
    def home(self) -> None: ...
    def move_to_pose_blocking(self, pose) -> None: ...

    # Supply only for declared capabilities
    def get_angles(self) -> list[float]: ...
    def move_joint_blocking(self, q: list[float], *, timeout_s=30.0) -> None: ...
    def set_gripper(self, on: bool) -> None: ...
    def grab_frames(self): ...  # (rgb_uint8, depth_m_float32) or None
```

For `joint_ik`, implement `JointTransport.read_arm_joints()` and `send_arm_joints(q)` in the SDK's native units.
Use the joint order defined by `KinematicSpec` and keep the end effector on a separate channel.
`send_arm_joints(q)` returns the targets the SDK accepted. Confirm arrival with `read_arm_joints()`.

The `joint_ik` generator uses `close()`. The manual template and the standard SDK generator use the low-level teardown method
`disconnect()`. A generated adapter is internally consistent because its Env calls that method, but it does not satisfy
the formal `RobotDriver.close()` lifecycle member. Before treating generated code as a production `RobotDriver`, rename
the method or add an idempotent `close()` alias and make the Env delegate to it.

Do not replace every hardware feature at once. Validate connection and state, Home, one safe pose, end-effector open and
close, and camera frames in that order before enabling the Agent.

## 3. Complete the production Env and body-specific Api

Env is the only hardware contract used by Agent, Tools, and Rails. It owns lifecycle, observations, and safety
properties without reimplementing vendor business logic.

### Env lifecycle and observations

Keep the driver handle before connecting and track connection state separately. Clear the handle only after a successful close; propagate cleanup errors and retain failed handles for retry. If a constructor acquired hardware and cannot roll back, raise `HardwareCleanupError` from `agent.lifecycle` so Session and admission retain the uncertainty.

```python
class MyEnv(BaseRobotEnv):
    def __init__(self, cfg):
        self.cfg = cfg
        self.low_level = None
        self._connected = False

    def connect(self) -> None:
        if self._connected:
            return
        if self.low_level is not None:
            raise RuntimeError("previous cleanup is not confirmed")
        self.low_level = MyDriver(self.cfg.can_port)
        self.low_level.connect()
        self._connected = True

    def disconnect(self) -> None:
        if self.low_level is not None:
            self.low_level.close()
            self.low_level = None
        self._connected = False

    def home(self) -> None:
        if not self._connected or self.low_level is None:
            raise RuntimeError("robot is disconnected")
        self.low_level.home()

    def get_observation(self) -> RobotObservation:
        if self.low_level is None:
            return RobotObservation()
        pose = self.low_level.get_pose()
        return RobotObservation(
            pose={"x": pose.x, "y": pose.y, "z": pose.z,
                  "rx": pose.rx, "ry": pose.ry, "rz": pose.rz},
            extra={"connected": True},
        )
```

Expose `z_min_safe`, `workspace_bounds`, and `joint_limits` from Config, and `home_pose` plus `tool_offset_mm` from the
Driver. See the [Env contract](../reference/adapter-reference.md#4-baserobotenv-contract) for field types and inherited
delegation.

### Api geometry and visual projection

Inherit ordinary motion, joint, grasp, and image operations. Override only public semantics that differ by body. For a
vertical tool, TIP-to-FLANGE conversion can look like:

```python
from typing import Literal


@implements(GOTO_XYZR)   # the contract — description, gate, params — comes from the spec
def goto_xyzr(self, x: float, y: float, z: float, r: float | None = None,
              *, orientation_policy: Literal["top_down"] = "top_down") -> None:
    if orientation_policy != "top_down":
        raise ValueError("This tool supports only top_down")
    yaw = self.env.get_flange_pose().rz if r is None else r
    flange = MyPose(x, y, z + self.env.tool_offset_mm, 180.0, 0.0, yaw)
    self.env.move_to_flange(flange)
```

This scalar example applies only when the tool extends along base Z. Use a full transform for a tilted mount. The snippet above is TIP-to-FLANGE (add the offset to a tip command to get a flange command); `flange_to_tip` is the opposite direction, so a hanging tool subtracts rather than adds. Expose the same conversion as the public method `flange_to_tip(flange)`: the input is the flange target SafetyRail resolved, and the return value must be a mapping with numeric `x`, `y` and `z`. `BaseRobotApi` already provides a default that rotates `tool_offset_mm` along the flange's local +Z; a hanging tool (rx=180, ry=0) is still `z - tool_offset_mm`. A body whose tool axis or Euler convention differs must override it.

A visual adapter binds the `pixel_to_base_xyz()` projection action with `@implements(PIXEL_TO_BASE_XYZ)`. Eye-to-hand example:

```python
@implements(PIXEL_TO_BASE_XYZ)
def pixel_to_base_xyz(self, u: float, v: float, depth_m: float) -> dict:
    driver = self.env.low_level
    if driver is None:
        raise RuntimeError("env not connected")
    calibration = driver.calibration or {}
    intrinsics = calibration.get("intrinsics")
    if intrinsics is None:
        intrinsics = driver.intrinsics
    tf_base_cam = driver.tf_base_cam
    if intrinsics is None or tf_base_cam is None:
        raise RuntimeError("eye-to-hand calibration unavailable")
    p_cam = pixel_and_depth_to_camera_xyz((u, v), depth_m, intrinsics)
    xyz = apply_transform(tf_base_cam, p_cam)
    return {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}
```

Eye-in-hand bodies may forward this action to `perception/vision.default_pixel_to_base_xyz()` with a `pose_to_tf`
callback; the shared implementation composes live `T_base_flange @ T_flange_cam` and applies calibration XY correction.
`get_image()` may forward through `api.defaults`, while `pixel_to_base_xyz()` and `get_grasp_info_simple()` remain
explicit `@implements` actions whose eye-in-hand implementations can reuse `perception/vision`. Higher-level
`locate_for_grasp()`, `locate_for_place()`, and `analyze_scene()` consume calibrated frames and detector hooks through
`perception/scene3d`; override them only for body-specific semantics.

## 4. Integrate detection, calibration, and correction

This section applies only to adapters declaring `vision.detection`. Validate the pipeline without an Agent first:

1. `grab_frames()` returns aligned RGB `uint8` and depth-in-meters `float32`.
2. Intrinsics exist and match the image dimensions.
3. The detector returns mask, box, score, and label for a text target.
4. The hand-eye transform direction and mounting model are correct.
5. Raw projection is checked at several workspace locations.
6. Only then configure XY correction, `z_correction_mm`, `grasp_z_offset_mm`, and `place_z_offset_mm`.

Do not hide depth-unit, transform-direction, or loose-camera errors behind large runtime offsets. Recalibrate first and
then add small residual correction. See [Calibrate Hand-Eye Geometry](calibrate-hand-eye.md) and the
[shared perception modules](../reference/adapter-reference.md#7-shared-perception-and-geometry-modules).

GroundingDINO/SAM2 exposes an **HTTP inference service**. With `detector.mode: local`,
the Session starts and owns a local subprocess (sidecar). `remote` connects to an
externally managed service, including one on `localhost`. Both modes use the same
HTTP client and result contract. Session cleanup closes its client and stops only
the local process it started; it never stops an externally managed service.
Omitted detector configuration defaults to `disabled`.

Connection, timeout, protocol and expired-result failures raise
`InferenceServiceError` with an `inference_*` code. Shared perception actions report
these as failure results such as
`{"ok": false, "reason": "detector_unavailable", "error_code": "inference_timeout"}`.
`no_detection` means inference succeeded without finding the target; never convert
a service error to an empty result. See [Remote HTTP Vision and Speech](remote-inference.md)
for deployment and migration.

## 5. Configure deployment YAML and Session

Hardware configuration describes the robot, services, calibration, and Agent switches; it does not store the user's
task. Prefer flat, explicit fields for a new adapter and support historical nested YAML only when migration requires it.

```yaml
adapter: my_robot
name: my_robot
can_port: can0
move_speed: 20
tool_offset_mm: 95.0
z_min_safe_mm: 50.0
x_min_mm: 0.0
x_max_mm: 600.0
y_min_mm: -400.0
y_max_mm: 400.0
detector:
  mode: remote
  endpoint:
    url: http://gpu-server:8114
    request_timeout_s: 30
```

Mark required connection fields, units, and dangerous defaults in `config_template.yaml`. Resolve relative calibration
paths against the YAML file rather than the caller's working directory.

Use `perception.config.DetectorConfig` for Config's `detector` field, with
`DetectorConfig` as its default factory. In `from_dict(data)`, pass the full runtime
mapping to `parse_detector_config(data)`. For an owned local process, use
`detector: {mode: local, local: {device: cuda, port: 8114}}`; to disable inference,
use `detector: {mode: disabled}`.

Declare adapter-owned path keys as `path_fields: ClassVar[tuple[str, ...]]` on Config, such as `("calib_path", "urdf_path")`, and delegate `from_yaml` to `adapters._common.config.load_yaml_config(cls, path)`. Runtime snapshots and smoke use the same `parse_config(factory, data, source_dir=...)`, which returns a normalized copy and parses the effective config once. Paths expand environment variables and `~` and resolve against the source directory even when absent. Source-less `from_dict(data)` retains its existing semantics. New hardware path fields belong in the adapter declaration, not Runtime or validation scripts.

### Wire the common Builder

```python
from jiuwensymbiosis.adapters._common.builder import make_builder, make_detector_sidecar

build_my_session = make_builder(
    MyConfig,
    MyEnv,
    MyApi,
    api_kwargs_from_cfg=[
        "z_correction_mm",
        "grasp_z_offset_mm",
        "place_z_offset_mm",
    ],
    sidecar_builders=[make_detector_sidecar()],
    managed_detector=True,
    resource_keys=lambda cfg: (f"can:{cfg.can_port}",),
)
```

A bare `api_kwargs_from_cfg` field passes under the same name; `cfg.path:api_name` renames a dotted nested path. Use the
legacy callback only when declarative mapping cannot express the transformation. Ordinary adapters do not need
`decorate`; it is reserved for Session objects that Config, Api arguments and existing resource management cannot express.

`managed_detector=True` creates one client per Session and injects it into
`MyApi.__init__` as the `detector_client` keyword argument. The Api stores and reuses
this callable in its perception hooks; it does not build another client from a URL
or close the injected client. Session owns cleanup. `make_detector_sidecar()` starts
a process only in `local` mode. Maintenance sessions with `include_sidecars=False`
register client cleanup without starting models, resolving inference credentials
or checking the network. An explicit inference request still opens the client lazily.

`resource_keys(cfg)` declares device identities from the effective config: the example uses a CAN interface; serial devices need canonical device paths, and ROS endpoints need their domain and command endpoint. Aliases for one device must produce identical keys. Common admission adds cameras, owned local detector processes and optional `physical_device_id`; explicit IDs cannot replace derived keys. External HTTP inference services are shared and require no exclusive device lock; a body's HTTP command endpoint still requires physical-device admission. Builders expose `.config_factory` and `.resource_keys` to Runtime without taking locks themselves. A bare `with session` does not provide cross-process admission: applications submit tasks through Runtime, while official maintenance entries use admitted_session.

Both template wiring examples include `resource_keys`. The validator's S-17 check verifies the factory and resource callback interfaces. Before constructing a stub session, `smoke_test_adapter.py` validates keys derived from the actual config and rejects empty device keys without `physical_device_id`; it never connects hardware. Interface checks cannot prove physical identity: verify that aliases for the same device produce identical keys.

The interactive `new_adapter` generator also emits `adapter:` and resource callbacks. CAN/serial/TCP keys use the configured endpoint; USB requires a serial number. ROS/custom connections remain placeholders: implement actual resource keys or supply top-level `physical_device_id` before starting through Runtime. The generator does not guess a ROS domain.

Validate all construction forms and always use context-managed lifecycle:

```python
# Build from Config, YAML, or a dictionary
session = build_my_session(MyConfig())
session = build_my_session.from_yaml("configs/robots/my_robot/default.yaml")
session = build_my_session.from_dict({"name": "test", "can_port": "can0"})

with session:
    print(session.describe())
```

## 6. Configure software and hardware safety boundaries

SafetyRail checks Cartesian Z, XY workspace, and joint soft limits before dispatch and transparently unwraps
`RobotControlTool` actions. A rejected call aborts with `AbortError` (cause `SafetyViolationError`, still a `ValueError` subclass carrying the corrective message) and a pre-dispatch rejection must not reach hardware. Shared defaults use the equally marked `PreDispatchRefusal` for their own prechecks. SafetyRail resolves `move_direction` from one flange sample and `api.flange_to_tip`; an unreadable pose, a failed conversion, or a tool offset without a callable `flange_to_tip` is refused. The approved target is handed to the action only through `defaults.move_direction` (or `resolved_target=`).

For a violation observed after dispatch, explicitly set both `skip_recovery = False` and `pre_dispatch_only = False` as in SO-101’s `So101TrackingViolation`. Reserve `pre_dispatch_only = True` for errors known to precede dispatch.

When an adapter returns `ok=False` after sending a command, include `dispatched=True` in the same result dictionary. Use `dispatched=False` for a refusal before dispatch. A business failure alone does not trigger automatic release or homing. Set `skip_recovery=True` to prohibit recovery or `recovery_managed=True` if the adapter handles it. A failed home command never triggers another home attempt.

An action result with `stop_confirmation="unknown"` or an environment or driver with `_stop_unconfirmed=True` blocks automatic release and homing in RecoveryRail and FastAgent. A detected latch produces the `locked_unknown_stop` rail event when tracing is enabled. Clear the latch only after confirming a stop with fresh feedback.

For a continuous drive, return boolean `ok` and `dispatched` from `stop_base_drive(handle)` on both success and failure. Record `dispatched=True` when the first nonzero motion command is sent for that handle. Return `False` if the drive only held position or stopped. Stop success, poll count and odometry cannot distinguish those cases. If a legacy driver omits the flag or supplies a non-boolean value, approach logs a warning and records `None` (unknown). That drive alone cannot trigger automatic recovery. An earlier confirmed command in the same action still counts.

### Boundary configuration and ownership

```yaml
z_min_safe_mm: 50.0
x_min_mm: 0.0
x_max_mm: 600.0
y_min_mm: -400.0
y_max_mm: 400.0
joint_limits:
  J1: [-150.0, 150.0]
  J2: [-100.0, 100.0]
```

- `z_min_safe` is a TIP-frame floor; the Driver's FLANGE floor includes the tool offset.
- `workspace_bounds` order is `(xmin, ymin, xmax, ymax)`.
- The public action `move_joint(targets)` takes a nonempty name-to-position mapping. `joint_limits` may cover a subset in the same units. Set the full `joint_names` in driver vector order for indexed drivers.
- Pair `get_angles()` with `move_joint_blocking(q)` for indexed drivers. A partial target requires a full finite reading. Verify no command is sent if that read fails. Pair `get_joint_positions()` with `move_joints_blocking(targets)` for named drivers. Reject unknown names and hold unspecified joints.
- Test just below, exactly at, and just above every boundary.
- SafetyRail is a software precheck; Driver and controller hard limits remain required.
- Software `emergency_stop()` does not replace a physical E-stop, guarding, or operating procedure.

## 7. Run automated validation and hardware acceptance

Run static and generated-tool checks first:

```bash
python scripts/validate_adapter.py --module jiuwensymbiosis.adapters.my_robot
python scripts/smoke_test_adapter.py --module jiuwensymbiosis.adapters.my_robot
```

If you change the adapter generator, run `python -m pytest tests/integration/test_new_adapter.py`.
This suite generates temporary adapters in the repository and runs validation and smoke checks without hardware.

### Tests and staged acceptance

Unit tests cover at least:

- capability intersection and generated tool metadata;
- repeated connect/disconnect and failed-connect cleanup;
- observation fields, units, and unavailable sensors;
- TIP/FLANGE, camera/base, and tilted-tool transforms;
- Z, XY, joint boundaries, and non-finite inputs;
- every suction or gripper capability branch;
- absent, malformed, and valid calibration;
- HTTP client cleanup, optional local process lifecycle and abnormal Session teardown;
- JSON-serializable results from every tool.

Accept real hardware in increasing risk order:

1. Inspect configuration, device enumeration, and camera without motor power.
2. Connect at low speed, read state, and disconnect.
3. Verify Home and one central workspace pose.
4. Verify boundary rejection and confirm no rejected command reaches the controller.
5. Verify release, recovery, and abnormal disconnect.
6. Check visual projection at several workspace positions.
7. Run a complete Agent task last.

Keep an operator and reachable physical E-stop present. Record robot model, firmware, SDK, tool offset, calibration file,
and acceptance results with the deployment configuration.

## 8. Troubleshoot common failures

| Symptom | Check first | Action |
|---|---|---|
| unknown capability | Spelling and `KNOWN_CAPABILITIES` | Use an existing value or update vocabulary, action, Env, validator, and tests together |
| Expected tool missing | Env capability and Api actions | Inspect `effective_capabilities` and the validator |
| Repeated connect fails | `connect()` idempotence | Publish `low_level` only after success and fully clean failure paths |
| `no_detection` | Frames, prompt and thresholds after successful inference | Check target visibility; do not duplicate the shared pipeline |
| `detector_unavailable` / `inference_*` | Mode, HTTP endpoint, service readiness, timeout and result age | Follow the error code; never substitute an empty result or enable local models automatically |
| Projection has a fixed or directional error | Depth units, intrinsics, transform direction, mounting | Recalibrate and ensure the raw seam does not apply correction twice |
| TIP/FLANGE Z is confused | Public tool semantics and tool offset | Compare Api target to Driver command; use a full transform for a tilted tool |
| SKILL.md is not loaded | Agent `modules.skills.enabled` and resource path | Check capability filtering and stepagent’s `list_skill` / `skill_tool`. Fastagent reads the registry directly. |

For interface and parameter questions, return to the [Robot Adapter Reference](../reference/adapter-reference.md). If
the mock example itself does not pass, return to [Build Your First Robot Adapter](../tutorial/02-build-first-adapter.md)
before debugging real hardware.

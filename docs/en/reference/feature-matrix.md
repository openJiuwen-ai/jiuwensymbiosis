# JiuwenSymbiosis Feature Matrix

> Category: Reference. This page records features present in the current code, built-in adapter support, and activation conditions; it is not a roadmap.

The matrix follows `KNOWN_CAPABILITIES`, Env capability declarations, the action vocabulary (`api/actions.py`), `RobotAgentConfig`, and `pyproject.toml`. See [Architecture](../explanation/architecture.md) for call relationships and the [Robot Adapter Reference](adapter-reference.md) for exact contracts.

◐ [Standalone instruments](instruments.md) offer direct and MCP access with `.[instruments]`. Instrument actions stay outside robot planning.

## 1. Status legend

| Mark | Meaning |
|---|---|
| ✅ | Direct implementation exists in this repository and is usable with its configuration |
| ◐ | Conditional support requiring an optional dependency, hardware, calibration, or explicit switch |
| ◇ | Framework vocabulary or extension contract exists, but no built-in adapter implements it |
| — | The object does not declare or provide this capability |

Support means that a code path and interface exist; it does not certify every robot, firmware, or workspace. Accept real hardware according to the [porting guide](../how-to/port-hardware-adapter.md).

## 2. Built-in hardware adapter matrix

| Feature | MockArm | Piper | SO-101 | Cruzr |
|---|---|---|---|---|
| Positioning | In-memory 4-DoF simulated arm | AgileX Piper 6-DoF CAN arm | LeRobot SO-101 underactuated 5-DoF arm | Cruzr mobile dual-arm (base + lift + waist) |
| Session entry | `MockArmEnv` + Mock Api/Model | `build_piper_session` | `build_so101_session` | `build_cruzr_session` |
| Cartesian motion | ✅ In-memory pose | ✅ `goto_xyzr` (tool-tip XYZ/R, calibrated tilt) | ✅ XYZ plus best-effort orientation IK | — |
| Joint motion | — | ✅ Six joints | ✅ Five arm joints | ✅ Dual arms (named joint, radians) |
| Real-time servo | ✅ Simulated sink | ✅ `servo_to_tip`/`servo_to_flange` (driven by fast-path servo ops) | ✅ `servo_to_tip`/`servo_to_flange` (driven by fast-path servo ops) | — |
| Mobile base | — | — | — | ✅ `navigate_relative`/`rotate_base`/`drive_arc`; continuous `base_servo` |
| Lift / waist | — | — | — | ✅ `set_lift_pose`/`lift_to_clearance`/`turn_waist` |
| Target approach | — | — | — | ✅ `approach_for_grasp`/`approach_for_place` (`motion.goal`) |
| Dual-arm coordination | — | — | — | ✅ `dual_arm_grasp`/`dual_arm_place` (`motion.dual_arm`) |
| Parallel gripper | ✅ Simulated state | ✅ Speed-limited close to 0 whose hold force the configured effort limit bounds, measured opening and effort as grasp evidence; opens to a requested width while the hand is known empty | ✅ Two-state percentage control with conservative contact detection | — |
| Paddle grasp | — | — | — | ✅ `grasp.paddle` (two plates clamp a face each; force-confirmed) |
| Suction | ✅ `MockSuctionEnv` (tests-only; mutually exclusive with the gripper mock body) | — | — | — |
| Barrier open/close | ✅ Mock latch only (not hardware) | — | — | — |
| RGB | ✅ Synthetic image | ◐ Wrist RealSense | ◐ Desktop RealSense D405 | ✅ Waist + head, dual cameras |
| Depth | ◐ Test scenes can provide it, but `vision.depth` is not advertised | ◐ With camera enabled | ◐ With camera enabled | ✅ Waist RGBD |
| Open-vocabulary detection | ✅ Test/simulation path | ◐ Camera plus detector service | ◐ Camera plus detector service | ◐ Camera plus detector service |
| Active search | — | — | — | ✅ `vision.search` + `search_target` (check head/waist cameras at the current heading and report bearing) |
| Camera mounting | Synthetic scene | Eye-in-hand | Eye-to-hand | Eye-to-hand (waist + moving head) |
| Hand-eye transform | Test geometry | `T_base_flange(live) @ T_flange_cam` | Fixed `T_base_cam` | Live `T_base_cam` (TF lookup with static-calibration fallback; head computed from live joints) |
| Reachability (URDF) | — | ◐ `planning.reachability` derived with `urdf_path` and pinocchio (`reach` extra) installed (joint-limit judge) | — | ✅ `planning.reachability` (dual-arm + adaptive-lift judge) |
| HTTP detector service | — | ◐ `detector.mode: remote/local` | ◐ `detector.mode: remote/local` | ◐ `detector.mode: remote/local` |
| Owned local detector subprocess (sidecar) | — | ◐ Only `mode: local` | ◐ Only `mode: local` | ◐ Only `mode: local` |
| Main optional dependency | `dev` for tests | `piper`; HTTP client `remote`; RealSense `camera`; reach judge `reach` | Python 3.12 + `so101`; HTTP client `remote`; RealSense `camera` | `cruzr`; HTTP client `remote`; source the ROS workspace at runtime |
| Configuration directory | Tests or examples | `configs/robots/piper/` | `configs/robots/so101/` | `configs/robots/cruzr/` |

Visual capability activation differs:

- Piper's class-level capabilities include vision. The `CAMERA_SERIAL` environment variable takes precedence when `camera_serial` is omitted or a string. Explicit `null` disables the camera. Visual tasks require a camera, calibration and a detector.
- SO-101 derives instance capabilities from `camera_serial`. With no configured camera it does not advertise vision, and a connected Driver can narrow capabilities further when it reports no camera. A configured camera that fails to start makes connection fail closed.
- Cruzr declares waist + head cameras and depth and shares `detector.mode` and the HTTP client with the other official adapters.

Detector configuration defaults to `disabled` for all three adapters. `local` means
an owned local subprocess (sidecar) managed by Session. `remote` means an externally
managed HTTP inference service, including one running independently on `localhost`.
Session closes its remote client without stopping the external service. Install model
dependencies only in the environment that runs the model; hardware connections from
the Agent host remain unchanged. SO-101's LeRobot dependency may still bring in Torch.
See [remote inference](../how-to/remote-inference.md) for configuration and migration.

The client reports connection, timeout, protocol and expired-result
failures through `InferenceServiceError` and `inference_*` codes. Perception actions
retain `error_code` and return `reason="detector_unavailable"`. Service errors never
become an empty result or `no_detection`; that reason means successful inference
found no target.

## 3. Framework Capability matrix

Capability axes are **orthogonal and freely combinable**: motion (cartesian/joint/servo/base/base_servo/lift/waist/goal/dual_arm), sensing (camera/depth/detection/search/eye_to_hand), end effector (parallel/suction/paddle), access (manipulation.access), and planning (reachability) each stand alone. End-effector axes (`grasp.parallel` / `grasp.suction` / paddle) are orthogonal as framework capabilities, but a single Env body cannot advertise both `grasp.parallel` and `grasp.suction` at once (`set_end_effector` dispatches with if/elif). The Mock column below covers two mutually exclusive test bodies: `MockArmEnv` (parallel) and `MockSuctionEnv` (suction).

| Capability | Framework interface | Actions (`ActionSpec`) | [MockArm](#mockarm) | Piper | SO-101 | Cruzr |
|---|---|---|---|---|---|---|
| `motion.cartesian` | `CartesianDriver` | `goto_xyzr`, `goto_pose`, `move_direction`, `get_pose`, `get_home_pose` | ✅ | ✅ | ✅ | — |
| `motion.joint` | `JointDriver`/`NamedJointDriver` | `move_joint`, `move_named_joint`, `get_joint_positions` | — | ✅ | ✅ | ✅ |
| `motion.tool_pose` | Genesis planner | `move_tool_poses` | — | — | — | — |
| `motion.servo` | `ServoDriver` + fast-controller hook | — (no standalone public action; driven by fast-path real-time servo ops) | ✅ | ✅ | ✅ | — |
| `motion.base` | Env verbs `navigate_relative`/`navigate_arc` | `navigate_relative`, `rotate_base`, `drive_arc` | — | — | — | ✅ |
| `motion.base_servo` | Env verbs `start_base_drive` etc. | — (continuous base-drive primitive) | — | — | — | ✅ |
| `motion.lift` | Env verb `set_lifter` | `set_lift_pose`, `lift_to_clearance` | — | — | — | ✅ |
| `motion.waist` | Env verb `turn_waist` | `turn_waist` | — | — | — | ✅ |
| `motion.goal` | `motion/approach`, `motion/target_approach`; navigation contracts | `approach_for_grasp`, `approach_for_place`, `approach_target`, `navigate_to_pose`, `navigate_to_entity` | — | — | — | ✅ |
| `motion.dual_arm` | `motion/dual_arm` | `dual_arm_grasp`, `dual_arm_place` | — | — | — | ✅ |
| `grasp.parallel` | `GripperDriver` | `open_gripper`, `close_gripper` | ✅ | ✅ | ✅ | — |
| `grasp.paddle` | Body `dual_arm_grasp` | — (implemented via `dual_arm_grasp`) | — | — | — | ✅ |
| `grasp.suction` | `SuctionDriver` | `activate_suction`, `deactivate_suction` | ✅ | — | — | — |
| `manipulation.access` | No driver. Generic default fails closed (`reason="no mechanism"`); a real body must override. The mock latch is test-only | `open_access`, `close_access` | ✅ | — | — | — |
| `vision.camera` | `grab_rgb`/`grab_calibrated_frame` | `get_image`, `pixel_to_base_xyz` | ✅ | ◐ | ◐ | ✅ |
| `vision.depth` | `grab_calibrated_frame` | — (no standalone action) | — | ◐ | ◐ | ✅ |
| `vision.detection` | Calibrated `CameraFrame` + detector hook + `perception/scene3d` | `get_grasp_info_simple`, `locate_for_grasp`, `locate_for_place`, `analyze_scene`, `locate_target` | ✅ | ◐ | ◐ | ◐ |
| `vision.eye_to_hand` | Camera-mount marker | — (no standalone action) | — | — | ◐ | — |
| `vision.search` | `motion/approach.search_target` | `search_target` | — | — | — | ✅ |
| `planning.reachability` | `Reachability` (derived) | — (planning-time judge) | — | ◐ | — | ✅ |
| `sorting.command` | Vocabulary and adapter extension point | — (no built-in generic tool) | — | — | — | — |
| `speech.tts` | Vocabulary marker; voice front end provides TTS separately | — (no built-in robot action) | — | — | — | — |
| `simulation.truth` | Explicit simulator snapshot contracts | `sim_list_entities`, `sim_get_robot_state`, `sim_get_entity_state` | ◐¹ | — | — | — |

¹ MockArm only, and tests only. `MockSceneTruthApi` (`tests.mocks.mock_api`) pairs with
`MockArmEnv` when the scene exposes `objects` (for example `tests.mocks.mock_scene.MockScene`).
It is not part of the installed package. Production `--mock` constructs a bare `MockArmEnv()`
and has no ground-truth entry.

The separate [Nav2 adapter](adapter-reference.md) binds `navigate_to_pose` and `rotate_base` on a known map. It requires an external ROS 2 stack. Existing body entries do not gain these actions. For target perception and approach see [RGB-D binding requirements](robot-api.md#rgb-d-target-location-and-approach).

A ✅ capability entry means the body provides actions under that capability, not every action in the action column. Piper's Cartesian actions are `goto_xyzr`, `move_direction`, `get_pose`, and `get_home_pose`; `goto_xyzr` uses the calibrated tilt. SO-101 currently implements the full-pose action `goto_pose`.

The framework fully defines `grasp.suction`. `MockSuctionEnv` (tests-only) declares it among its five capabilities and, when paired with `MockSuctionApi`, the planner can call `activate_suction` / `deactivate_suction`. Among `grasp.*`, the parallel-gripper `MockArmEnv` declares only `grasp.parallel`. Piper, SO-101, and Cruzr have no built-in real suction adapter. The Tutorial's SCARA-with-suction implementation is educational and is not hardware-accepted built-in support.


### MockArm

The MockArm column aggregates two mutually exclusive in-memory bodies: `MockArmEnv` (`grasp.parallel`) and `MockSuctionEnv` (`grasp.suction`). One Env cannot declare both.

A Mock arm declares `simulation.truth` only when its scene exposes `objects`. Callers can page
entities by name or kind and, under one `snapshot_id`, compare the fixed-arm base (authored root
at the origin, yaw 0, so base coincides with world) with an entity's authored origin
(`position_m` on the table plane, `position_reference` is `authored_origin`) and geometric
center (`center_m`). `frame="base"` rotates the quaternion and recomputes bounds and size
about that root. At most 16 snapshots are kept, each for 60 seconds, and `reset` drops them
immediately. The mock has no integrator. `step` counts commands: each `move`, each `home`, and
each `env.servo_to_flange` call adds one. `sim_time` is in seconds (`units.time` is `"s"`);
`advance` adds that call's `dt`. The default `dt` is 1 second, and only then do `step` and
`sim_time` show the same number. Queries do not advance either value, and `reset` zeroes both.
On the real-time path, a tick does not call `env.servo_to_flange` when there is no target, the
pose is already inside tolerance (including settle and reached), or the target has been lost.
Warm-up (`progress_pose is None`) only skips the progress budget; if a target is already present
and the error is still outside tolerance, that tick still dispatches and counts as one step.
Neither value is wall-clock time or a ServoController tick count. The three actions are the
tests-only `MockSceneTruthApi` noted above; Piper, SO-101, and Cruzr do not provide this capability.

## 4. Execution and tool strategy matrix

| Feature | Status | Default | Activation or constraint |
|---|---|---|---|
| fastagent compile-once | ✅ | `execution.mode="fastagent"` | Compile a sequence and execute ordinary steps without per-step LLM calls. Parsing, corrections and replanning can call the model. |
| Runtime re-planning | ✅ | Before each step | On conflict or stale locations, attempt replanning. Loop detection and bodies share `execution.fastagent.max_replans` with top-level actions. |
| Individual tool mode | ✅ | Optional | Set `execution.stepagent.mode="tool"` in stepagent; each capability-gated, planner-visible action becomes a tool |
| Code mode | ✅ | Optional | Set `execution.stepagent.mode="code"` in stepagent; provides `InProcessCodeTool` |
| Hybrid mode | ✅ | `execution.stepagent.mode="hybrid"` | Stepagent provides individual and code tools together |
| Fastagent skill planning | ◐ | `modules.skills.enabled=True` | The planner reads the skill library directly without `SkillUseRail`. After the capability gate, a library larger than `execution.fastagent.recall.k` (default 8) is cut to a length-independent lexical shortlist before Tier 1. A smaller library is passed through whole. `recall.enabled: false` disables the cut. Disabling skills selects action composition |
| Stepagent skill workflows | ◐ | `modules.skills.enabled=False` | Enabling skills adds `SkillUseRail` and `RobotControlTool` in the single-robot builder |
| Custom tools/Rails | ✅ | None | Inject through `extra_tools` and `extra_rails` |
| Parallel tool calls | ◐ | `execution.stepagent.parallel_tool_calls=False` | Only for audited non-actuation tools; motion, grasp, or manipulation rejects it, and it cannot run with Trace |
| No-hardware/no-model dry run | ✅ | With `--mock` | `MockArmEnv` + `MockModelClient` (factory `build_mock_model`, Piper only); no CAN, camera, or model endpoint |

`fastagent` requires an explicit `model_spec` for planning. Its executor always registers `robot_control`; disabling `modules.skills.enabled` selects action composition. Use `stepagent` when supplying only `model`.
Built-in skills include `visual_pick`, `visual_place`, and `transport`. See the [minimal API configuration](framework-api.md#minimal-fast-path-configuration) and [complete agent configuration](agent-config.md).

## 5. Rails, Trace, and feedback matrix

| Capability | Status | Default | Automatic condition or dependency |
|---|---|---|---|
| SafetyRail | ✅ | On | Env has any motion capability (cartesian/joint/base/lift/waist); checks derived from declared capability |
| RecoveryRail | ✅ | On | Any of `motion.cartesian`, `motion.joint`, `motion.base`, `motion.dual_arm`, `grasp.suction`, `grasp.parallel`, `manipulation.access`. Eligible failures trigger recovery based on action tags and payload evidence. An action result with `stop_confirmation="unknown"` or an environment or driver with `_stop_unconfirmed=True` blocks automatic release and homing in RecoveryRail and FastAgent. A detected latch produces the `locked_unknown_stop` rail event when tracing is enabled. Clear the latch only after confirming a stop with fresh feedback. |
| StepReachRail | ◐ | Standard workbench chat only | Attached in standard chat; rejects a `goto_xyzr`/`goto_pose`/`move_direction` call that moves the tip further than the cap (`gui.chat_max_step_mm`, 350 mm by default; each call judged on its own; after a refusal every later moving call in the same turn is refused too, until the operator's next sentence) (not judged when the current pose is unreadable); joint-space motion such as `move_joint` has no distance cap here (only the refusal latch covers it); SafetyRail checks it against joint soft limits only when the body declares `joint_limits` |
| Live instructions | ◐ | Opt-in for Piper workbench | Mid-motion task changes with per-target safety checks and shared recovery. Requires calibrated wrist RGB-D, a detector, an image-capable model and an external Jev service. See [Live instruction configuration](agent-config.md#live-instruction-configuration). |
| VisualFeedbackRail | ◐ | On in stepagent; unsupported in fastagent | Requires `modules.visual_feedback.enabled=True` and `vision.camera`; stages a post-action frame |
| SkillUseRail | ◐ | Off | Single-robot stepagent with `modules.skills.enabled=True`; never attached by fastagent |
| TraceRail | ◐ | Off | `modules.tracing.enabled=True`; records tools, observations, Rail events, logs, and optional frames |
| DiagnosisRail | ◐ | Off | Stepagent only; `modules.diagnosis.enabled=True` and tracing must also be enabled |
| WARNING+ logs in Trace | ◐ | With Trace | `modules.tracing.capture_loggers` defaults to `jiuwensymbiosis` |
| Trace HTML/text replay | ✅ | On demand | `jiuwensymbiosis-replay <trace.json>`; default output is self-contained HTML |
| Offline Trace Feedback | ✅ | On demand | `scripts/analyze_traces.py` clusters failures and produces human-review proposals |
| Central logging | ✅ | INFO + `./logs` | Console plus rotating file; `logging.dir=None` is console-only |

## 6. Vision and perception matrix

| Feature | Status | Implementation or condition |
|---|---|---|
| RGB plus aligned depth | ◐ | RealSense/adapter Driver; depth boundary is meters; RealSense start-up reads frames until the share of valid depth pixels stops rising, for up to 5 s, plus the wait for one frame (2 s at most) |
| GroundingDINO text detection | ◐ | Agent installs `remote` to call HTTP inference; the model environment installs `vision-server` |
| SAM2 masks | ◐ | Enabled on the inference server; local configuration uses `detector.local.use_sam2=true` |
| HTTP client lifecycle | ✅ | Session injects and closes clients with `managed_detector=True`; remote servers are externally managed |
| Owned local subprocess lifecycle | ✅ | `make_detector_sidecar()` starts/stops with Session only in `mode: local` |
| Mask centroid and median depth | ✅ | `scene3d.locate_for_grasp`/`analyze_scene`; when `detect_and_centroid`'s centroid falls off the mask (a ring's hole), the depth comes from the object's own nearest surface |
| Eye-in-hand projection | ✅ | Piper implementation; needs `T_flange_cam` and live flange pose |
| Eye-to-hand projection | ✅ | SO-101 uses fixed `T_base_cam`; Cruzr prefers live TF with static-calibration fallback |
| Multi-point/translation XY correction | ✅ | `apply_xy_correction()`; multi-point transform takes priority |
| Grasp and place heights | ✅ | Vision grasp/place applies `grasp_z_offset_mm` (from the object's top) and `place_z_offset_mm` uniformly; for Cruzr's paddle clamp, `grasp_z_offset_mm` is measured from the box's vertical middle and shared by grasp and place |
| Active search | ✅ | `motion/approach.search_target`: check cameras at the current heading, report bearing, and do not move; `approach_*` performs the sweep |
| Reachability prior | ◐ | Derived `planning.reachability` when the body ships a URDF + arm chains; Cruzr provides a dual-arm + lift judge, Piper a joint-limit judge |
| Hand-eye calibration script | ◐ | Install `calib`; see [Calibrate Hand-Eye Geometry](../how-to/calibrate-hand-eye.md) for Piper and [SO-101 Fixed-Camera Calibration](../how-to/calibrate-so101-hand-eye.md) for SO-101 |

## 7. User entry points and optional dependencies

| Entry point or feature | Status | Install/command |
|---|---|---|
| Python API | ✅ | Import `jiuwensymbiosis` after core installation |
| Generic task runner | ✅ | `jiuwensymbiosis-run --config <robot>.yaml --query "<task>"` |
| Piper adapter | ◐ | `pip install -e ".[piper]"`; add `.[reach]` for the URDF reach judge |
| SO-101 adapter | ◐ | Python 3.12; `pip install -e ".[so101]"` |
| Cruzr adapter | ◐ | `pip install -e ".[cruzr]"`; source the ROS workspace at runtime |
| Remote HTTP inference clients | ◐ | `pip install -e ".[remote]"`; installs no vision/speech models |
| Optional vision model service | ◐ | Install `.[vision-server]` on the model host with compatible Torch/CUDA; Agent owns a subprocess only in `mode: local` |
| Browser GUI | ◐ | `pip install -e ".[gui]"`; `jiuwensymbiosis-gui --gui workbench`, default `127.0.0.1:8770`; `--list-guis` lists installed plugins |
| Voice front end | ◐ | Remote uses `.[remote,voice-io]`; ASR defaults to disabled, TTS to null; local FunASR/ChatTTS are explicit options |
| Hand-eye calibration | ◐ | `pip install -e ".[calib,piper]"` or `.[calib,so101]` |
| Actions/skills/state introspection | ✅ | `jiuwensymbiosis-actions` / `-skills` / `-state` |
| CAN link scan and naming rule | ◐ | Linux SocketCAN + USB-CAN adapter. `jiuwensymbiosis-can scan` is read-only. Piper decoding requires raw SocketCAN access ([permission checks](cli.md#can-link-scan-and-naming-jiuwensymbiosis-can), including `CAP_NET_RAW` where required). `rules` prints a udev rule. With `--output` it writes the rule to that file and prints the sudo install command, which it does not run. |
| Skill canary | ✅ | `jiuwensymbiosis-canary` |
| Trace replay | ✅ | `jiuwensymbiosis-replay` |
| Core tests | ✅ | `pip install -e ".[dev]"`; `make test-core` |
| GUI tests | ◐ | `pip install -e ".[dev,gui]"`; `make test-gui` |

`make test` defaults to core tests and requires only `.[dev]`. To run both no-hardware
suites, install `.[dev,gui]` and use `make test test-gui`. `make test-all` also includes
integration tests and requires the dependencies and environment for those tests.
The `.[gui]` extra supplies the workbench UI dependencies; other installed GUI plugins supply their own UI dependencies.

When maintaining this matrix, check these sources of truth together:

- [`env/base.py`](../../../jiuwensymbiosis/env/base.py): Capability vocabulary;
- [`api/actions.py`](../../../jiuwensymbiosis/api/actions.py): action vocabulary (`ActionSpec`);
- [`adapters/_common/capability_spec.py`](../../../jiuwensymbiosis/adapters/_common/capability_spec.py): capability→action mapping;
- [Piper Env](../../../jiuwensymbiosis/adapters/piper/env.py), [SO-101 Env](../../../jiuwensymbiosis/adapters/so101/env.py), [Cruzr Env](../../../jiuwensymbiosis/adapters/cruzr/env.py): adapter declarations;
- [`agent/config.py`](../../../jiuwensymbiosis/agent/config.py) and [`agent/builder.py`](../../../jiuwensymbiosis/agent/builder.py): execution and Rail switches;
- [`pyproject.toml`](../../../pyproject.toml): Python requirements, optional dependencies, and CLI entry points.

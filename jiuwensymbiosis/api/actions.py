# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The shared action vocabulary — what an action *is*, separately from how a body does it.

A planner (or a coding agent authoring a skill) reasons over action **names and
contracts**. If every body were free to invent both, nothing it learned on one
robot would transfer to the next, and a SKILL.md could not be written once and run
anywhere. So the vocabulary is closed and lives here, next to its siblings
``env/base.py:KNOWN_CAPABILITIES`` and ``api/state.py:KNOWN_STATE_TOKENS``:

    one action = one ActionSpec (the contract, body-agnostic) + N body implementations.

Before this module the contract was re-declared on every implementation — a mixin
wrote ``@robot_tool(desc=…, requires=…, provides=…)`` and each adapter that
overrode the method wrote it again. 20 of 39 action names carried 2–4 copies, and
they had already drifted: ``move_joint`` meant "the whole joint vector" on one body
and "one shoulder pitch value" on another. A spec cannot drift because there is
only ever one of it.

**Capability gating reads the spec, not the class.** Which capability an action
belongs to is a property of the action, so it is declared here once. That also
removes a whole failure mode: gating used to be resolved by walking the MRO for
whichever class happened to declare a ``capability`` attribute, which silently
gated every tool an adapter declared alongside its vision tools.

**Params.** A spec lists the parameter *names* a planner may use and which of them
are mandatory; the JSON Schema (types, defaults) is still derived from the
implementation's signature, where the type checker already sees it.
``implements()`` verifies at import time that an implementation accepts every
contract param — a body may add optional params of its own, never drop one.

Adding an action:
  1. Add its ``ActionSpec`` here (name, capability, params, result shape, contract).
  2. Implement it with ``@implements(THE_SPEC)`` on the adapter's Api — forwarding to
     ``api.defaults`` when the body has nothing of its own to say.
  3. Nothing else — tool emission, prompt rendering and sequence validation all
     read the resulting ``ToolMeta`` exactly as before.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from functools import wraps
from typing import Any

from jiuwensymbiosis.api.decorators import (
    MOVING_TAGS,
    ActionSpec,
    ToolMeta,
    UnknownCapability,
    schema_from_signature,
)
from jiuwensymbiosis.contracts import (
    SPATIAL_RELATIONS,
    AccessResult,
    ApproachFailure,
    ApproachResult,
    BasePoint,
    CloseEffectorResult,
    GraspFailure,
    GraspResult,
    MotionResult,
    MoveDirectionResult,
    NavigationResult,
    ObjectGeometryResult,
    PlannedMotionResult,
    SceneScanResult,
    SearchResult,
    SensingFailure,
    SimulationSnapshotResult,
    SurfaceGeometryResult,
    TargetApproachResult,
    TargetLocationResult,
)

# ``ActionSpec`` / ``UnknownCapability`` / ``MOVING_TAGS`` are defined next to ``ToolMeta`` (api/decorators.py)
# so the contract type and the carrier that holds one live together; this module is the
# vocabulary built out of them. Re-exported because that is where every reader looks.
__all__ = [
    "ACTIONS",
    "MOVING_TAGS",
    "ActionSpec",
    "ContractViolation",
    "UnknownCapability",
    "implements",
    "planner_vocabulary",
]


def _register(*specs: ActionSpec) -> dict[str, ActionSpec]:
    """Index specs by name, enforcing what a *vocabulary* entry additionally owes.

    Beyond being a valid spec (checked on construction), an entry here is read by a
    planner on bodies its author never saw, so it must also:

    * be unique by name — a duplicate would silently overwrite a contract;
    * state its ``params``, so a body that adds a parameter of its own does not
      advertise it and no plan comes to depend on something the next robot lacks;
    * declare a readable result shape when it ``produces_location`` — otherwise a plan
      could read no field off it and the sequence validator would silently stop
      checking the fields it invents.

    A one-off spec declared inline next to its single implementation owes none of these,
    which is why they live here rather than in ``ActionSpec.__post_init__``.
    """
    out: dict[str, ActionSpec] = {}
    for spec in specs:
        if spec.name in out:
            raise ValueError(f"duplicate action spec {spec.name!r}")
        if spec.params is None:
            raise ValueError(
                f"action {spec.name!r} is in the shared vocabulary but does not state its params; "
                f"declare params=(...) — or params=() when it takes none."
            )
        if spec.produces_location and not spec.result_schema().get("properties"):
            raise ValueError(
                f"action {spec.name!r} produces a location but declares no readable result shape "
                f"(result={spec.result!r}). A plan could not read any field off it, and the sequence "
                f"validator would silently stop checking the fields it invents. Declare a TypedDict."
            )
        out[spec.name] = spec
    return out


# =============================================================================
# Cartesian motion — motion.cartesian
# =============================================================================
GOTO_XYZR = ActionSpec(
    name="goto_xyzr",
    result=MotionResult | None,
    description=(
        "Move the end-effector TIP to absolute (x, y, z[, r]) in mm/deg, base frame. r is the YAW "
        "and ONLY the yaw; if omitted the current yaw is kept. The remaining tilt is chosen by "
        "orientation_policy: 'preserve' keeps the tilt the arm is already in (it only translates), "
        "'top_down' points the tool at the floor, 'grasp' uses the body's calibrated grasp tilt. "
        "Omit it and the body's configured default applies — which is NOT top_down on every robot, "
        "so ask for 'top_down' explicitly when the approach direction matters. Check this body's "
        "orientation_policy enum for the values it actually accepts; it refuses the rest. Need full "
        "control of the orientation → goto_pose. On an arm with fewer joints than the pose demands, "
        "position is enforced and orientation is best-effort."
    ),
    capability="motion.cartesian",
    # ``orientation_policy`` deliberately carries no ``param_schema`` here: its legal values are
    # per-body and come from each implementation's ``Literal[...]`` annotation, so a planner reads
    # what THIS robot accepts rather than a union no single body honours.
    params=("x", "y", "z", "r", "orientation_policy"),
    required_params=("x", "y", "z"),
    invalidates=("body.home",),
    tags=("motion",),
)

GOTO_POSE = ActionSpec(
    name="goto_pose",
    result=MotionResult | None,
    description="Move the end-effector TIP to an absolute 6-DoF pose (x, y, z in mm; rx, ry, rz in deg), "
    "base frame — the same point goto_xyzr and get_pose speak about, so a pose read from one "
    "can be commanded to the other. Use it when the ORIENTATION matters; when top-down with a "
    "yaw will do, goto_xyzr says the same thing with fewer numbers to get wrong. On an arm "
    "with fewer joints than the pose demands, position is enforced and orientation is "
    "best-effort.",
    capability="motion.cartesian",
    params=("pose",),
    required_params=("pose",),
    # The pose dict's own fields. Pinning them here is not cosmetic: the two 6-DoF bodies
    # had drifted onto different key sets (``x_mm/rx_deg`` vs ``x/rx``), so the same plan
    # crashed on one of them — and SafetyRail only ever unpacked ``x/y/z``, silently
    # skipping the bounds check on the other spelling. One contract fixes both.
    param_schema={
        "pose": {
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "mm, base frame"},
                "y": {"type": "number", "description": "mm, base frame"},
                "z": {"type": "number", "description": "mm, base frame"},
                "rx": {"type": "number", "description": "deg"},
                "ry": {"type": "number", "description": "deg"},
                "rz": {"type": "number", "description": "deg"},
            },
            "required": ["x", "y", "z", "rx", "ry", "rz"],
        }
    },
    invalidates=("body.home",),
    tags=("motion",),
)

MOVE_DIRECTION = ActionSpec(
    name="move_direction",
    result=MoveDirectionResult,
    description=(
        "Move the end-effector a relative distance in one cardinal direction. "
        "direction ∈ {forward, back, left, right, up, down} (forward=+x, left=+y, up=+z, base frame); "
        "distance_mm is a positive number of millimetres. Orientation is preserved."
    ),
    capability="motion.cartesian",
    params=("direction", "distance_mm"),
    required_params=("direction", "distance_mm"),
    invalidates=("body.home",),
    tags=("motion",),
)

GET_POSE = ActionSpec(
    name="get_pose",
    description="Get the current end-effector TIP pose in mm/deg, base frame — the same point goto_xyzr and "
    "goto_pose command, so a pose read here can be handed straight back to either.",
    capability="motion.cartesian",
    params=(),
)

GET_HOME_POSE = ActionSpec(
    name="get_home_pose",
    description="Get this robot's home-pose constants (read-only).",
    capability="motion.cartesian",
    params=(),
    planner_visible=False,  # a constant, not an observation: nothing to plan around
)

# =============================================================================
# Posture — no capability: every body owes a way back to a safe pose
# =============================================================================
HOME = ActionSpec(
    name="home",
    result=MotionResult | None,
    description=(
        "Return the body to its safe home posture, doing the minimum motion the current state "
        "needs (already home → does nothing). Always safe to call; use it to wrap up a workflow."
    ),
    capability=None,
    params=(),
    invalidates=("body.home",),
    provides=("body.home",),
    # Homing may move the body (a mobile base drives home), so positions sensed from a
    # departed standpoint do not survive it — same rule as any other motion.
    invalidates_locations=True,
    tags=("motion",),
)
# There is deliberately no second "home_safely" action. Safe homing is ONE thing a body
# owes; how much motion it takes (a 6-DoF arm folding up, a dual-arm torso straightening
# its lifter and neutralising its waist first) is implementation, not a different action.
# Two names for it only gave the planner something to get wrong — and on the one body that
# had both, ``home`` was literally ``return self.home_safely()``.

# =============================================================================
# Joint motion — motion.joint
# =============================================================================
MOVE_TOOL_POSES = ActionSpec(
    name="move_tool_poses",
    description=(
        "Plan and execute one coupled motion for all named tools of a configured joint group. "
        "poses maps each tool-frame name to [x,y,z,qw,qx,qy,qz], metres and unit quaternion, "
        "relative to the body's configured planning base_link. Provide every tool in the group. "
        "Non-group joints are held; the mobile base must be stopped. Read configured group, "
        "tool and base-frame names from this body's state. speed is a positive timing multiplier; "
        "velocity, acceleration and jerk limits take precedence. Planning success alone is not arrival."
    ),
    capability="motion.tool_pose",
    params=("group", "poses", "speed"),
    required_params=("group", "poses"),
    param_schema={
        "group": {"type": "string"},
        "poses": {
            "type": "object",
            "additionalProperties": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
        },
        "speed": {"type": "number", "exclusiveMinimum": 0},
    },
    result=PlannedMotionResult,
    invalidates=("body.home",),
    tags=("motion",),
)


MOVE_JOINT = ActionSpec(
    name="move_joint",
    description=(
        "Move joints to absolute positions. targets maps JOINT NAME to position; joints you leave "
        "out are HELD, so commanding one joint means passing one entry. Read the names from "
        "get_joint_positions or the world state — never invent one, an unknown name is refused. "
        "The unit is the body's joint_units ('deg' or 'rad'), also in the world state: do NOT "
        "assume, because the same number is a nudge in one and a large swing in the other, and "
        "when joint_units is absent the body has not stated it — prefer a Cartesian action over "
        "guessing. Joint space is for posture (raising an arm, clearing a pose); to move the "
        "end-effector somewhere use goto_xyzr / goto_pose."
    ),
    capability="motion.joint",
    params=("targets",),
    required_params=("targets",),
    param_schema={
        "targets": {
            "type": "object",
            "description": "joint name -> absolute position, in the body's joint_units",
            "additionalProperties": {"type": "number"},
        }
    },
    invalidates=("body.home",),
    tags=("motion",),
)

MOVE_NAMED_JOINT = ActionSpec(
    name="move_named_joint",
    description="Move ONE named joint to an absolute position in RADIANS — this action states its "
    "own unit in the parameter name, so it does not depend on the body's joint_units.",
    capability="motion.joint",
    params=("joint_name", "position_rad"),
    required_params=("joint_name", "position_rad"),
    invalidates=("body.home",),
    tags=("motion",),
    planner_visible=False,  # joint-level bring-up; task plans work in task space
)

GET_JOINT_POSITIONS = ActionSpec(
    name="get_joint_positions",
    description="Read the latest known joint positions, keyed by joint name, in the body's joint_units.",
    capability="motion.joint",
    params=(),
    planner_visible=False,  # diagnostic; WorldState already carries joints into the prompt
)

# =============================================================================
# End effector — grasp.parallel / grasp.suction
# =============================================================================
OPEN_GRIPPER = ActionSpec(
    name="open_gripper",
    description="Open the parallel gripper, releasing whatever is held. width_mm is a HINT: a gripper "
    "with no width control accepts it and ignores it. effector selects a configured gripper; omit only "
    "when unambiguous. Payload effects apply to that gripper. Held payloads require safe supported release.",
    capability="grasp.parallel",
    params=("width_mm", "effector"),
    result=CloseEffectorResult,
    param_schema={"effector": {"type": "string", "minLength": 1}},
    invalidates=("payload.held", "payload.clear", "payload.stowed"),
    provides=("payload.clear",),
    tags=("grasp",),
)

CLOSE_GRIPPER = ActionSpec(
    name="close_gripper",
    description="Close the parallel gripper onto the target. Call it only once the tip is at the grasp "
    "pose. A successful close command alone does not establish payload.held: measured grasp confirmation "
    "(grasp_confirmed / contact in the result, or the body's is_grasp_confirmed hook) is required — a body "
    "with no measured channel must declare trust_command_grasp. force_n is a HINT: a gripper with no force "
    "control accepts it and ignores it. effector selects a configured gripper; omit only when unambiguous. "
    "Payload preconditions and effects apply to that gripper; contact alone may remain unconfirmed.",
    capability="grasp.parallel",
    params=("force_n", "effector"),
    param_schema={"effector": {"type": "string", "minLength": 1}},
    result=CloseEffectorResult,
    requires=("payload.clear",),
    provides=("payload.held",),
    tags=("grasp",),
)

ACTIVATE_SUCTION = ActionSpec(
    name="activate_suction",
    description="Turn suction ON. Call it only once the tip is on/near the target. A successful command "
    "alone does not establish payload.held — the same measured-evidence rule as close_gripper applies.",
    capability="grasp.suction",
    params=(),
    result=CloseEffectorResult,
    requires=("payload.clear",),
    provides=("payload.held",),
    tags=("grasp",),
)

DEACTIVATE_SUCTION = ActionSpec(
    name="deactivate_suction",
    description="Turn suction OFF — releases whatever is held.",
    capability="grasp.suction",
    params=(),
    provides=("payload.clear",),
    tags=("grasp",),
)

# =============================================================================
# Camera — vision.camera (a frame grab needs a camera, NOT a detector)
# =============================================================================
GET_IMAGE = ActionSpec(
    name="get_image",
    description="Grab the latest RGB frame as a numpy HxWx3 array.",
    capability="vision.camera",
    params=(),
    planner_visible=False,  # raw pixels are not a plannable quantity
)

PIXEL_TO_BASE_XYZ = ActionSpec(
    name="pixel_to_base_xyz",
    description="Project a pixel (u, v) at a known depth to base-frame XYZ in mm. Requires a loaded calibration.",
    capability="vision.camera",
    params=("u", "v", "depth_m"),
    required_params=("u", "v", "depth_m"),
    result=BasePoint,
    produces_location=True,
    planner_visible=False,  # a lower-level primitive than the detect actions a plan should use
)

# =============================================================================
# Detection — vision.detection
# =============================================================================
GET_GRASP_INFO_SIMPLE = ActionSpec(
    name="get_grasp_info_simple",
    description=(
        "One-shot: detect object_name in the live frame and project it to base XYZ via depth + "
        "calibration, returning a ready-to-use grasp height (grasp_z) and place height (place_z) "
        "for a single gripper. Use the returned heights directly. If tip_floor_yaw_deg is returned, "
        "pass it as r to goto_xyzr when using either height."
    ),
    capability="vision.detection",
    params=("object_name",),
    required_params=("object_name",),
    result=GraspResult | GraspFailure,
    produces_location=True,
    tags=("vision",),
)

LOCATE_TARGET = ActionSpec(
    name="locate_target",
    description=(
        "Measure a visible target using RGB-D and segmentation. Returns a base-frame visible-point median "
        "in millimetres, horizontal distance in metres and bearing in radians (+left). This is not the "
        "unseen object's complete centre and does not certify graspability. reference + relation select "
        "the intended instance; absent/ambiguous/insufficient-depth observations fail explicitly. "
        "object echoes the query; detection_label and detection_score are model predictions, not verified "
        "identity. Inspect the same-frame RGB and segmentation overlay before deciding to approach."
    ),
    capability="vision.detection",
    params=("object_name", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=TargetLocationResult | SensingFailure,
    produces_location=True,
    tags=("vision",),
)

APPROACH_TARGET = ActionSpec(
    name="approach_target",
    description=(
        "Approach and face a visible target with bounded rotate/forward steps and fresh RGB-D after each "
        "step. target_distance_m is the horizontal distance from the base origin to the visible-point "
        "median, NOT surface clearance. No global routing, grasping or placement. Stops on missing/lost "
        "target, obstacles, insufficient depth, cancellation or unconfirmed stopping. Success requires "
        "goal_reached AND settled; exhausting iterations is failure."
    ),
    capability="motion.goal",
    params=("object_name", "target_distance_m", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=TargetApproachResult,
    produces_location=True,
    invalidates_locations=True,
    tags=("motion", "vision"),
)

LOCATE_FOR_GRASP = ActionSpec(
    name="locate_for_grasp",
    description=(
        "Measure a thing and return what PICKING IT UP needs: base-frame centre, width, height, "
        "near face, top, and the face normal to square up to (mm). Failure → {ok: False, reason}. "
        "Pick this over locate_for_place by what you are about to do, NOT by what the thing is — "
        "the same box is measured this way to carry it and the other way to stack onto it. "
        "Optional reference=<another object> + relation: accept ONLY the target standing in that "
        "spatial relation to the reference — use it when the task names several things of the same "
        "kind, e.g. 'the white box on the brown table' → object_name='white box', "
        "reference='brown table', relation='on'; 'the box beside the hat' → object_name='box', "
        "reference='hat', relation='beside'; 'the apple in the drawer' → object_name='apple', "
        "reference='drawer', relation='in'. relation is one of on / under / in / beside / near, read "
        "as 'object_name <relation> reference', and defaults to on. Pass reference ONLY when the "
        "task actually names one — a reference the scene does not contain fails the measurement "
        "rather than falling back to the plain search."
    ),
    capability="vision.detection",
    params=("object_name", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=ObjectGeometryResult | SensingFailure,
    produces_location=True,
    tags=("vision",),
)

LOCATE_FOR_PLACE = ActionSpec(
    name="locate_for_place",
    description=(
        "Measure a thing and return what PUTTING SOMETHING ON IT needs: the landing height "
        "surface_z_mm, the XY footprint the payload must fit inside, and the near-edge line to "
        "square the base to (mm). object_name defaults to 'table'. Failure → {ok: False, reason}. "
        "**A table, a shelf and another box all use this** — what decides it is that you are about "
        "to place, not what the thing is called. Optional reference=<another object> + relation, "
        "read the same way round as in locate_for_grasp — 'object_name <relation> reference'. So "
        "the surface WITH a cup on it is the surface UNDER the cup: object_name='table', "
        "reference='water cup', relation='under'. relation is one of on / under / in / beside / near "
        "and defaults to on."
    ),
    capability="vision.detection",
    params=("object_name", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=SurfaceGeometryResult | SensingFailure,
    produces_location=True,
    tags=("vision",),
)

ANALYZE_SCENE = ActionSpec(
    name="analyze_scene",
    description=(
        "Scan the scene for EVERY instance of object_name, returning each one's base-frame 3-D "
        "position and distance, nearest first. This is the whole-scene view a plan reads before "
        "committing — it tells you HOW MANY there are, which is what a repeat-until-clear task "
        "needs. For a single target use locate_for_grasp instead."
    ),
    capability="vision.detection",
    params=("object_name",),
    result=SceneScanResult | SensingFailure,
    tags=("vision",),
)

# =============================================================================
# Simulation observation — simulation.truth
# =============================================================================
SIM_LIST_ENTITIES = ActionSpec(
    name="sim_list_entities",
    capability="simulation.truth",
    description=(
        "List simulator logical entities (including outside the camera view). Filter by authored name query "
        "or kind; paginate using next_offset and the same snapshot_id. Categories may be unknown. This is "
        "simulation ground truth, not perception."
    ),
    params=("query", "kind", "limit", "offset", "snapshot_id"),
    result=SimulationSnapshotResult,
    tags=("simulation",),
)
SIM_GET_ROBOT_STATE = ActionSpec(
    name="sim_get_robot_state",
    capability="simulation.truth",
    description=(
        "Read simulator base position (authored root, metres), body-front yaw (radians) and actual world "
        "velocities from one physical snapshot. Reuse snapshot_id to compare with an entity at the same step; "
        "omit it for a new measurement."
    ),
    params=("snapshot_id",),
    result=SimulationSnapshotResult,
    tags=("simulation",),
)
SIM_GET_ENTITY_STATE = ActionSpec(
    name="sim_get_entity_state",
    capability="simulation.truth",
    description=(
        "Read one simulator entity by stable ID. Distinguishes authored origin, geometry bounds and center. "
        "frame is world or base (+X forward, +Y left, +Z up, rooted at the robot's authored root). "
        "Coordinates are metres; reuse snapshot_id for consistent comparisons."
    ),
    params=("entity_id", "frame", "snapshot_id"),
    required_params=("entity_id",),
    result=SimulationSnapshotResult,
    tags=("simulation",),
)
# =============================================================================
# Goal navigation — motion.goal
# =============================================================================
NAVIGATE_TO_POSE = ActionSpec(
    name="navigate_to_pose",
    capability="motion.goal",
    description=(
        "Plan and physically navigate to an exact world x_m, y_m and final body-front yaw_rad. Uses a "
        "supported-floor obstacle map and the whole robot footprint. Unreachable goals fail without moving. "
        "No hidden target substitution or retry. Completion requires goal_reached and measured settled; "
        "previous locations become stale."
    ),
    params=("x_m", "y_m", "yaw_rad"),
    required_params=("x_m", "y_m", "yaw_rad"),
    result=NavigationResult,
    invalidates_locations=True,
    tags=("motion",),
)
NAVIGATE_TO_ENTITY = ActionSpec(
    name="navigate_to_entity",
    capability="motion.goal",
    description=(
        "Navigate beside a registered static object and face its bounds center. entity_id comes from scene "
        "queries. stand_off_m is clearance from the object bounds to the conservative robot footprint, not to "
        "the object's origin. Selects a reachable perimeter goal, follows one collision-checked route, then "
        "measures arrival, facing and stopping. Does not grasp or retry automatically."
    ),
    params=("entity_id", "stand_off_m"),
    required_params=("entity_id",),
    result=NavigationResult,
    invalidates_locations=True,
    tags=("motion",),
)

# =============================================================================
# Mobile base — motion.base
# =============================================================================
NAVIGATE_RELATIVE = ActionSpec(
    name="navigate_relative",
    description=(
        "Move the base to a different PLACE: turn by dyaw_rad (+ = left) then advance dx_m metres "
        "and dy_m metres to the left in the body frame AFTER turning (REP-103). "
        "Lateral motion requires the body's supports_lateral constraint; unsupported strafe is rejected. "
        "dx_m is required "
        "because this action changes where the base stands — to only change which way it faces, "
        "use rotate_base, whose signature cannot translate at all."
    ),
    capability="motion.base",
    params=("dx_m", "dy_m", "dyaw_rad"),
    required_params=("dx_m",),
    invalidates_locations=True,
    tags=("motion",),
)

ROTATE_BASE = ActionSpec(
    name="rotate_base",
    description=(
        "Turn the base in place by dyaw_rad (+ = left): changes the HEADING only, never the "
        "position. It has no translation parameter, so it cannot drive the base away — prefer it "
        "in tight spaces, and over navigate_relative(dx_m=0, ...), where one wrong dx_m really "
        "does drive off. It still stales previously sensed positions: coordinates are base-frame, "
        "and turning moves that frame."
    ),
    capability="motion.base",
    params=("dyaw_rad",),
    required_params=("dyaw_rad",),
    invalidates_locations=True,
    tags=("motion",),
)

DRIVE_ARC = ActionSpec(
    name="drive_arc",
    description=(
        "Drive ONE constant-curvature arc: radius_m (m) and dyaw_rad (rad, + = left). Turns while "
        "advancing, so the base ends up off its original heading line."
    ),
    capability="motion.base",
    params=("radius_m", "dyaw_rad"),
    required_params=("radius_m", "dyaw_rad"),
    invalidates_locations=True,
    tags=("motion",),
    planner_visible=False,  # bring-up / calibration primitive: no perception, keep clear of obstacles
)

# =============================================================================
# Torso — motion.lift / motion.waist
# =============================================================================
SET_LIFT_POSE = ActionSpec(
    name="set_lift_pose",
    description="Set the torso lifter joints to q_lifter (absolute rad per joint).",
    capability="motion.lift",
    params=("q_lifter",),
    required_params=("q_lifter",),
    invalidates=("body.home",),
    tags=("motion",),
    planner_visible=False,  # joint-level; plans use lift_to_clearance, which knows the safe height
)

LIFT_TO_CLEARANCE = ActionSpec(
    name="lift_to_clearance",
    description=(
        "After grasping, raise the held payload to the body's preset travel clearance height and "
        "stand the torso upright, so it can be carried/turned without dragging or blocking the "
        "cameras. Refuses without moving when that height is unreachable."
    ),
    capability="motion.lift",
    params=(),
    requires=("payload.held",),
    provides=("payload.stowed",),
    invalidates=("body.home",),
    tags=("motion",),
)

TURN_WAIST = ActionSpec(
    name="turn_waist",
    description=(
        "Rotate the torso waist by delta_rad (+ = left), holding the arms' current posture. "
        "A waist yaw leaves the base frame fixed, so previously sensed base-frame positions stay valid."
    ),
    capability="motion.waist",
    params=("delta_rad",),
    required_params=("delta_rad",),
    invalidates=("body.home",),
    tags=("motion",),
)

# =============================================================================
# Approach — motion.goal
# =============================================================================
APPROACH_FOR_GRASP = ActionSpec(
    name="approach_for_grasp",
    description=(
        "Find the target and drive the base to a pose the arms can PICK IT UP from — closer than "
        "placing distance, squared to the target's own face. To go and put something ON that thing "
        "instead, use approach_for_place: the choice is what you are about to do, not what the "
        "thing is. Not in view → it sweeps in place to "
        "search; then it squares up to the SENSED bearing and closes in, re-measuring each pass "
        "until the target is centred and inside the working band, so it ends at a workable pose "
        "whether the target started ahead, left or right. On success the converged measurement is "
        "cached for the grasping step: do NOT add a separate locate before grasping. Optional "
        "reference + relation, exactly as in locate_for_grasp, to pin down WHICH one when the task "
        "names several of the same kind. On failure (object_not_found / too_close / "
        "lost_after_move / lidar_blocked / ...) the caller MUST NOT grasp anyway."
    ),
    capability="motion.goal",
    params=("object_name", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=ApproachResult | ApproachFailure,
    produces_location=True,
    invalidates_locations=True,
    tags=("motion", "vision"),
)

APPROACH_FOR_PLACE = ActionSpec(
    name="approach_for_place",
    description=(
        "Find the thing you are about to put something ON, and drive the base to within the arms' "
        "PLACING distance — further back than grasping distance (the arms must reach over its near "
        "edge), squared to that edge. To go and pick that thing UP instead, use approach_for_grasp. "
        "Not in view → it sweeps in place to search. It moves ONLY "
        "when out of reach: already within placing range means no motion at all "
        "(status=in_range). **A table, a shelf and another box all use this** — what decides it is "
        "that you are about to place. Optional reference + relation, exactly as in "
        "locate_for_place, to pin down WHICH one. Any motion stales earlier sensing, so re-run "
        "locate_for_place before placing. On failure (surface_not_found / nav_failed / ...) the "
        "caller MUST NOT place anyway."
    ),
    capability="motion.goal",
    params=("object_name", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=ApproachResult | ApproachFailure,
    produces_location=True,
    invalidates_locations=True,
    tags=("motion", "vision"),
)

SEARCH_TARGET = ActionSpec(
    name="search_target",
    description=(
        "Take one look at the current heading and report whether object_name is in view and at "
        "what BEARING (bearing_rad, + = left). It moves nothing and reports no distance — a "
        "DIRECTION, not a position, so a grasping or placing step cannot act on it. For "
        "coordinates use locate_for_grasp / locate_for_place; to actually go there use "
        "approach_for_grasp / approach_for_place. The typical use is feeding bearing_rad to "
        "rotate_base to turn towards it first. Optional reference + relation as in "
        "locate_for_grasp, though a single 2-D look can only screen the 'on' relation; any other "
        "relation is left to the metric measurement up close."
    ),
    capability="vision.search",
    params=("object_name", "reference", "relation"),
    param_schema={"relation": {"type": "string", "enum": list(SPATIAL_RELATIONS), "default": "on"}},
    result=SearchResult,
    # NOT produces_location: the result carries a bearing, no coordinate. Claiming a
    # location would let the validator accept search_target → dual_arm_grasp, which then
    # reads an empty cache and fails on the robot — a compile-time pass for a run-time bug.
    # NOT invalidates_locations either: reading one frame moves nothing.
    tags=("vision",),
)

# =============================================================================
# Coordinated two-arm grasp — motion.dual_arm (the TOPOLOGY axis: it decides which action to
# call. What the arms hold is the separate grasp.* axis, and the body says so there.)
# =============================================================================
DUAL_ARM_GRASP = ActionSpec(
    name="dual_arm_grasp",
    description=(
        "Have BOTH arms take hold of an ALREADY-DETECTED target together and confirm the grip "
        "by force. HOW they contact it is the body's own — plates clamping a face each side, a "
        "gripper per arm, a hand enveloping it — so this says nothing about what shape of object "
        "will hold; read the body's grasp.* capability for that. "
        "Does NOT detect and does NOT lift: run a detection or approach step first (omit the "
        "argument to use the most recent one), then lift_to_clearance. No detection → "
        "{ok:False, reason:'no_detection'}; no contact force → does not lift."
    ),
    capability="motion.dual_arm",
    params=("target",),
    requires=("payload.clear",),
    provides=("payload.held",),
    invalidates=("body.home",),
    consumes_location=True,
    tags=("motion",),
)

DUAL_ARM_PLACE = ActionSpec(
    name="dual_arm_place",
    description=(
        "Release a two-arm-held payload onto a sensed support surface and withdraw the arms: "
        "move over a landing point that fits, lower, release, raise. Sense the surface first "
        "(omit the arguments to use the most recent sensing); returning to a safe posture is left to home."
    ),
    capability="motion.dual_arm",
    params=("target", "surface"),
    requires=("payload.held",),
    provides=("payload.clear",),
    invalidates=("body.home",),
    consumes_location=True,
    tags=("motion",),
)


# =============================================================================
# Access — manipulation.access
# =============================================================================
OPEN_ACCESS = ActionSpec(
    name="open_access",
    description=(
        "Open a door, drawer, lid, or other barrier so a later step can reach what is behind it. "
        "object_name names the barrier, not the object inside. "
        "Requires a clear payload (payload.clear): place or release a held object before opening it. "
        "Invalidates body.home. "
        "Does not grasp and does not move the base. "
        "Call it before a grasp that reaches through the barrier. A body that does not implement this "
        "action keeps the existing fallback for weak not-seen evidence."
    ),
    capability="manipulation.access",
    params=("object_name",),
    required_params=("object_name",),
    result=AccessResult,
    requires=("payload.clear",),
    invalidates=("body.home",),
    opens_access=True,
    tags=("manipulation",),
)

CLOSE_ACCESS = ActionSpec(
    name="close_access",
    description=(
        "Close a door, drawer, or lid that was opened. object_name names the barrier. "
        "Requires a clear payload (payload.clear): place or release a held object before shutting it. "
        "Invalidates body.home. "
        "Does not grasp and does not move the base."
    ),
    capability="manipulation.access",
    params=("object_name",),
    required_params=("object_name",),
    result=AccessResult,
    requires=("payload.clear",),
    invalidates=("body.home",),
    closes_access=True,
    tags=("manipulation",),
)


ACTIONS: Mapping[str, ActionSpec] = _register(
    GOTO_XYZR,
    GOTO_POSE,
    MOVE_DIRECTION,
    GET_POSE,
    GET_HOME_POSE,
    HOME,
    MOVE_JOINT,
    MOVE_TOOL_POSES,
    MOVE_NAMED_JOINT,
    GET_JOINT_POSITIONS,
    OPEN_GRIPPER,
    CLOSE_GRIPPER,
    ACTIVATE_SUCTION,
    DEACTIVATE_SUCTION,
    GET_IMAGE,
    PIXEL_TO_BASE_XYZ,
    GET_GRASP_INFO_SIMPLE,
    LOCATE_TARGET,
    APPROACH_TARGET,
    LOCATE_FOR_GRASP,
    LOCATE_FOR_PLACE,
    ANALYZE_SCENE,
    SIM_LIST_ENTITIES,
    SIM_GET_ROBOT_STATE,
    SIM_GET_ENTITY_STATE,
    NAVIGATE_TO_POSE,
    NAVIGATE_TO_ENTITY,
    NAVIGATE_RELATIVE,
    ROTATE_BASE,
    DRIVE_ARC,
    SET_LIFT_POSE,
    LIFT_TO_CLEARANCE,
    TURN_WAIST,
    APPROACH_FOR_GRASP,
    APPROACH_FOR_PLACE,
    SEARCH_TARGET,
    DUAL_ARM_GRASP,
    DUAL_ARM_PLACE,
    OPEN_ACCESS,
    CLOSE_ACCESS,
)


class ContractViolation(TypeError):
    """An implementation's signature does not accept everything its spec promises."""


def _accepts(func: Callable[..., Any], params: Iterable[str]) -> list[str]:
    """Parameter names from ``params`` that ``func`` cannot be called with."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return []  # un-introspectable (C function / partial): trust it
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return []  # **kwargs swallows anything
    return [name for name in params if name not in sig.parameters]


def _default_effector(func):
    """Keep legacy single-gripper adapters callable; never ignore a named selector."""
    signature = inspect.signature(func)
    if "effector" in signature.parameters:
        return func

    @wraps(func)
    def invoke(*args, effector=None, **kwargs):
        if effector is not None:
            raise ValueError("This adapter has no named effector; omit effector")
        return func(*args, **kwargs)

    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def adapted(*args, **kwargs):
            return await invoke(*args, **kwargs)
    else:
        adapted = invoke
    parameters = list(signature.parameters.values())
    index = next((i for i, p in enumerate(parameters) if p.kind == p.VAR_KEYWORD), len(parameters))
    parameters.insert(index, inspect.Parameter("effector", inspect.Parameter.KEYWORD_ONLY, default=None))
    adapted.__signature__ = signature.replace(parameters=parameters)
    return adapted


def implements(spec: ActionSpec) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Bind a method as one body's implementation of ``spec``.

    The contract — name, description, capability, params, result shape, pre-conditions
    and effects — comes from the spec and cannot be extended here, not even with prose.
    That is the whole point: a contract with two authors is a contract that drifts.

    So a body has NO channel for telling the planner something about itself. If a fact
    changes what a plan should be and is true of only one robot, the action does not mean
    the same thing there — fix that at the contract (tighten the spec, or have that body
    implement a different action), never by annotating one implementation. If the fact is
    true of every robot, it belongs in the spec description and every body gets it free.
    Everything else — how the motion is produced, which joints move, what the driver does
    — is implementation, and a planner neither needs it nor should be spending attention
    on it.

    Raises:
        ContractViolation: if the signature cannot accept a parameter the spec
            promises. Raised at import time, so a mismatch can never reach the robot.
    """

    def _wrap(func: Callable[..., Any]) -> Callable[..., Any]:
        if spec is OPEN_GRIPPER or spec is CLOSE_GRIPPER:
            func = _default_effector(func)
        missing = _accepts(func, spec.params or ())
        if missing:
            raise ContractViolation(
                f"{func.__qualname__} implements action {spec.name!r} but does not accept "
                f"{missing}; the spec promises a planner may pass {list(spec.params)}. "
                f"Add the parameter (a body may ignore it) or change the spec."
            )
        # Advertise exactly the contract: types/defaults come from the signature (where the
        # type checker sees them), but a param this body added on its own stays unadvertised
        # so the planner cannot come to depend on something another body lacks. A spec that
        # states no params has no other body to protect (see ActionSpec.params) — it gets
        # the whole signature.
        schema = schema_from_signature(func)
        all_props = schema.get("properties") or {}
        props = all_props if spec.params is None else {k: v for k, v in all_props.items() if k in spec.params}
        for name, refinement in (spec.param_schema or {}).items():
            # Merged over the derived schema, and able to introduce a param the signature
            # cannot express (a ``**kwargs`` body) — ``_accepts`` above has already proved
            # this implementation can be called with it.
            props[name] = {**props.get(name, {}), **refinement}
        input_params: dict[str, Any] = {"type": "object", "properties": props}
        if spec.required_params:
            input_params["required"] = list(spec.required_params)
        # The spec goes on as-is: every contract field is read back off it, so there is
        # nothing here that could disagree with the vocabulary.
        func.__tool_meta__ = ToolMeta(spec=spec, input_params=input_params)  # type: ignore[attr-defined]
        return func

    return _wrap


def planner_vocabulary(capabilities: Iterable[str]) -> dict[str, ActionSpec]:
    """The specs a planner may use on a body with ``capabilities``.

    The gate is the spec's own capability, so this is exactly what a body advertises
    minus the bring-up / diagnostic actions.
    """
    caps = set(capabilities)
    return {
        name: spec
        for name, spec in ACTIONS.items()
        if spec.planner_visible and (spec.capability is None or spec.capability in caps)
    }

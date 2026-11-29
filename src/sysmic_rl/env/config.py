"""Configuration for the Sysmic pick-and-place task.

The robot-geometry numbers (ArmSpec grasp offsets / axes, gripper open/close angles) are calibrated once from the
unmodified robot MJCF; tests/test_env.py re-derives them and fails if the model and this file disagree.
The scene itself (robot + shelf riser + table + utensils + goal marker) is the static `mjcf/sysmic_v2_scene.xml`.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

WS_ROOT = Path(__file__).resolve().parents[3]
SCENE_XML = os.environ.get("SYSMIC_SCENE_XML", str(WS_ROOT / "mjcf" / "sysmic_v2_scene.xml"))


@dataclass(frozen=True)
class ObjectSpec:
    """Metadata for a utensil defined in the scene XML (body `obj_<name>`, origin = centre of the base bottom, +z up)."""
    name: str
    height: float
    radius: float        # largest radius of the body around its axis (handle excluded)
    extent: float        # largest horizontal distance from the axis (handle included)
    grasp_style: str     # "rim" (pinch the rim wall) | "bar" (close across a round bar lying along the object's x axis,
                         # e.g. a cutlery handle; not in the default set)
    grasp_r: float       # horizontal distance axis -> grasp point (rim wall; bar: along the object's +x)
    grasp_z: float       # height of the grasp point above the base
    wall_slope: float    # "rim": wall angle from horizontal at the grasp point (the jaws close across the wall)
    footprint_y: float   # half-width along the shelf (y) when spawned (bar: of the slot it is turned in)
    grip_half: float     # half the thickness of the gripped part along the closing direction (wall / bar)
    grasp_offset: tuple = (0.0, 0.0)   # per-object correction of the grasp point in the tool frame, m: (along the
                                       # tool axis = deeper into the jaw, along the closing axis); see env.grasp_plan


# Must match the geometry in mjcf/sysmic_v2_scene.xml (see the comment above each utensil body there).
OBJECT_SPECS = {
    #                         height  radius extent  style     grasp_r grasp_z slope  footprint_y grip_half
    "plate": ObjectSpec("plate", 0.0220, 0.0560, 0.0560, "rim", 0.0516, 0.0180, 0.960, 0.0560, 0.00135, (-0.0060, 0.0000)),
    "bowl": ObjectSpec("bowl", 0.0450, 0.0450, 0.0450, "rim", 0.0437, 0.0390, 1.571, 0.0450, 0.00135),
    "tumbler": ObjectSpec("tumbler", 0.0950, 0.0330, 0.0330, "rim", 0.0315, 0.0890, 1.529, 0.0330, 0.00125, (0.0030, 0.0000)),
    "ramekin": ObjectSpec("ramekin", 0.0400, 0.0340, 0.0340, "rim", 0.0318, 0.0340, 1.496, 0.0340, 0.00175),
}


# grasp_offset below is where the centre of a rod of this radius sits when clamped; a thinner part is gripped with its
# centre (GRASP_ROD_R - grip_half) further towards the jaw, so grasp plans shift by that much against the closing axis.
GRASP_ROD_R = 0.005


@dataclass(frozen=True)
class ArmSpec:
    side: str
    joints: tuple          # pan, shoulder, elbow, wrist_flex, wrist_roll, gripper
    finger_body: str       # body carrying the fixed finger (wrist roll link)
    jaw_body: str          # moving jaw
    grasp_offset: tuple    # grasp point in finger_body frame: where a ~1 cm object sits when clamped
    tool_axis: tuple       # approach axis in finger_body frame (along the fingers, = wrist roll axis)
    close_axis: tuple      # direction the jaw moves when closing, in finger_body frame (perpendicular to tool_axis)
    face_normal: tuple     # normal of the fixed finger's inner face (pointing into the finger), finger_body frame: the face
                           # is tilted ~29 deg to tool_axis, so a FLAT part (steep wall) must be aligned with this
    face_dist: float       # distance from grasp_offset to that face along face_normal


# Calibrated from the MJCF (meshes collide as convex hulls): a 1 cm rod 12 cm along the fingers (~1.7 cm behind the
# fingertip) rests against the fixed finger's hull at grasp_offset, and the jaw reaches it at q = 1.52
# (< gripper_close_q, so it squeezes). tool_axis = wrist-roll joint axis; close_axis = jaw motion at the grasp point.
# The grasp point is ~6 mm from the wrist-roll axis, so rolling the wrist turns the closing direction without moving
# the grasp point. The finger's inner face is not parallel to tool_axis: across the grasp point it rises 0.55 mm
# (along close_axis) per mm along the tool -> face_normal / face_dist. Verified by test_gripper_calibration_matches_config.
LEFT_ARM = ArmSpec(
    "left",
    ("arm_left_pan_joint", "arm_left_shoulder_joint", "arm_left_elbow_joint",
     "arm_left_wrist_flex_joint", "arm_left_wrist_roll_joint", "arm_left_gripper_joint"),
    "arm_left_wrist_roll_link", "arm_left_jaw_link",
    (0.120, 0.0027, 0.0047), (1.0, 0.0, 0.0), (0.0, -0.5, -0.866), (-0.482, -0.438, -0.759), 0.0042,
)
RIGHT_ARM = ArmSpec(
    "right",
    ("arm_right_pan_joint", "arm_right_shoulder_joint", "arm_right_elbow_joint",
     "arm_right_wrist_flex_joint", "arm_right_wrist_roll_joint", "arm_right_gripper_joint"),
    "arm_right_wrist_roll_link", "arm_right_jaw_link",
    (0.120, -0.0027, 0.0047), (1.0, 0.0, 0.0), (0.0, 0.5, -0.866), (-0.482, 0.438, -0.759), 0.0042,
)
ARMS = {"left": LEFT_ARM, "right": RIGHT_ARM}


@dataclass
class SceneConfig:
    scene_xml: str = SCENE_XML
    objects: tuple = ("plate", "bowl", "tumbler", "ramekin")   # all must exist in the scene XML as obj_<name>
    # N*m on the 5 arm joints of each arm (pan .. wrist_roll); sysmic_v2.xml clamps them at +-3 (actuatorfrcrange),
    # which cannot hold an outstretched arm with a utensil. Applied in the env at load; None = keep the MJCF value.
    arm_torque_limit: float | None = 11.0
    gripper_torque_limit: float | None = 6.0    # N*m on the two gripper joints (sysmic_v2.xml: +-3); None = keep;
                                                # the two-hand plate pinch slips at 3
    # --- source: the active utensil + a random number of the others start on the shelf riser (site in the scene XML),
    #     in a shuffled row along y; the rest are parked off-scene for that episode
    n_others: tuple = (0, 2)           # how many of the other utensils are on the shelf (uniform, inclusive)
    shelf_site: str = "shelf"
    shelf_min_gap: float = 0.01        # min free space between neighbouring utensils
    # --- destination table, in front of the robot: x/y/yaw re-sampled every episode, size from the XML.
    table_z: float = 0.85              # constant top-surface height (must match the table body in the XML)
    table_gap: tuple = (0.0, 0.05)     # distance of the table's nearest edge beyond the front limit
                                       # (front limit = front edge of the shelf + table_clearance)
    table_y: tuple = (-0.15, 0.15)     # table centre y
    table_yaw: tuple = (-math.pi / 2, math.pi / 2)   # covers every distinct orientation of a rectangle
    table_clearance: float = 0.005     # min gap between table and any robot geom / the shelf
    goal_margin: float = 0.005         # min distance between the placed object's footprint and the table edge
    goal_grid: float = 0.02            # spacing of the cached grid of reachable goal positions (goals sampled from it)
    goal_reach_tol: float = 0.02       # reach_tol used for that grid (the reach cloud is too sparse for less)
    # --- reachability filtering (collision-free reach cloud built at init; see env._build_reach_cloud)
    reach_check: bool = True
    reach_samples: int = 50000
    reach_tol: float = 0.02            # grasp point must be within this of a reachable sample
    reach_axis_tol: float = 0.3        # rad: sample's tool pitch must be this close to the needed one ...
    reach_heading_tol: float = 0.6     # rad: ... and its heading within this of the arm's natural heading (no flips)
    reach_ik: bool = True              # refine the cloud test with a short IK (exact point + pitch) ...
    reach_ik_tol: float = 0.005        # ... to this position error
    reach_ik_iters: int = 30


@dataclass
class TaskConfig:
    arm_mode: str = "auto"            # "left" | "right" | "auto" (random per episode)
    max_episode_steps: int = 700       # 14 s
    frame_skip: int = 10              # 10 * 2 ms = 50 Hz policy
    ema_alpha: float = 0.25
    arm_action_scale: float = 0.05    # rad / step (2.5 rad/s): self-imposed, the MJCF has no velocity limits
    gripper_action_scale: float = 0.08
    lift_action_scale: float = 0.005  # m / step (0.25 m/s)
    arm_max_lag: float = 0.15
    gripper_max_lag: float = 0.30
    lift_max_lag: float = 0.03
    # gripper angles: jaw<->finger COM distance is 0.059 m at q=-0.17 (open) and 0.035 m at q=1.75 (closed)
    gripper_open_q: float = -0.1
    gripper_close_q: float = 1.75
    arm_home: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, -0.1)
    home_noise: float = 0.05
    lift_home_range: tuple = (0.08, 0.30)   # the hands at home must clear the top of the tumbler on the shelf
    # --- grasp geometry (shared by env reward/reachability and the expert; points come from OBJECT_SPECS)
    # tool axis pitch down from horizontal per grasp style (the heading follows the arm)
    rim_pitch: float = 1.0            # sloped rims (plate); 0.9 is unreachable for ~40% of shelf spots at riser 0.725
    reach_pitch: tuple = (0.24, 0.95, 0.40, 0.25)   # bars + steep rims: (dist, pitch) near -> far, linear in between;
                                      # dist = horizontal distance of the object from the active arms' pan joints
    rim_side_slope: float = 1.2       # rad: rim walls steeper than this are pinched on the side where the wall runs along
                                      # the arm's heading (a near-vertical wall facing the arm would need the tool vertical)
    bar_yaw_jitter: float = 0.1       # rad: a bar object (cutlery) is spawned along the grasping arm's heading +- this
    # --- bimanual: these objects are ALWAYS carried with both arms, every other object with one ("rim" style only)
    bimanual_objects: tuple = ("plate",)
    bimanual_y_max: float = 0.10       # |y| limit of the object so both arms can reach it
    bimanual_rim_angle: float = 0.8    # rad: where each hand grips the rim, measured from the robot-facing point
                                       # (pi/2 = left/right sides; smaller = closer to the robot, more reach)
    # success
    place_tol_xy: float = 0.02
    place_tol_z: float = 0.015
    place_max_tilt: float = 0.35
    place_max_speed: float = 0.05
    hold_steps: int = 10
    fail_tilt: float = 1.1            # rad, terminate if object tips over this far
    lift_target: float = 0.08
    carry_clearance: float = 0.04     # object bottom above the table top / shelf while carried (expert planner and the
                                      # `subgoal_rel` observation: carry height = max(goal, shelf, object rest) + this)
    # domain randomisation
    randomize_physics: bool = True
    friction_scale: tuple = (0.7, 1.3)
    mass_scale: tuple = (0.8, 1.2)


@dataclass
class RewardConfig:
    reach: float = 1.0
    reach_scale: float = 8.0
    grasp: float = 1.0
    lift: float = 2.0
    goal: float = 3.0
    goal_scale: float = 6.0
    place: float = 2.0
    release: float = 1.0
    success: float = 1000.0          # >= max step reward / (1 - gamma): finishing must beat holding a placed object
                                     # (with 50, SAC learned to keep holding; 1000 gave the best fine-tuning)
    collision: float = 0.5
    collision_pen: float = 20.0
    collision_cap: float = 3.0
    action_rate: float = 0.002
    velocity: float = 0.0005
    fail: float = 10.0
    pay_holding_when_placed: bool = True   # False: no reach / grasp / lift reward once the object is placed (holding a
                                           # placed object then earns less than releasing it would)


@dataclass
class SysmicBotConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def to_dict(self):
        return asdict(self)

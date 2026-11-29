"""Pick-and-place Gymnasium environment for the Sysmic bimanual robot.

* The scene is the static `mjcf/sysmic_v2_scene.xml` (robot included unmodified + shelf riser + table + utensils).
* The active utensil and a random number of the others START in a row on the shelf riser (the rest are parked
  off-scene); the active one must be moved, the others are obstacles.
* It must be PLACED on the destination table in front of the robot, re-posed (x, y, yaw; fixed height) every episode.
* The plate is carried with BOTH arms (rim pinch); the bowl, tumbler and ramekin with ONE (rim pinch, the finger flat
  on the outside of the wall). "bar" grasps (across a cutlery handle) are supported for generator-built cutlery.
* Every pose is randomised in place (data.qpos / model.body_pos / model.body_quat); the model is compiled once.

Action layout (13, same as SysmicV2Env): [lift, left(5 joints + gripper), right(5 + gripper)].
"""
from __future__ import annotations

import warnings

import gymnasium as gym
import mujoco
import numpy as np

from .config import ARMS, GRASP_ROD_R, OBJECT_SPECS, SysmicBotConfig

SIDES = ("left", "right")


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _perp(v, axis):
    """Unit component of v perpendicular to the unit vector axis."""
    v = np.asarray(v, dtype=np.float64) - (np.dot(v, axis)) * axis
    return v / np.linalg.norm(v)


class SysmicBotEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # ------------------------------------------------------------------ init
    def __init__(self, cfg: SysmicBotConfig | None = None, render_mode=None):
        super().__init__()
        self.cfg = cfg or SysmicBotConfig()
        sc = self.cfg.scene
        self.render_mode = render_mode
        self._renderer = None
        self._viewer = None

        self.model = mujoco.MjModel.from_xml_path(str(sc.scene_xml))
        self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        self.model.opt.impratio = 10.0
        if sc.arm_torque_limit is not None:              # sysmic_v2.xml stays untouched; override in the compiled model
            lim = float(sc.arm_torque_limit)
            for s in SIDES:
                for n in ARMS[s].joints[:5]:
                    self.model.jnt_actfrcrange[self.model.joint(n).id] = (-lim, lim)
        if sc.gripper_torque_limit is not None:
            lim = float(sc.gripper_torque_limit)
            for s in SIDES:
                self.model.jnt_actfrcrange[self.model.joint(ARMS[s].joints[5]).id] = (-lim, lim)
        self.data = mujoco.MjData(self.model)
        self.arms = ARMS
        self.specs = OBJECT_SPECS
        self.object_names = tuple(sc.objects)
        self._init_indices()

        # episode state (defaults so the first calls work)
        self.step_count = 0
        self.sides = ("left",)
        self.side = "left"
        self.obj_name = self.object_names[0]
        self.table_center = self.model.body_pos[self.table_bid][:2].copy()
        self.table_yaw = 0.0
        self.place_z = float(sc.table_z)
        self.src_z = self.place_z
        self.fail_z = 0.1
        self.goal_pos = np.array([*self.table_center, self.place_z])
        self.target = np.zeros(13)
        self.smoothed = np.zeros(13, dtype=np.float32)
        self.ever_grasped, self.hold, self.rest_com_z = False, 0, 0.0
        self.reach_fallback = False
        self.ep_pitch = None                                          # grasp pitch of this episode (bars / steep rims)
        self._baseline_pairs = set()
        self.present = {n: True for n in self.object_names}          # which utensils are on the shelf this episode
        self._grids = {}                                              # reachable-goal grids, see _goal_grid()
        self.park_xy = [(1.5, 1.0 + 0.3 * i) for i in range(len(self.object_names))]   # off-scene spots for the rest
        self._set_active(self.obj_name, ("left",))
        self._set_home()
        mujoco.mj_forward(self.model, self.data)

        self._init_source()
        self._cloud = self._build_reach_cloud() if sc.reach_check else None
        self._compute_baseline_contacts()

        self.action_space = gym.spaces.Box(-1.0, 1.0, (13,), np.float32)
        parts = self._obs_parts()
        self.obs_layout, i = {}, 0
        for k, v in parts:
            self.obs_layout[k] = slice(i, i + len(v))
            i += len(v)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (i,), np.float32)

    def _init_indices(self):
        m, tc = self.model, self.cfg.task
        names = ["lift_joint"] + list(ARMS["left"].joints) + list(ARMS["right"].joints)
        self.q_idx = np.array([m.joint(n).qposadr[0] for n in names])
        self.dof_idx = np.array([m.joint(n).dofadr[0] for n in names])
        j2a = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.act_ids = np.array([j2a[m.joint(n).id] for n in names])
        self.lo = np.array([m.jnt_range[m.joint(n).id, 0] for n in names], dtype=np.float64)
        self.hi = np.array([m.jnt_range[m.joint(n).id, 1] for n in names], dtype=np.float64)
        a = self.act_ids[0]
        if m.actuator_ctrllimited[a]:
            c0, c1 = m.actuator_ctrlrange[a]
            self.lo[0], self.hi[0] = max(self.lo[0], c0), min(self.hi[0], c1)
        self.sl = {"left": slice(1, 7), "right": slice(7, 13)}
        scale = np.full(13, tc.arm_action_scale)
        lag = np.full(13, tc.arm_max_lag)
        scale[0], lag[0] = tc.lift_action_scale, tc.lift_max_lag
        for s in SIDES:
            scale[self.sl[s].stop - 1] = tc.gripper_action_scale
            lag[self.sl[s].stop - 1] = tc.gripper_max_lag
        self.act_scale, self.act_lag = scale, lag
        self.lift_dof = int(self.dof_idx[0])

        self.finger_bid = {s: m.body(ARMS[s].finger_body).id for s in SIDES}
        self.jaw_bid = {s: m.body(ARMS[s].jaw_body).id for s in SIDES}
        gb = m.geom_bodyid
        self.geom_arm = np.zeros(m.ngeom, dtype=np.int8)
        for code, s in enumerate(SIDES, 1):
            for b in range(m.nbody):
                if m.body(b).name.startswith(f"arm_{s}_"):
                    self.geom_arm[gb == b] = code
        self.geom_finger = {s: gb == self.finger_bid[s] for s in SIDES}
        self.geom_jaw = {s: gb == self.jaw_bid[s] for s in SIDES}
        self.geom_tip = np.zeros(m.ngeom, dtype=bool)
        for s in SIDES:
            self.geom_tip |= self.geom_finger[s] | self.geom_jaw[s]

        self.table_bid = m.body("table").id
        self.table_geom = m.geom("table_top").id
        self.table_half = m.geom_size[self.table_geom][:2].copy()
        table_geoms = gb == self.table_bid

        self.geom_obj = np.full(m.ngeom, -1, dtype=np.int16)
        self.obj_body, self.obj_qadr, self.obj_dadr = {}, {}, {}
        for i, n in enumerate(self.object_names):
            b = m.body(f"obj_{n}").id
            j = m.joint(f"obj_{n}_joint")
            self.obj_body[n], self.obj_qadr[n], self.obj_dadr[n] = b, int(j.qposadr[0]), int(j.dofadr[0])
            self.geom_obj[gb == b] = i
        # robot geoms the table must keep clear of: every collidable geom that is not world/table/utensil
        self.robot_geoms = np.where((gb != 0) & ~table_geoms & (self.geom_obj < 0)
                                    & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))[0]
        self._movable = table_geoms | (self.geom_obj >= 0)   # ignored by the reach cloud's collision filter
        self._rdata = mujoco.MjData(m)                        # scratch data for the reachability IK
        self._fric0 = m.geom_friction.copy()
        self._mass0 = m.body_mass.copy()
        self._inertia0 = m.body_inertia.copy()
        self._goal_mocap = int(m.body("goal").mocapid[0])   # visual goal marker (scene XML)

    def _init_source(self):
        """The shelf (site in the scene XML) on the static base: world-frame rectangle (cx, cy, top_z, hx, hy)."""
        m = self.model
        sid = m.site(self.cfg.scene.shelf_site).id
        (cx, cy, z), (hx, hy, _) = self.data.site_xpos[sid], m.site_size[sid]   # site centre = shelf surface
        self.shelf = (float(cx), float(cy), float(z), float(hx), float(hy))
        # the table must stay in front of the shelf (otherwise it would cover the utensils)
        self.front_x = float(cx + hx) + self.cfg.scene.table_clearance
        # fingertips may touch the shelf / base (needed to pinch a plate lying flat) without penalty
        gb = m.geom_bodyid
        self.geom_surface = (gb == m.body("base_link").id) | (np.arange(m.ngeom) == m.geom("shelf_top").id)
        # each arm's pan joint: its (tilted) axis sets the plane the arm works in, i.e. its natural tool heading
        self.pan_jid = {s: m.joint(ARMS[s].joints[0]).id for s in SIDES}
        self.pan_xy = {s: self.data.xanchor[self.pan_jid[s]][:2].copy() for s in SIDES}

    def _set_active(self, obj_name, sides):
        self.obj_name, self.sides, self.side = obj_name, tuple(sides), sides[0]
        self.active_idx = self.object_names.index(obj_name)
        self.obj_spec = self.specs[obj_name]
        self.action_mask = np.zeros(13, dtype=np.float32)
        self.action_mask[0] = 1.0
        for s in self.sides:
            self.action_mask[self.sl[s]] = 1.0

    def _set_home(self, rng=None):
        tc = self.cfg.task
        q = np.zeros(13)
        home = np.array(tc.arm_home, dtype=np.float64)
        for s in SIDES:
            h = home.copy()
            if rng is not None:
                h[:5] += rng.uniform(-tc.home_noise, tc.home_noise, 5)
            q[self.sl[s]] = h
        q[0] = rng.uniform(*tc.lift_home_range) if rng is not None else tc.lift_home_range[0]
        q = np.clip(q, self.lo, self.hi)
        self.data.qpos[self.q_idx] = q
        self.target = q.copy()
        self.data.ctrl[self.act_ids] = q

    # ---------------------------------------------------------- kinematics API
    def grasp_point(self, side=None):
        side = side or self.side
        b = self.finger_bid[side]
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ np.array(ARMS[side].grasp_offset)

    def tool_axis_world(self, side=None):
        side = side or self.side
        b = self.finger_bid[side]
        return self.data.xmat[b].reshape(3, 3) @ np.array(ARMS[side].tool_axis)

    def close_axis_world(self, side=None):
        side = side or self.side
        b = self.finger_bid[side]
        return self.data.xmat[b].reshape(3, 3) @ np.array(ARMS[side].close_axis)

    def arm_dofs(self, side): return self.dof_idx[self.sl[side]]
    def joint_pos(self): return self.data.qpos[self.q_idx].copy()
    def object_pos(self): return self.data.xpos[self.obj_body[self.obj_name]].copy()
    def object_com(self): return self.data.xipos[self.obj_body[self.obj_name]].copy()

    def object_yaw(self):
        R = self.data.xmat[self.obj_body[self.obj_name]].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def object_tilt(self):
        R = self.data.xmat[self.obj_body[self.obj_name]].reshape(3, 3)
        return float(np.arccos(np.clip(R[2, 2], -1, 1)))

    def object_speed(self):
        return float(np.linalg.norm(self.data.cvel[self.obj_body[self.obj_name]][3:]))

    # ------------------------------------------------------------ grasp plan
    def heading(self, side, p, pitch=None):
        """Horizontal unit vector the arm's tool naturally points along when its grasp point is at p.

        The shoulder/elbow/wrist-flex joints bend the arm in a plane that contains the (tilted) pan axis, and the tool
        lies in that plane. So for a given tool `pitch` the heading follows from the plane through the pan axis and p
        (pointing away from the axis). Without a pitch (or if it is impossible in that plane): from the pan axis to p.
        Uses the current lift height."""
        j = self.pan_jid[side]
        c, a = self.data.xanchor[j], self.data.xaxis[j]
        v = np.asarray(p, dtype=np.float64) - c
        if pitch is not None:
            u = v - (v @ a) * a                                   # in-plane, perpendicular to the axis, towards p
            n = np.linalg.norm(u)
            r = np.hypot(u[2], a[2])
            if n > 1e-6 and r > 1e-6 and abs(np.sin(pitch)) <= r * 0.999:
                u /= n
                phi, acs = np.arctan2(a[2], u[2]), np.arccos(-np.sin(pitch) / r)
                th = max((phi + acs, phi - acs), key=np.cos)      # tool = cos(th) u + sin(th) a, outward branch
                t = np.cos(th) * u + np.sin(th) * a
                if np.linalg.norm(t[:2]) > 1e-6:
                    return np.array([*(t[:2] / np.linalg.norm(t[:2])), 0.0])
        return np.array([*(v[:2] / np.linalg.norm(v[:2])), 0.0])

    def steep(self):
        """Steep-walled rim (bowl, tumbler, ramekin): pinched from the side with the finger's face flat on the wall."""
        return self.obj_spec.grasp_style == "rim" and self.obj_spec.wall_slope > self.cfg.task.rim_side_slope

    def _pitch(self, p=None, sides=None):
        """Grasp tool pitch. Bars and steep rims: from `reach_pitch`, steep near the arms, flatter further out, by the
        horizontal distance of p from the active arms' pan joints (rounded to 0.05 rad, so goal grids can be cached per
        pitch). With one arm the pitch at the START position is kept for the whole episode (`ep_pitch`; the object is
        held rigidly, so the hand cannot change its pitch on the way without tilting it). Others: fixed per style."""
        tc, spec = self.cfg.task, self.obj_spec
        if spec.grasp_style == "bar" or self.steep():
            if self.ep_pitch is not None:
                return self.ep_pitch
            if p is None:
                p = self.object_pos()
            d = np.mean([np.linalg.norm(np.asarray(p)[:2] - self.pan_xy[s]) for s in (sides or self.sides)])
            d0, p0, d1, p1 = tc.reach_pitch
            return round(float(np.interp(d, (d0, d1), (p0, p1))) / 0.05) * 0.05
        return tc.rim_pitch

    def aimed(self, name=None):
        """Objects whose yaw must follow the grasping arm (their grasp axis is fixed in the object): bars."""
        return self.specs[name or self.obj_name].grasp_style == "bar"

    def yaw_to_arm(self, p, side):
        """Object yaw that points its local +x (the cutlery's handle end) from p back along the arm's natural heading
        (at the grasp point)."""
        pitch = self._pitch(p, (side,))
        h = self.heading(side, p, pitch)
        for _ in range(2):                                       # the grasp point is grasp_r along +x from the origin
            q = np.asarray(p, dtype=np.float64) - self.obj_spec.grasp_r * h
            h = self.heading(side, q, pitch)
        return float(np.arctan2(-h[1], -h[0]))

    def fits_shelf(self, name, yaw, slot_half=None):
        """Does a bar object (footprint: rectangle extent x radius around its origin) turned to `yaw` lie within the
        shelf depth (centred on the shelf, as _shelf_row puts it) and within +-slot_half (default footprint_y) in y?"""
        spec = self.specs[name]
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        hx_obj, hy_obj = spec.extent * c + spec.radius * s, spec.extent * s + spec.radius * c
        return hx_obj <= self.shelf[3] - 0.002 and hy_obj <= (spec.footprint_y if slot_half is None else slot_half)

    def close_signed(self):
        """Rim grasps need the jaw on a given side of the wall (sloped: jaw outside, the thick fixed finger inside;
        steep: finger outside, flat on the wall); others are symmetric."""
        return self.obj_spec.grasp_style == "rim"

    def grasp_plan(self, obj_pos=None, sides=None, obj_yaw=None, headings=None):
        """{side: (grasp_point, tool_axis, close_axis)} for the active object with its base centre at obj_pos / yaw obj_yaw
        (default: where it is now). close_axis = direction the jaw must move when closing (perpendicular to tool_axis).

        The arms have 5 joints, so the tool heading is not free: every grasp prescribes only the tool pitch and the
        closing direction; the heading is the arm's (default: `heading()`, or `headings[side]`, e.g. the current one).
        rim    : pinch across the rim wall. Sloped walls (plate): jaw outside, closing inwards; pitch `rim_pitch`, one
                 arm at the robot-facing point of the rim, both arms `bimanual_rim_angle` either side of it (left hand
                 +y, right hand -y). Steep walls (> `rim_side_slope`: bowl, tumbler, ramekin): the fixed finger outside with
                 its face flat on the wall, the jaw inside closing outwards; pitch from `reach_pitch`, at the point
                 where that is possible with the arm's heading (see _side_radial).
        bar    : one arm, pitch from `reach_pitch`; point grasp_r along the object's +x (the bar), the jaws close
                 horizontally across it. reset() turns the object so the bar lies along the arm's heading.
        For rim grasps the closing axis is the wall normal (steep: the finger lies flat on the wall); the tool may turn
        about it, and the returned tool axis is only the nominal one (made perpendicular to it).
        Each object's `ObjectSpec.grasp_offset` then moves the point (depth along the tool, shift along the closing axis).
        Used by the reward (reach term), the observation, the reachability filter and the expert.
        """
        plan = self._grasp_plan(obj_pos, sides, obj_yaw, headings)
        depth = self.obj_spec.grasp_offset[0]                   # per-object: deeper into the jaw along the tool
        return {s: (p - self.grip_shift() * c + depth * t, t, c) for s, (p, t, c) in plan.items()}

    def grip_shift(self):
        """The plan's point is the hand's GRASP POINT, placed so the fixed finger just touches the gripped part: for a
        round part or a thin wall touched by the finger's edge the grasp point is where a GRASP_ROD_R rod's centre sits
        (shift = difference in half-thickness along the closing axis); for a steep wall (the closing axis is then the
        finger FACE normal, see face_aligned()) the face lies face_dist from the grasp point. Minus the object's
        grasp_offset[1]."""
        base = (ARMS["left"].face_dist if self.face_aligned() else GRASP_ROD_R) - self.obj_spec.grip_half
        return base - self.obj_spec.grasp_offset[1]             # per-object correction along the closing axis

    def face_aligned(self):
        """Steep rims: the finger's inner face lies flat on the wall (its normal = the plan's
        closing axis). The face is tilted ~29 deg to the tool, so along a steep wall the thickening finger would cut
        into it behind the grasp point. Sloped dish walls (plate) are pinched with the jaw's closing axis on the wall
        normal instead (the finger's edge touches; face-aligned the tool would have to point ~85 deg down)."""
        return self.steep()

    def _grasp_plan(self, obj_pos, sides, obj_yaw, headings):
        sides = tuple(sides or self.sides)
        o = self.object_pos() if obj_pos is None else np.asarray(obj_pos, dtype=np.float64)
        yaw = self.object_yaw() if obj_yaw is None else float(obj_yaw)
        spec, tc = self.obj_spec, self.cfg.task
        up = np.array([0.0, 0.0, 1.0])
        z = o[2] + spec.grasp_z

        def tool(h, pitch):
            return np.cos(pitch) * h - np.sin(pitch) * up

        pitch = self._pitch(o, sides)

        def head(s, p):
            return headings[s] if headings and s in headings else self.heading(s, p, pitch)

        if spec.grasp_style == "rim":
            if spec.wall_slope > tc.rim_side_slope:
                radials = {s: self._side_radial(s, o, z, pitch) for s in sides}
            else:
                angles = {"left": tc.bimanual_rim_angle, "right": -tc.bimanual_rim_angle} if len(sides) == 2 else {sides[0]: 0.0}
                radials = {s: np.array([-np.cos(a), np.sin(a), 0.0]) for s, a in angles.items()}   # 0 = towards the robot
            plan = {}
            for s, radial in radials.items():                       # radial: axis -> grasp point
                p = o + spec.grasp_r * radial
                p[2] = z
                inward = -np.sin(spec.wall_slope) * radial + np.cos(spec.wall_slope) * up
                t = tool(head(s, p), pitch)
                if self.steep():     # finger OUTSIDE, its face flat on the wall; the jaw closes outwards from inside
                    plan[s] = (p, t, -inward)
                else:                # jaw closes inwards from outside (the finger inside, its edge on the wall); the
                    plan[s] = (p, _perp(t, inward), inward)   # tool may turn about the normal: made perpendicular
            return plan
        if len(sides) != 1:
            raise ValueError(f"{spec.name} ({spec.grasp_style} grasp) is carried with one arm")
        s = sides[0]
        if spec.grasp_style == "bar":
            bd = np.array([np.cos(yaw), np.sin(yaw), 0.0])        # bar direction (object's local +x)
            p = o + spec.grasp_r * bd
            p[2] = z
            n = np.cross(up, bd)                                  # jaws close horizontally across the bar
            return {s: (p, _perp(tool(head(s, p), pitch), n), n)}
        raise ValueError(f"unknown grasp_style {spec.grasp_style!r}")

    def _side_radial(self, side, o, z, pitch):
        """Steep rim: unit horizontal direction axis -> grasp point where the finger's face can lie flat on the OUTER
        wall surface with the tool at the arm's heading h and `pitch` down. The face normal (into the finger = the
        outward wall normal n) is tilted out of the plane normal to the tool by phi (~29 deg, ArmSpec.face_normal):
        tool . n = -sin(phi), which gives h . radial = -(sin(phi) + sin(pitch) cos(slope)) / (cos(pitch) sin(slope))
        (vertical wall, pitch 0.85: the grasp point is ~137 deg from the heading, on the near half). Of the two
        solutions the left arm takes the one left of its heading, the right arm the one on its right: with two arms
        the hands would hold a steep dish on its left and right sides. The heading is the natural one at the grasp point
        (a fixed point, found by iteration)."""
        spec, arm = self.obj_spec, ARMS[side]
        sin_phi = -float(np.dot(arm.face_normal, arm.tool_axis)) / np.linalg.norm(arm.face_normal)
        a = spec.wall_slope
        c0 = float(np.clip(-(sin_phi + np.sin(pitch) * np.cos(a)) / (np.cos(pitch) * np.sin(a)), -1, 1))
        sgn = 1.0 if side == "left" else -1.0
        p = np.array([o[0], o[1], z])
        for _ in range(4):
            h = self.heading(side, p, pitch)
            radial = c0 * h + sgn * np.sqrt(1 - c0 ** 2) * np.cross([0.0, 0.0, 1.0], h)
            p = np.array([o[0], o[1], z]) + spec.grasp_r * radial
        return radial

    def grasp_axes(self, side, tool_now):
        """(tool_axis, close_axis) targets for an arm whose tool currently points along tool_now (heading kept)."""
        h = np.array([tool_now[0], tool_now[1], 0.0])
        n = np.linalg.norm(h)
        heads = {side: h / n} if n > 1e-3 else None
        _, t, c = self.grasp_plan(headings=heads)[side]
        return t, c

    # --------------------------------------------------------------- reachability
    def _build_reach_cloud(self):
        """Forward-kinematics samples (grasp point, tool axis, closing axis) over random lift/arm joints, keeping only
        configurations where the arm touches neither the robot, the other arm (at home) nor the shelf riser.
        Utensils and the table are ignored (they move)."""
        m, d, sc = self.model, self.data, self.cfg.scene
        rng = np.random.default_rng(0)
        saved = d.qpos.copy()
        n = sc.reach_samples
        cloud = {}
        ct, ca = m.geom_contype.copy(), m.geom_conaffinity.copy()
        m.geom_contype[self._movable], m.geom_conaffinity[self._movable] = 0, 0   # ignored anyway: skip them (faster)
        for s in SIDES:
            idx = self.q_idx[self.sl[s]][:5]
            lo, hi = self.lo[self.sl[s]][:5], self.hi[self.sl[s]][:5]
            lifts = rng.uniform(self.lo[0], self.hi[0], n)
            qs = rng.uniform(lo, hi, (n, 5))
            X, M = np.empty((n, 3)), np.empty((n, 3, 3))
            ok = np.ones(n, dtype=bool)
            code = SIDES.index(s) + 1
            b, garm = self.finger_bid[s], self.geom_arm
            d.qpos[:] = saved
            for i in range(n):
                d.qpos[self.q_idx[0]] = lifts[i]
                d.qpos[idx] = qs[i]
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                if d.ncon:
                    g = d.contact.geom[:d.ncon]
                    ok[i] = not np.any((d.contact.dist[:d.ncon] < 0) & ((garm[g[:, 0]] == code) | (garm[g[:, 1]] == code)))
                X[i], M[i] = d.xpos[b], d.xmat[b].reshape(3, 3)
            arm = ARMS[s]
            pts = X + M @ np.array(arm.grasp_offset)
            axes, closes = M @ np.array(arm.tool_axis), M @ np.array(arm.close_axis)
            cloud[s] = (pts[ok], axes[ok], lifts[ok], qs[ok], closes[ok])
        m.geom_contype[:], m.geom_conaffinity[:] = ct, ca
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return cloud

    def _axis_err(self, axes, axis):
        """Pitch difference between sampled tool axes and the planned one, plus how far the sampled heading lies outside
        a cone of `reach_heading_tol` around the planned heading (the heading follows the arm, but must not flip)."""
        pitch = np.abs(np.arcsin(np.clip(axes[:, 2], -1, 1)) - np.arcsin(np.clip(axis[2], -1, 1)))
        h = axes[:, :2] / np.maximum(np.linalg.norm(axes[:, :2], axis=1, keepdims=True), 1e-9)
        h0 = axis[:2] / max(np.linalg.norm(axis[:2]), 1e-9)
        head = np.arccos(np.clip(h @ h0, -1, 1))
        return pitch + np.maximum(0.0, head - self.cfg.scene.reach_heading_tol)

    def reachable(self, plan, sides=None):
        """Can the active arm(s) reach this grasp plan: the point and the tool pitch (heading within reach_heading_tol of
        the plan's)? The closing direction is free: the wrist roll turns about the tool axis and the grasp point sits
        ~on that axis. A quick reach-cloud test, then (reach_ik) a short IK from the best sample, which makes it exact
        (the cloud is too sparse near the edge of the reach). Collisions are not checked."""
        if self._cloud is None:
            return True
        sc = self.cfg.scene
        sides = tuple(sides or self.sides)
        cost = {}
        for s in sides:
            pt, axis = plan[s][0], plan[s][1]
            pts, axes = self._cloud[s][0], self._cloud[s][1]
            dist, ax = np.linalg.norm(pts - pt, axis=1), self._axis_err(axes, axis)
            sel = ax < sc.reach_axis_tol
            if not sel.any() or np.min(dist[sel]) > sc.reach_tol:
                return False
            cost[s] = dist + 0.1 * ax + 10.0 * (ax >= sc.reach_axis_tol)
        return self._ik_reach(plan, sides, cost) if sc.reach_ik else True

    def _ik_reach(self, plan, sides, cost):
        """Damped-least-squares IK (lift + 5 joints per arm, on a scratch MjData) for the plan's points and tool pitch,
        seeded by the cheapest cloud samples (both arms: similar lift, it is shared)."""
        m, sc, cloud = self.model, self.cfg.scene, self._cloud
        d = self._rdata
        d.qpos[:] = self.data.qpos
        q = self.joint_pos()
        i = int(np.argmin(cost[sides[0]]))
        q[0] = cloud[sides[0]][2][i]
        st = self.sl[sides[0]].start
        q[st:st + 5] = cloud[sides[0]][3][i]
        if len(sides) == 2:
            j = int(np.argmin(cost[sides[1]] + 2.0 * np.abs(cloud[sides[1]][2] - q[0])))
            st = self.sl[sides[1]].start
            q[st:st + 5] = cloud[sides[1]][3][j]
        cols = np.array([0] + [k for s in sides for k in range(self.sl[s].start, self.sl[s].start + 5)])
        dofs, lo, hi = self.dof_idx[cols], self.lo[cols], self.hi[cols]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        w = 0.2                                                   # 1 unit of tool-z error ~ 0.2 m
        for _ in range(sc.reach_ik_iters):
            d.qpos[self.q_idx] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J, err, ok = [], [], True
            for s in sides:
                b = self.finger_bid[s]
                R = d.xmat[b].reshape(3, 3)
                p, t = d.xpos[b] + R @ np.array(ARMS[s].grasp_offset), R @ np.array(ARMS[s].tool_axis)
                ep, ez = plan[s][0] - p, plan[s][1][2] - t[2]
                ok &= np.linalg.norm(ep) < sc.reach_ik_tol and abs(ez) < 0.05
                mujoco.mj_jac(m, d, jp, jr, p, b)
                J += [jp[:, dofs], w * (jr[0, dofs] * t[1] - jr[1, dofs] * t[0])[None]]   # d(t_z)/dq = (w x t)_z
                err += [ep, [w * ez]]
            if ok:
                return True
            J, err = np.vstack(J), np.concatenate(err)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(err)), err)
            dq *= min(1.0, 0.2 / max(np.max(np.abs(dq)), 1e-9))
            q[cols] = np.clip(q[cols] + dq, lo, hi)
        return False

    def seed_config(self, goals):
        """Global-IK seed: best sampled joint configuration for {side: (point, axis[, close_axis])}.

        Returns (lift, {side: q5}, err) or None. With two arms the second arm's sample is chosen
        with a similar lift (the lift joint is shared). If a close_axis is given, the wrist roll of the
        chosen sample is turned so the jaws close along it.
        """
        if self._cloud is None:
            return None
        sides = list(goals)

        def err(side):
            pts, axes = self._cloud[side][0], self._cloud[side][1]
            return np.linalg.norm(pts - goals[side][0], axis=1) + 0.10 * self._axis_err(axes, goals[side][1])

        e1 = err(sides[0])
        lifts1 = self._cloud[sides[0]][2]
        if len(sides) == 1:
            i = int(np.argmin(e1))
            return float(lifts1[i]), {sides[0]: self._roll_to(sides[0], i, goals[sides[0]])}, float(e1[i])
        e2 = err(sides[1])
        lifts2 = self._cloud[sides[1]][2]
        best = None
        for i in np.argsort(e1)[:100]:
            tot = e2 + 5.0 * np.abs(lifts2 - lifts1[i])
            j = int(np.argmin(tot))
            if best is None or e1[i] + tot[j] < best[0]:
                best = (float(e1[i] + tot[j]), int(i), j)
        _, i, j = best
        return (float(lifts1[i]), {sides[0]: self._roll_to(sides[0], i, goals[sides[0]]),
                                   sides[1]: self._roll_to(sides[1], j, goals[sides[1]])}, best[0])

    def _roll_to(self, side, i, goal):
        """Cloud sample i's 5 arm joints, with the wrist roll turned so the jaws close as the active grasp needs
        (for the sample's own tool heading). The wrist roll joint turns the finger body about its tool axis, so this
        is a pure rotation of close_axis. goal[2], if given, overrides the closing direction."""
        q5 = self._cloud[side][3][i].copy()
        a, c = self._cloud[side][1][i], self._cloud[side][4][i]
        want = goal[2] if len(goal) > 2 and goal[2] is not None else self.grasp_axes(side, a)[1]
        want = _perp(want, a)
        delta = np.arctan2(np.dot(np.cross(c, want), a), np.dot(c, want))
        if not self.close_signed():
            delta = (delta + np.pi / 2) % np.pi - np.pi / 2       # symmetric grasp: turn <= 90 deg
        k = self.sl[side].start + 4
        for dq in (delta, delta + np.pi, delta - np.pi):
            if self.lo[k] <= q5[4] + dq <= self.hi[k]:
                q5[4] += dq
                break
        return q5

    # ---------------------------------------------------------------- contacts
    def _grasp_flags(self, side):
        d = self.data
        n = d.ncon
        if n == 0:
            return False, False
        g1, g2 = d.contact.geom[:n, 0], d.contact.geom[:n, 1]
        touching = d.contact.dist[:n] < 0.001
        o1, o2 = self.geom_obj[g1] == self.active_idx, self.geom_obj[g2] == self.active_idx
        f, j = self.geom_finger[side], self.geom_jaw[side]
        fin = np.any(touching & ((o1 & f[g2]) | (o2 & f[g1])))
        jaw = np.any(touching & ((o1 & j[g2]) | (o2 & j[g1])))
        return bool(fin), bool(jaw)

    def is_grasping(self):
        """True when EVERY active arm has finger+jaw contact with the object."""
        return all(all(self._grasp_flags(s)) for s in self.sides)

    def _bad_contacts(self, ignore_baseline=True):
        """Arm contacts that are neither with the active object nor expected at rest."""
        d, gb = self.data, self.model.geom_bodyid
        n = d.ncon
        out = []
        if n == 0:
            return out
        g, dist = d.contact.geom[:n], d.contact.dist[:n]
        for i in np.where((self.geom_arm[g[:, 0]] > 0) | (self.geom_arm[g[:, 1]] > 0))[0]:
            g1, g2 = int(g[i, 0]), int(g[i, 1])
            if self.geom_obj[g1] == self.active_idx or self.geom_obj[g2] == self.active_idx:
                continue   # touching the ACTIVE utensil is wanted; the other utensils are obstacles
            # fingertips may touch the table / the source surface (needed to pinch a plate lying flat)
            for a, b in ((g1, g2), (g2, g1)):
                if self.geom_tip[a] and (b == self.table_geom or self.geom_surface[b]):
                    break
            else:
                if ignore_baseline and frozenset((int(gb[g1]), int(gb[g2]))) in self._baseline_pairs:
                    continue
                out.append(float(dist[i]))
        return out

    def _compute_baseline_contacts(self):
        """Contacts present at the home pose are mesh-overlap artefacts: don't penalise them."""
        self.reset(seed=0, options={"_baseline": True})
        gb, d = self.model.geom_bodyid, self.data
        pairs = set()
        for i in range(d.ncon):
            g1, g2 = int(d.contact.geom[i, 0]), int(d.contact.geom[i, 1])
            if (self.geom_arm[g1] > 0 or self.geom_arm[g2] > 0) and self.geom_obj[g1] < 0 and self.geom_obj[g2] < 0:
                pairs.add(frozenset((int(gb[g1]), int(gb[g2]))))
        self._baseline_pairs = pairs

    # ------------------------------------------------------------ observation
    def _obs_parts(self):
        d = self.data
        qn = 2 * (self.joint_pos() - self.lo) / (self.hi - self.lo) - 1
        qv = np.clip(d.qvel[self.dof_idx] / 5.0, -5, 5)
        gp = {s: self.grasp_point(s) for s in SIDES}
        quat = {s: d.xquat[self.finger_bid[s]] for s in SIDES}
        b = self.obj_body[self.obj_name]
        com = d.xipos[b]
        onehot = np.zeros(len(self.object_names))
        onehot[self.active_idx] = 1
        plan = self.grasp_plan()
        plan_rel = np.concatenate([plan[s][0] - gp[s] if s in plan else np.zeros(3) for s in SIDES])
        flags = np.array([f for s in SIDES for f in self._grasp_flags(s)], dtype=np.float64)
        rest = [n for n in self.object_names if n != self.obj_name]
        on_shelf = np.array([float(self.present[n]) for n in rest])
        others = np.concatenate([d.xpos[self.obj_body[n]] * self.present[n] for n in rest] or [[]])
        return [
            ("q_norm", qn), ("qvel", qv),
            ("grasp_pos", np.r_[gp["left"], gp["right"]]),
            ("grasp_quat", np.r_[quat["left"], quat["right"]]),
            ("prev_action", self.smoothed),
            ("obj_pos", d.xpos[b]), ("obj_quat", d.xquat[b]),
            ("obj_linvel", d.cvel[b][3:]), ("obj_angvel", d.cvel[b][:3]),
            ("obj_type", onehot),
            ("obj_rel_ee", np.r_[com - gp["left"], com - gp["right"]]),
            ("plan_rel", plan_rel),
            ("goal_pos", self.goal_pos), ("goal_rel_obj", self.goal_pos - d.xpos[b]),
            ("active_arm", np.array([s in self.sides for s in SIDES], dtype=np.float64)),
            ("contacts", flags),   # [left finger, left jaw, right finger, right jaw]
            ("others_pos", others),  # positions of the inactive utensils on the shelf (zeros if absent), object_names order
            ("others_present", on_shelf),   # 1 if that utensil is on the shelf this episode
            *self._stage_cues(gp, plan),
        ]

    def _stage_cues(self, gp, plan):
        """Where the task stands, from the current state only (so a learned policy has it at run time). The expert
        decides by its phase and timers, which the rest of the observation does not show; without these cues a cloned
        policy hovers after lifting and never opens the gripper on the goal.
        subgoal_rel (3): next carry waypoint minus the object position: straight up to the carry height, across to above
                         the goal, down onto it (zeros until grasped; plan_rel covers the approach).
        stage_flags (5): at_grasp_pose (hands within 1 cm of the grasp plan, not yet grasped: close), grasped,
                         at_carry_height, above_goal (xy within 3 cm), resting_at_goal (placed and still: release)."""
        tc = self.cfg.task
        pos = self.object_pos()
        d_reach = float(np.mean([np.linalg.norm(gp[s] - plan[s][0]) for s in self.sides]))
        grasped = self.is_grasping()
        z_carry = max(self.goal_pos[2], self.shelf[2], self.rest_com_z) + tc.carry_clearance
        e_xy = float(np.linalg.norm(pos[:2] - self.goal_pos[:2]))
        at_height = pos[2] >= z_carry - 0.04          # clear of the goal table (a carried object sags 1-2 cm)
        above_goal = e_xy < 0.03
        resting = (e_xy < tc.place_tol_xy and abs(pos[2] - self.goal_pos[2]) < tc.place_tol_z
                   and self.object_speed() < tc.place_max_speed)
        if not grasped and not resting:
            sub = np.zeros(3)
        elif above_goal:
            sub = self.goal_pos - pos
        elif at_height:
            sub = np.array([self.goal_pos[0], self.goal_pos[1], z_carry]) - pos
        else:
            sub = np.array([pos[0], pos[1], z_carry]) - pos
        flags = np.array([d_reach < 0.01 and not grasped, grasped, at_height, above_goal, resting], dtype=np.float64)
        return [("subgoal_rel", sub), ("stage_flags", flags)]

    def _get_obs(self):
        return np.concatenate([v for _, v in self._obs_parts()]).astype(np.float32)

    # ------------------------------------------------------------------ table
    def _place_table(self, centre, top, yaw=0.0):
        """Re-pose the static table body (top-surface centre + yaw). Legs are fixed-length visuals, nothing is resized."""
        m = self.model
        m.body_pos[self.table_bid] = [centre[0], centre[1], top]
        m.body_quat[self.table_bid] = _yaw_quat(yaw)
        mujoco.mj_kinematics(m, self.data)
        self.table_center, self.place_z, self.table_yaw = np.array(centre, dtype=np.float64), float(top), float(yaw)

    def table_to_world(self, uv):
        """Table-frame xy offset(s) -> world xy."""
        c, s = np.cos(self.table_yaw), np.sin(self.table_yaw)
        return self.table_center + np.asarray(uv) @ np.array([[c, s], [-s, c]])

    def world_to_table(self, xy):
        c, s = np.cos(self.table_yaw), np.sin(self.table_yaw)
        return (np.asarray(xy) - self.table_center) @ np.array([[c, -s], [s, c]])

    def _sample_table(self, rng):
        """Random table pose in front of the robot: (centre xy, yaw). The nearest edge is table_gap beyond front_x."""
        sc = self.cfg.scene
        yaw = float(rng.uniform(*sc.table_yaw))
        hx, hy = self.table_half
        reach_back = hx * abs(np.cos(yaw)) + hy * abs(np.sin(yaw))   # centre -> nearest edge/corner along x
        return np.array([self.front_x + rng.uniform(*sc.table_gap) + reach_back, rng.uniform(*sc.table_y)]), yaw

    def _table_collides(self, clearance=None):
        """True if the table top comes within `clearance` (default SceneConfig.table_clearance) of any robot geom.

        Uses mj_geomDistance rather than contacts: the table and base_link are both world-welded, and MuJoCo never
        generates contacts between two world-welded bodies. Note base_link is a mesh, i.e. measured as its convex hull.
        """
        m, d = self.model, self.data
        clr = self.cfg.scene.table_clearance if clearance is None else clearance
        mujoco.mj_kinematics(m, d)
        for g in self.robot_geoms:
            if mujoco.mj_geomDistance(m, d, self.table_geom, int(g), clr + 1e-3, None) < clr:
                return True
        return False

    def _goal_grid(self, name, sides):
        """World xy of goal positions (at table height, `goal_grid` spacing, in front of the shelf) where the grasp plan
        of `name` with arm(s) `sides` is reachable. Computed once per (object, arms) at a fixed lift and cached."""
        key = (name, tuple(sides), self.ep_pitch)
        if key in self._grids:
            return self._grids[key]
        sc, m, d = self.cfg.scene, self.model, self.data
        saved, prev = d.qpos[self.q_idx[0]], (self.obj_name, self.sides)
        d.qpos[self.q_idx[0]] = self.lo[0]
        mujoco.mj_kinematics(m, d)
        self._set_active(name, sides)
        g = sc.goal_grid
        xs = np.arange(self.front_x, self.front_x + 0.30, g)
        ys = np.arange(-0.40, 0.40 + 1e-9, g)
        pts, tol0 = [], sc.reach_tol
        sc.reach_tol = sc.goal_reach_tol
        for x in xs:
            for y in ys:
                p = np.array([x, y, sc.table_z])
                yaw = self.yaw_to_arm(p, sides[0]) if self.aimed() else 0.0
                if self.reachable(self.grasp_plan(p, sides, yaw), sides):
                    pts.append((x, y))
        sc.reach_tol = tol0
        self._set_active(*prev)
        d.qpos[self.q_idx[0]] = saved
        mujoco.mj_kinematics(m, d)
        self._grids[key] = np.array(pts).reshape(-1, 2)
        return self._grids[key]

    def _shelf_row(self, rng, active, bimanual, names=None):
        """{name: (world pos of base centre, yaw)} for the utensils `names` (default all): a row along the shelf (y) in
        shuffled order with random spacing. Bimanual episodes put the active utensil in a middle slot (both arms need
        small |y|)."""
        sc = self.cfg.scene
        cx, cy, z, hx, hy = self.shelf
        names = list(self.object_names if names is None else names)
        order = [names[i] for i in rng.permutation(len(names))]
        if bimanual and len(order) > 2:
            order.remove(active)
            order.insert(int(rng.integers(1, len(order))), active)
        half_w = np.array([self.specs[n].footprint_y for n in order])
        slack = 2 * hy - 2 * half_w.sum() - sc.shelf_min_gap * (len(order) + 1)
        if slack < 0:
            raise ValueError(f"Utensils {order} do not fit on the shelf ({2 * hy:.3f} m wide).")
        gaps = sc.shelf_min_gap + slack * rng.dirichlet(np.ones(len(order) + 1))
        poses, y = {}, cy - hy
        for n, w, g in zip(order, half_w, gaps):
            y += g + w
            spec = self.specs[n]
            if spec.grasp_style == "bar":            # long: centred, turned so it fits (the active one is re-aimed in reset)
                yaw = next((a for a in rng.uniform(-np.pi, np.pi, 200) if self.fits_shelf(n, a)), None)
                if yaw is None:
                    raise ValueError(f"{n} does not fit on the shelf at any yaw (footprint_y too small?)")
                x_lo = x_hi = cx
            else:
                yaw = rng.uniform(-np.pi, np.pi)
                x_lo, x_hi = cx - hx + spec.radius, cx + hx - spec.radius
            x = rng.uniform(x_lo, x_hi) if x_hi > x_lo else (x_lo + x_hi) / 2
            poses[n] = (np.array([x, y, z]), float(yaw))
            y += w
        return poses

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        opt = options or {}
        m, d, sc, tc, rng = self.model, self.data, self.cfg.scene, self.cfg.task, self.np_random
        mujoco.mj_resetData(m, d)

        name = opt.get("object") or str(rng.choice(self.object_names))
        forced = opt.get("arm")
        bimanual = name in tc.bimanual_objects
        if forced is not None and (forced == "both") != bimanual:
            raise ValueError(f"{name} is always carried with {'both arms' if bimanual else 'one arm'}; "
                             f"arm={forced!r} is not allowed (see TaskConfig.bimanual_objects).")
        self._set_active(name, ("left", "right") if bimanual else ("left",))
        self._set_home(None if opt.get("_baseline") else rng)
        mujoco.mj_forward(m, d)
        self.reach_fallback = False
        if opt.get("_baseline"):
            return self._get_obs(), {}
        spec = self.obj_spec

        # 1) the active utensil + a random number of the others in a shuffled row on the shelf (the rest are parked
        #    off-scene); the active one must be reachable by the arm(s) used
        others = [n for n in self.object_names if n != name]
        k = int(opt["n_others"]) if "n_others" in opt else int(rng.integers(sc.n_others[0], sc.n_others[1] + 1))
        k = min(max(k, 0), len(others))
        present = [name] + [others[i] for i in rng.choice(len(others), k, replace=False)]
        self.present = {n: n in present for n in self.object_names}
        found = False
        self.ep_pitch = None
        for attempt in range(100):
            poses = self._shelf_row(rng, name, bimanual, present)
            pos, yaw0 = poses[name]
            if bimanual:
                cands = [("left", "right")]
            elif forced in SIDES:
                cands = [(forced,)]
            elif tc.arm_mode == "auto":                  # the arm on the object's side first, else the other one
                cands = [("left",), ("right",)] if pos[1] >= 0 else [("right",), ("left",)]
            else:
                cands = [(tc.arm_mode,)]
            if bimanual and abs(pos[1]) > tc.bimanual_y_max:
                continue
            for sides in cands:
                self._set_active(name, sides)
                # one arm holds the object rigidly: its grasp pitch is kept all episode (only used by bars / steep
                # rims); two hands may pivot a dish in their pinches, so theirs follows the distance
                self.ep_pitch = None
                self.ep_pitch = self._pitch(pos, sides) if len(sides) == 1 else None
                if self.aimed():                         # the bar must lie along the grasping arm's heading
                    yaw0 = self.yaw_to_arm(pos, sides[0])
                    if spec.grasp_style == "bar":        # a little off the heading, and it must fit the shelf depth
                        yaw0 += rng.uniform(-tc.bar_yaw_jitter, tc.bar_yaw_jitter)
                        if not self.fits_shelf(name, yaw0):
                            continue
                    poses[name] = (pos, yaw0)
                if self.reachable(self.grasp_plan(pos, sides, yaw0), sides):
                    found = True
                    break
            if found:
                break
        if not found:
            self.reach_fallback = True
            sides = cands[0]
        self._set_active(name, sides)

        # 2) destination table in front of the robot (x, y, yaw; fixed height) + a goal on it, reachable by the
        #    same arm(s); table poses that touch the robot are rejected
        goal_ok, top = False, float(sc.table_z)
        for attempt in range(60):
            if "table_pos" in opt:
                tp = opt["table_pos"]
                c, yaw = np.array(tp[:2], dtype=float), float(opt.get("table_yaw", 0.0))
                top = float(tp[2]) if len(tp) > 2 else top
            else:
                c, yaw = self._sample_table(rng)
            self._place_table(c, top, yaw)
            if "table_pos" not in opt and self._table_collides():
                continue
            half = np.maximum(self.table_half - spec.extent - sc.goal_margin, 0.0)
            if "goal_pos" in opt or "table_pos" in opt:
                gxy = np.array(opt["goal_pos"][:2]) if "goal_pos" in opt else self.table_to_world(rng.uniform(-1, 1, 2) * half)
                goal, goal_ok = np.array([gxy[0], gxy[1], top]), True
                break
            # candidate goals: cells of the reachable-goal grid that lie on this table (then jittered and re-checked)
            grid = self._goal_grid(name, sides)
            on = grid[np.all(np.abs(self.world_to_table(grid)) <= half, axis=1)] if len(grid) else grid
            for _ in range(min(10, len(on))):
                gxy = on[rng.integers(len(on))] + rng.uniform(-0.5, 0.5, 2) * sc.goal_grid
                goal = np.array([gxy[0], gxy[1], top])
                # the object keeps its yaw while carried, except a bar: it turns with the arm's heading
                gyaw = self.yaw_to_arm(goal, sides[0]) if self.aimed() else yaw0
                if (np.all(np.abs(self.world_to_table(gxy)) <= half)
                        and self.reachable(self.grasp_plan(goal, sides, gyaw), sides)):
                    goal_ok = True
                    break
            if goal_ok:
                break
        if not goal_ok:
            self.reach_fallback = True
            warnings.warn("No reachable table pose found; using the last candidate. Shift/widen SceneConfig.table_* "
                          "(or table_z) towards the arms' reach.", RuntimeWarning, stacklevel=2)
            goal = np.array([*self.table_center, self.place_z])
        self.goal_pos = goal
        self.src_z = float(pos[2])
        self.fail_z = min(self.place_z, self.src_z) - 0.25

        # 3) physics randomisation + place the utensils
        m.geom_friction[:] = self._fric0
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inertia0
        if tc.randomize_physics:
            b = self.obj_body[name]
            gsel = self.geom_obj == self.active_idx
            m.geom_friction[gsel, 0] = self._fric0[gsel, 0] * rng.uniform(*tc.friction_scale)
            s = rng.uniform(*tc.mass_scale)
            m.body_mass[b] = self._mass0[b] * s
            m.body_inertia[b] = self._inertia0[b] * s
        for i, n in enumerate(self.object_names):
            qa = self.obj_qadr[n]
            if n in poses:
                p, oyaw = poses[n]
                d.qpos[qa:qa + 7] = [p[0], p[1], p[2] + 0.002, *_yaw_quat(oyaw)]
            else:                                    # not in this episode: parked on the floor, far from everything
                d.qpos[qa:qa + 7] = [*self.park_xy[i], 0.002, 1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(m, d)
        for _ in range(30):
            mujoco.mj_step(m, d)
        d.mocap_pos[self._goal_mocap] = self.goal_pos + np.array([0, 0, 0.03])
        self.step_count, self.hold, self.ever_grasped = 0, 0, False
        self.smoothed = np.zeros(13, dtype=np.float32)
        self.rest_com_z = float(self.object_com()[2])
        mujoco.mj_forward(m, d)
        arm = "both" if len(sides) == 2 else sides[0]
        return self._get_obs(), {"object": name, "arm": arm, "reach_fallback": self.reach_fallback}

    # ------------------------------------------------------------------- step
    def step(self, action):
        tc = self.cfg.task
        m, d = self.model, self.data
        self.step_count += 1
        raw = np.clip(np.asarray(action, dtype=np.float32), -1, 1) * self.action_mask

        prev_sm = self.smoothed.copy()
        self.smoothed = tc.ema_alpha * raw + (1 - tc.ema_alpha) * prev_sm

        prev_t = self.target.copy()
        cur = self.joint_pos()
        nxt = prev_t + self.smoothed * self.act_scale
        nxt = np.clip(nxt, cur - self.act_lag, cur + self.act_lag)
        self.target = np.clip(nxt, self.lo, self.hi)

        for sub in range(tc.frame_skip):
            a = (sub + 1) / tc.frame_skip
            d.ctrl[self.act_ids] = (1 - a) * prev_t + a * self.target
            mujoco.mj_step(m, d)

        obs = self._get_obs()
        info = self._reward_and_flags(raw, prev_sm)
        reward = info.pop("_reward")
        terminated = bool(info["success"] or info["failed"])
        truncated = bool(self.step_count >= tc.max_episode_steps) and not terminated
        info["TimeLimit.truncated"] = truncated
        info["is_success"] = info["success"]
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    def _reward_and_flags(self, raw, prev_sm):
        tc, rw = self.cfg.task, self.cfg.reward
        d = self.data
        com, pos = self.object_com(), self.object_pos()
        plan = self.grasp_plan()
        d_reach = float(np.mean([np.linalg.norm(self.grasp_point(s) - plan[s][0]) for s in self.sides]))
        flags = {s: self._grasp_flags(s) for s in self.sides}
        grasped = all(f and j for f, j in flags.values())
        touching = any(f or j for f, j in flags.values())
        self.ever_grasped |= grasped
        lift_h = com[2] - self.rest_com_z
        e_xy = float(np.linalg.norm(pos[:2] - self.goal_pos[:2]))
        e_z = float(abs(pos[2] - self.goal_pos[2]))
        e_goal = float(np.linalg.norm(pos - self.goal_pos))
        tilt, speed = self.object_tilt(), self.object_speed()
        released = not touching
        placed = (e_xy < tc.place_tol_xy and e_z < tc.place_tol_z
                  and tilt < tc.place_max_tilt and speed < tc.place_max_speed)
        self.hold = self.hold + 1 if (placed and released) else 0
        success = self.hold >= tc.hold_steps
        failed = bool(pos[2] < self.fail_z or tilt > tc.fail_tilt)

        bad = self._bad_contacts()
        pen = sum(max(0.0, -x) for x in bad)
        r_col = -min(rw.collision_cap, rw.collision * len(bad) + rw.collision_pen * pen)
        qv = d.qvel[self.dof_idx]
        terms = {
            "reach": rw.reach * (1 - np.tanh(rw.reach_scale * d_reach)),
            "grasp": rw.grasp * float(grasped),
            "lift": rw.lift * float(np.clip(lift_h / tc.lift_target, 0, 1)) * float(grasped),
            "goal": rw.goal * (1 - np.tanh(rw.goal_scale * e_goal)) * float(self.ever_grasped),
            "place": rw.place * float(placed),
            "release": rw.release * float(placed and released),
            "success": rw.success * float(success),
            "collision": r_col,
            "action_rate": -rw.action_rate * float(np.sum((raw - prev_sm) ** 2)),
            "velocity": -rw.velocity * float(np.sum(qv ** 2)),
            "fail": -rw.fail * float(failed),
        }
        if placed and not rw.pay_holding_when_placed:
            terms["reach"] = terms["grasp"] = terms["lift"] = 0.0
        return {
            "_reward": sum(terms.values()), "reward_terms": terms,
            "success": bool(success), "failed": failed, "grasped": bool(grasped), "lifted": bool(lift_h > 0.015),
            "placed": bool(placed), "released": bool(released), "err_reach": d_reach, "err_goal_xy": e_xy,
            "tilt": tilt, "n_bad_contacts": len(bad), "object": self.obj_name,
            "arm": "both" if len(self.sides) == 2 else self.side,
        }

    # ---------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
                self._cam = mujoco.MjvCamera()
                self._cam.lookat[:] = [0.3, 0, 0.8]
                self._cam.distance, self._cam.azimuth, self._cam.elevation = 1.4, 145, -25
            self._renderer.update_scene(self.data, camera=self._cam)
            return self._renderer.render()
        if self.render_mode == "human":
            import mujoco.viewer as mj_viewer     # local alias: a bare `import mujoco.viewer` would make `mujoco` local
            if self._viewer is None:
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

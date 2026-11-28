"""Collision-aware motion planning for the scripted expert (privileged: reads the full simulator state).

Everything runs on a scratch `MjData`, so planning never disturbs the simulation. Configurations are 13-vectors in the
env's joint order ([lift, left 6, right 6]). Three building blocks:

* `ik()`            damped-least-squares IK over the lift + the active arms' 5 joints, for per-arm targets given as
                    functions of the current tool axis (so "the heading follows the arm" constraints can be expressed).
* `collides()`      MuJoCo collision check of a configuration (optionally with the carried object attached to the hand).
* `plan_grasp()` / `plan_carry()` / `plan_retreat()`  the expert's three plans, each a list of waypoints that are
                    collision-free along straight joint-space segments.

Orientation model (5-joint arms cannot choose their tool heading freely): an orientation is written in the arm's
*heading frame* B(h) = [h, z x h, z], h = horizontal direction of the tool axis. Keeping the coefficients in that frame
fixed keeps the tool pitch and the jaw roll while the heading follows the arm (`heading_frame`).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


UP = np.array([0.0, 0.0, 1.0])


def heading_frame(tool):
    """[h, z x h, z] as columns, h = unit horizontal direction of `tool`."""
    h = np.array([tool[0], tool[1], 0.0])
    h /= max(np.linalg.norm(h), 1e-9)
    return np.column_stack([h, np.cross(UP, h), UP])


@dataclass
class PlannerConfig:
    pregrasp_q: float = 1.25        # gripper angle while approaching / releasing: jaw ~2.6 cm from the finger at the grasp
                                    # point (fully open, -0.1, swings the long jaw out ~90 deg into the neighbours)
    pre_dist: float = 0.06          # pre-grasp stand-off from the grasp point ...
    approaches: tuple = ("tool", "mix", "up")   # ... along these directions (tried in order)
    n_seeds: int = 40               # reach-cloud samples tried as IK seeds
    rot_weight: float = 0.25        # IK: 1 rad of orientation error ~ 0.25 m of position error
    soft_weight: float = 0.05       # IK: weight of the preferred pitch when the tool is free (rim / bar)
    damping: float = 0.02
    ik_iters: int = 200
    ik_pos_tol: float = 0.002
    ik_rot_tol: float = 0.03
    max_dq: float = 0.15            # rad (m for the lift) per IK iteration
    path_res: float = 0.05          # rad: joint-space collision-check resolution of a segment
    cart_step: float = 0.01         # m: Cartesian carry path resolution
    carry_clearance: float = 0.04   # object bottom above the table top / shelf while carried
    carry_path_tol: float = 0.02    # m: max hand position error along the carry path ...
    carry_goal_tol: float = 0.012   # ... and above the goal (placing tolerates 2 cm)
    place_drop: float = 0.004       # release this far above the table top
    retreat_dist: float = 0.05
    retreat_up: float = 0.05
    tol: float = 0.001              # penetration allowed for arm contacts
    grip_tol: float = 0.003         # penetration allowed between the fingers and the object being grasped
    obj_tol: float = 0.004          # penetration allowed between the carried object and the table / shelf


class MotionPlanner:
    def __init__(self, env, cfg: PlannerConfig | None = None):
        self.env, self.cfg = env, cfg or PlannerConfig()
        self.m = env.model
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.support = np.zeros(m.ngeom, dtype=bool)                 # table + shelf riser + robot base
        self.support[env.table_geom] = True
        self.support |= env.geom_surface
        self.carry = None
        self.why = None
        self.hit = None

    # ------------------------------------------------------------------ helpers
    def _fail(self, why):
        self.why = why              # last reason a plan failed (debugging)
        return None

    def sync(self):
        """Copy the simulator state (object poses, the inactive arm, ...) into the scratch data."""
        self.d.qpos[:] = self.env.data.qpos
        self.d.qvel[:] = 0

    def _set(self, q):
        e, d = self.env, self.d
        d.qpos[e.q_idx] = q
        if self.carry is not None:                                    # carried object follows the reference hand
            s, R_rel, p_rel = self.carry
            mujoco.mj_kinematics(self.m, d)
            b = e.finger_bid[s]
            R = d.xmat[b].reshape(3, 3)
            qa = e.obj_qadr[e.obj_name]
            d.qpos[qa:qa + 3] = d.xpos[b] + R @ p_rel
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ R_rel).flatten())
            d.qpos[qa + 3:qa + 7] = quat
        mujoco.mj_kinematics(self.m, d)

    def frame(self, q, side):
        """(grasp point, tool axis, close axis) of `side` at configuration q."""
        self._set(q)
        return self._frame(side)

    def _frame(self, side):
        e, d = self.env, self.d
        b = e.finger_bid[side]
        R = d.xmat[b].reshape(3, 3)
        arm = e.arms[side]
        return d.xpos[b] + R @ np.array(arm.grasp_offset), R @ np.array(arm.tool_axis), R @ np.array(arm.close_axis)

    def _cols(self, sides, use_lift=True):
        cols = [0] if use_lift else []
        for s in sides:
            st = self.env.sl[s].start
            cols += list(range(st, st + 5))
        return np.array(cols)

    # ------------------------------------------------------------------ IK
    def ik(self, q0, targets, use_lift=True, iters=None):
        """targets: {side: f(tool_now, close_now) -> (point, tool*, close*)}. Returns (q, ok, pos_err, rot_err)."""
        c, e, m, d = self.cfg, self.env, self.m, self.d
        sides = list(targets)
        cols = self._cols(sides, use_lift)
        dofs = e.dof_idx[cols]
        lo, hi = e.lo[cols], e.hi[cols]
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        ep = er = np.inf
        for _ in range(iters or c.ik_iters):
            self._set(q)
            mujoco.mj_comPos(m, d)
            J, err = [], []
            ep = er = 0.0
            for s in sides:
                p, t, cl = self._frame(s)
                res = targets[s](t, cl)
                tp, tt, tc = res[:3]
                soft = res[3] if len(res) > 3 else None    # preferred tool axis when the tool is otherwise free
                if tt is None and e.face_aligned():  # steep wall: align the finger's FACE normal, tool free about it
                    cl = d.xmat[e.finger_bid[s]].reshape(3, 3) @ np.array(e.arms[s].face_normal)
                mujoco.mj_jac(m, d, jp, jr, p, e.finger_bid[s])
                if np.isscalar(tc):                  # only the closing axis' tilt (its z component) is prescribed
                    J += [jp[:, dofs], c.rot_weight * (jr[0, dofs] * cl[1] - jr[1, dofs] * cl[0])[None]]
                    err += [tp - p, [c.rot_weight * (tc - cl[2])]]
                    ep = max(ep, float(np.linalg.norm(tp - p)))
                    er = max(er, abs(tc - cl[2]))
                    continue
                rot = np.cross(cl, tc) + (np.cross(t, tt) if tt is not None else 0.0)
                J += [jp[:, dofs], c.rot_weight * jr[:, dofs]]
                err += [tp - p, c.rot_weight * rot]
                if soft is not None:                 # weak pull towards the planned pitch (keeps the goal reachable)
                    J.append(c.soft_weight * (jr[0, dofs] * t[1] - jr[1, dofs] * t[0])[None])
                    err.append([c.soft_weight * (soft[2] - t[2])])
                ep = max(ep, float(np.linalg.norm(tp - p)))
                er = max(er, float(np.arccos(np.clip(cl @ tc, -1, 1))),
                         float(np.arccos(np.clip(t @ tt, -1, 1))) if tt is not None else 0.0)
            if ep < c.ik_pos_tol and er < c.ik_rot_tol:
                return q, True, ep, er
            J, err = np.vstack(J), np.concatenate(err)
            dq = J.T @ np.linalg.solve(J @ J.T + c.damping ** 2 * np.eye(len(err)), err)
            big = np.max(np.abs(dq))
            if big > c.max_dq:
                dq *= c.max_dq / big
            q[cols] = np.clip(q[cols] + dq, lo, hi)
        return q, False, ep, er

    # ------------------------------------------------------------------ collisions
    def collides(self, q, allow_obj=False):
        """True if q has a forbidden contact. Always allowed: fingertips on the table / shelf / base, pairs already
        touching at the home pose. allow_obj: the active arms' finger/jaw may touch the active object. While carrying
        (self.carry set) the carried object must clear everything but the gripping hands (and rest on the table)."""
        c, e, d = self.cfg, self.env, self.d
        self._set(q)
        mujoco.mj_collision(self.m, d)
        n = d.ncon
        if n == 0:
            return False
        gb, active = self.m.geom_bodyid, e.active_idx
        carrying = self.carry is not None
        self.hit = None
        for i in range(n):
            dist = d.contact.dist[i]
            if dist >= 0:
                continue
            g1, g2 = int(d.contact.geom[i, 0]), int(d.contact.geom[i, 1])
            arm = e.geom_arm[g1] > 0 or e.geom_arm[g2] > 0
            o1, o2 = e.geom_obj[g1] == active, e.geom_obj[g2] == active
            if not arm and not (carrying and (o1 or o2)):
                continue
            if frozenset((int(gb[g1]), int(gb[g2]))) in e._baseline_pairs:
                continue
            hit = (self.m.body(int(gb[g1])).name, self.m.body(int(gb[g2])).name)
            if (o1 and e.geom_tip[g2]) or (o2 and e.geom_tip[g1]):
                if carrying or (allow_obj and dist > -c.grip_tol):
                    continue
                self.hit = hit
                return True
            if (e.geom_tip[g1] and self.support[g2]) or (e.geom_tip[g2] and self.support[g1]):
                continue
            if carrying and not arm:                                   # carried object vs the world
                other = g2 if o1 else g1
                if self.support[other] and dist > -c.obj_tol:
                    continue
                self.hit = hit
                return True
            if dist < -c.tol:
                self.hit = hit
                return True
        return False

    def segment_free(self, qa, qb, allow_obj=False):
        n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / self.cfg.path_res)))
        return not any(self.collides(qa + (qb - qa) * k / n, allow_obj) for k in range(1, n + 1))

    # ------------------------------------------------------------------ plans
    def _approach_targets(self, back, approach="tool"):
        """Grasp-plan targets for the active object where it is now, moved `back` m away from the grasp point along the
        approach direction: "tool" = back along the tool axis, "up" = straight up, "mix" = in between."""
        e = self.env
        signed = e.close_signed()
        free_tool = e.obj_spec.grasp_style in ("rim", "bar")
        shift = e.grip_shift()
        tol = e.cfg.scene.reach_heading_tol
        h0 = {s: heading_frame(v[1])[:, 0] for s, v in e.grasp_plan().items()}     # natural headings

        def make(s):
            def f(t, cl):
                h = heading_frame(t)[:, 0]                 # follow the arm's heading, but within `tol` of the natural one
                ang = np.arccos(np.clip(h @ h0[s], -1, 1))
                if ang > tol:
                    sgn = np.sign(np.cross(h0[s], h)[2]) or 1.0
                    h = np.array([np.cos(sgn * tol), np.sin(sgn * tol)]) @ np.array([h0[s][:2], [-h0[s][1], h0[s][0]]])
                    h = np.array([h[0], h[1], 0.0])
                p, tt, tc = e.grasp_plan(headings={s: h})[s]
                if not signed and cl @ tc < 0:              # symmetric grasp: close the other way (finger on the other side)
                    p, tc = p + 2 * shift * tc, -tc
                soft = None
                if free_tool:                               # rim / bar: only the closing axis is fixed
                    tt, soft = None, tt                     # ... and the planned pitch is preferred
                d = t if tt is None else tt
                away = {"tool": -d, "up": UP, "mix": (UP - d) / np.linalg.norm(UP - d)}[approach]
                return p + back * away, tt, tc, soft
            return f
        return {s: make(s) for s in e.sides}

    def _carry_seeds(self, q_ref, targets, n=12):
        """Reach-cloud seeds for carry targets (hand positions / pitch as at q_ref, wrist roll turned to match)."""
        e, cloud = self.env, self.env._cloud
        sides = list(targets)
        self._set(q_ref)
        goal = {}
        for s in sides:
            p, t, cl = self._frame(s)
            tp, tt, tc = targets[s](t, cl)[:3]
            goal[s] = (tp, t if tt is None else tt, tc)

        def cost(s):
            pts, axes = cloud[s][0], cloud[s][1]
            return np.linalg.norm(pts - goal[s][0], axis=1) + 0.1 * np.abs(axes[:, 2] - goal[s][1][2])

        c1 = cost(sides[0])
        out = []
        for i in np.argsort(c1)[:n]:
            q = q_ref.copy()
            q[0] = cloud[sides[0]][2][i]
            q[self._cols(sides[:1], False)] = e._roll_to(sides[0], i, goal[sides[0]])
            if len(sides) == 2:
                j = int(np.argmin(cost(sides[1]) + 2.0 * np.abs(cloud[sides[1]][2] - q[0])))
                q[self._cols(sides[1:], False)] = e._roll_to(sides[1], j, goal[sides[1]])
            out.append(q)
        return out

    def _seeds(self, q_now):
        """IK seeds from the env's reach cloud, best first (pre-grasp pose, lift kept near its current value)."""
        e, c = self.env, self.cfg
        plan = e.grasp_plan()
        goals = {s: (plan[s][0] - plan[s][1] * c.pre_dist, plan[s][1]) for s in e.sides}
        sides = list(goals)
        cloud = e._cloud

        def err(s):
            pts, axes, lifts = cloud[s][0], cloud[s][1], cloud[s][2]
            return (np.linalg.norm(pts - goals[s][0], axis=1) + 0.1 * e._axis_err(axes, goals[s][1])
                    + 0.05 * np.abs(lifts - q_now[0]))

        def rolls(s, i):
            """Sample i's joints with the jaws turned right. A sign-free grasp (bar) can close either way:
            both half-turns are returned, nearest to the current roll first (the wrist housing is not symmetric)."""
            q5 = e._roll_to(s, i, goals[s])
            k = e.sl[s].start + 4
            if e.close_signed():
                return [q5]
            out = []
            for r in sorted({q5[4], q5[4] + np.pi, q5[4] - np.pi}, key=lambda r: abs(r - q_now[k])):
                if e.lo[k] <= r <= e.hi[k] and all(abs(r - o[4]) > 1.0 for o in out):
                    out.append(np.r_[q5[:4], r])
            return out

        e1 = err(sides[0])
        e2 = err(sides[1]) if len(sides) == 2 else None
        out = []
        for i in np.argsort(e1)[:c.n_seeds]:
            for q5 in rolls(sides[0], i):
                q = q_now.copy()
                q[0] = cloud[sides[0]][2][i]
                q[self._cols(sides[:1], False)] = q5                          # jaws already turned right
                if e2 is not None:
                    j = int(np.argmin(e2 + 2.0 * np.abs(cloud[sides[1]][2] - q[0])))
                    q[self._cols(sides[1:], False)] = rolls(sides[1], j)[0]
                out.append(q)
        return out

    def plan_grasp(self, q_now):
        """[..., q_pre, q_grasp] (gripper entries untouched) or None. Every joint-space segment from q_now is
        collision-free; q_pre clears the object, q_grasp may touch it with the fingers. For each IK seed the grasp pose
        is solved first, then a pre-grasp `pre_dist` away along one of the approach directions."""
        c = self.cfg
        self.sync()
        self.carry = None
        q_now = q_now.copy()
        for s in self.env.sides:                                        # plan with the gripper at the pre-grasp opening
            q_now[self.env.sl[s].stop - 1] = c.pregrasp_q
        grasp_t = self._approach_targets(0.0)
        pre_t = {a: self._approach_targets(c.pre_dist, a) for a in c.approaches}
        for seed in self._seeds(q_now):
            q_g, ok, _, _ = self.ik(seed, grasp_t)
            if not ok or self.collides(q_g, allow_obj=True):
                self.why = f"grasp pose: ik {ok} {self.hit}"
                continue
            for a in c.approaches:
                q_pre, ok, _, _ = self.ik(q_g, pre_t[a])
                if not ok or self.collides(q_pre):
                    self.why = f"pre ({a}): ik {ok} {self.hit}"
                    continue
                if not self.segment_free(q_pre, q_g, allow_obj=True):
                    self.why = f"approach ({a}): {self.hit}"
                    continue
                path = self._connect(q_now, q_pre)
                if path is not None:
                    return path + [q_g]
                self.why = f"connect: {self.hit}"
        return None

    def _connect(self, qa, qb):
        """Collision-free joint-space path qa -> qb: direct, or via raising/lowering the arms first."""
        if self.segment_free(qa, qb):
            return [qb]
        e = self.env
        for via_lift in (qa[0], qb[0], e.hi[0]):                     # fold the arms at one lift height, then move
            for frac in (0.5, 0.0):
                v = qb.copy()
                v[0] = via_lift
                v[1:] = qa[1:] + frac * (qb[1:] - qa[1:])
                w = qb.copy()
                w[0] = via_lift
                if self.segment_free(qa, v) and self.segment_free(v, w) and self.segment_free(w, qb):
                    return [p for p in (v, w) if np.max(np.abs(p - qa)) > 1e-6] + [qb]
        return None

    def attach(self):
        """Carry the active object rigidly with the first active hand (pose taken from the simulator now)."""
        e = self.env
        s = e.sides[0]
        b, ob = e.finger_bid[s], e.obj_body[e.obj_name]
        R = e.data.xmat[b].reshape(3, 3)
        self.carry = (s, R.T @ e.data.xmat[ob].reshape(3, 3), R.T @ (e.data.xpos[ob] - e.data.xpos[b]))

    def plan_carry(self, q_now, goal, z_carry=None):
        """Dense waypoints carrying the grasped object (attach() first) from where it is to rest on `goal`
        (object base centre): straight up with the lift until it clears the table and the shelf, across at that
        height, then down with the lift. Returns (waypoints, n_up, n_across) or None."""
        c, e = self.cfg, self.env
        self.sync()
        sides = list(e.sides)
        o0 = e.object_pos()
        # hand pose relative to the object, in each hand's heading frame (the object turns with the hands)
        rel = {}
        for s in sides:
            p, t, cl = self.frame(q_now, s)
            B = heading_frame(t)
            rel[s] = (B.T @ (o0 - p), B.T @ t, B.T @ cl)

        both = len(sides) == 2
        f0 = {s: self.frame(q_now, s) for s in sides}
        yaw0 = {s: np.arctan2(f0[s][1][1], f0[s][1][0]) for s in sides}
        live = {}                                                     # current tool axes (set by the IK each iteration)

        def rz(a):
            ca, sa = np.cos(a), np.sin(a)
            return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])

        def dish_yaw():
            """Two hands on one rigid dish: it turns about vertical by the hands' mean heading change."""
            d = [np.angle(np.exp(1j * (np.arctan2(live[s][1], live[s][0]) - yaw0[s]))) for s in sides if s in live]
            return float(np.mean(d)) if d else 0.0

        def targets(o):
            def make(s):
                r_o, r_t, r_c = rel[s]

                def f(t, cl):
                    if both:      # hands keep their place on the turning dish; keeping each closing axis' tilt keeps
                        live[s] = t   # the dish level (each pinch may pivot about its closing axis and twist slightly)
                        R = rz(dish_yaw())
                        return o + R @ (f0[s][0] - o0), None, float(f0[s][2][2])
                    B = heading_frame(t)     # one hand: the object turns with the hand's heading, stays upright
                    return o - B @ r_o, B @ r_t, B @ r_c
                return f
            return {s: make(s) for s in sides}

        why = []
        heights = ([z_carry] if z_carry is not None else
                   [max(goal[2], e.shelf[2], o0[2]) + c.carry_clearance + extra for extra in (0.0, 0.06, 0.12)])
        for z in heights:                                             # carry higher if the low path is blocked
            out = self._carry_path(q_now, o0, goal, z, targets)
            if out is not None:
                return out
            why.append(self.why)
        return self._fail(" | ".join(why))

    def _carry_path(self, q_now, o0, goal, z_carry, targets):
        c, e = self.cfg, self.env
        # 1) up: lift only (pure vertical motion of both hands)
        path, q = [], q_now.copy()
        dz = max(z_carry - o0[2], 0.0)
        q_up = q.copy()
        q_up[0] = q[0] + dz
        if q_up[0] > e.hi[0]:
            return self._fail("up: lift limit")
        n = max(1, int(np.ceil(dz / c.cart_step)))
        for k in range(1, n + 1):
            qk = q + (q_up - q) * k / n
            if self.collides(qk):
                return self._fail(f"up: collision {self.hit}")
            path.append(qk)
        n_up = len(path)
        # 2) across at constant height. First the configuration above the goal (IK from the lifted pose, else from
        #    reach-cloud seeds), then the straight object path between the two: every step is IK-solved starting
        #    from the joint-space interpolation of the two ends (robust near the edge of the reach)
        a, b = np.array([o0[0], o0[1], z_carry]), np.array([goal[0], goal[1], z_carry])
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / c.cart_step)))
        across, n_goal, ep = None, 0, np.inf
        for sd in [q_up] + self._carry_seeds(q_up, targets(b)):      # each collision-free pose above the goal in turn,
            q_g, ok, ep, _ = self.ik(sd, targets(b), iters=150)       # until the path across to it is clear too
            if ep > c.carry_goal_tol or self.collides(q_g):
                continue
            n_goal += 1
            across = []
            for k in range(1, n):
                f = k / n
                q, ok, ep, _ = self.ik(q_up + (q_g - q_up) * f, targets(a + (b - a) * f), iters=40)
                if ep > c.carry_path_tol or self.collides(q):
                    self.why = f"across: {'ik %.3f' % ep if ep > c.carry_path_tol else self.hit} at {k}/{n}"
                    across = None
                    break
                across.append(q.copy())
            if across is not None:
                break
        if not n_goal:
            return self._fail(f"above goal: ik {ep:.3f} {self.hit}")
        if across is None:
            return self._fail(self.why)
        path += across + [q_g.copy()]
        q = q_g
        self._smooth(path, n_up)
        n_across = len(path) - n_up
        # 3) down: lift only, until the object rests just above the table
        dz = z_carry - (goal[2] + c.place_drop)
        q_dn = q.copy()
        q_dn[0] = q[0] - dz
        if q_dn[0] < e.lo[0]:
            return self._fail("down: lift limit")
        n = max(1, int(np.ceil(dz / c.cart_step)))
        for k in range(1, n + 1):
            qk = q + (q_dn - q) * k / n
            if self.collides(qk):
                return self._fail(f"down: collision {self.hit}")
            path.append(qk)
        return path, n_up, n_across

    def _smooth(self, path, start, passes=3):
        """Moving-average the waypoints path[start:-1] in joint space (each one is IK-solved on its own, so consecutive
        ones jitter: a jerky motion). A smoothed waypoint is kept only if it is collision-free."""
        for _ in range(passes):
            for k in range(start, len(path) - 1):
                prev = path[k - 1] if k > 0 else path[k]
                cand = 0.25 * prev + 0.5 * path[k] + 0.25 * path[k + 1]
                if not self.collides(cand):
                    path[k] = cand

    def plan_retreat(self, q_now):
        """Back the open hand(s) off horizontally (along -heading: moving back along the tilted tool would lift the
        fingers into e.g. a dish wall), then up with the lift. Returns waypoints."""
        c, e = self.cfg, self.env
        self.sync()
        self.carry = None
        tg = {}
        for s in e.sides:
            p, t, cl = self.frame(q_now, s)
            tg[s] = (lambda P, T, C: (lambda t_, c_: (P, T, C)))(p - c.retreat_dist * heading_frame(t)[:, 0], t, cl)
        q, ok, ep, _ = self.ik(q_now, tg, use_lift=False)
        if ep > 0.02 or not self.segment_free(q_now, q, allow_obj=True):
            q = q_now.copy()
        q_up = q.copy()
        q_up[0] = min(e.hi[0], q[0] + c.retreat_up)
        return [q, q_up] if self.segment_free(q, q_up, allow_obj=True) else [q]

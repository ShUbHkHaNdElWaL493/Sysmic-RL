"""Privileged scripted expert used to generate demonstrations: plan (collision-aware), then track smoothly.

It reads the full simulator state and plans with `planner.MotionPlanner` (IK + MuJoCo collision checks on a scratch
copy of the scene), then follows the planned joint-space waypoints through the env's normal 13-D action interface,
so its actions are directly usable as labels for the policy. One arm or both (the plate): both arms share the lift
joint and one plan, so they close, lift, carry and release together.

Motion is smooth (it may carry food): every move follows its waypoints with a minimum-jerk timing law — speed and
acceleration start and end at zero and change continuously (bounded peak speed and acceleration), all joints move
together along a straight joint-space line between waypoints, and the move ends at rest. The gripper ramps at a bounded speed too.

Phases: PLAN -> APPROACH -> CLOSE -> CARRY (up with the lift, across, down onto the table) -> RELEASE -> RETREAT -> DONE.
A failed grasp is retried from PLAN (up to `max_attempts`); if no plan exists the expert holds still (FAIL) and the
episode times out (collect.py keeps only successful demos).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .planner import MotionPlanner, PlannerConfig

(PLAN, APPROACH, CLOSE, CARRY, RELEASE, RETREAT, DONE, FAIL) = range(8)
PHASE_NAMES = ["plan", "approach", "close", "carry", "release", "retreat", "done", "fail"]


@dataclass
class ExpertConfig:
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    # speeds as a fraction of the env's max joint speed (TaskConfig.*_action_scale), accelerations in that unit per step
    speed: float = 1.0              # free motions ...
    approach_speed: float = 0.35    # ... the last move into the grasp ...
    carry_speed: float = 0.6        # ... and while carrying
    accel: float = 0.06             # free motions reach full speed in ~17 steps (0.33 s) ...
    carry_accel: float = 0.02       # ... a carried object reaches carry_speed in 30 steps (0.6 s)
    gripper_speed: float = 0.5      # fraction of the env's max gripper speed
    settle_tol: float = 0.03        # rad (lift: /10 m): a move is finished when every joint is this close to its end
    close_steps: int = 30           # steps to close the gripper before checking the grasp
    place_settle_steps: int = 5     # steps to hold still on the table before opening
    release_steps: int = 15
    max_attempts: int = 2           # grasp attempts (re-planned from the current state)
    lost_steps: int = 8             # grasp lost this many steps while carrying -> re-plan
    settle_timeout: int = 60        # steps allowed for the joints to settle at the end of a move


class _Move:
    """Minimum-jerk motion of the joint targets through `waypoints` (13-vectors; gripper entries ignored).

    The path is the polyline through the waypoints (straight joint-space lines); progress along it follows the quintic
    s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5: speed and acceleration start and end at zero and change continuously.
    The duration keeps the peak speed <= vmax and the peak acceleration <= amax (in steps-at-full-speed units)."""

    def __init__(self, env, waypoints, vmax, amax):
        # The start is read from env.target when the move BEGINS (first use), not when it is created: the expert
        # queues several moves at once (up + across), and a move built early would start from the pre-lift pose,
        # i.e. drop back down before going across.
        self._args, self._ready = (env, waypoints, vmax, amax), False

    def _init(self):
        if self._ready:
            return
        env, waypoints, vmax, amax = self._args
        self._ready = True
        self.joints = env.action_mask > 0
        for s in env.sides:
            self.joints[env.sl[s].stop - 1] = False
        start = env.target.copy()
        pts = [start] + [np.clip(np.asarray(w, dtype=np.float64), env.lo, env.hi) for w in waypoints]
        for p in pts:                                             # only the active arms (and the lift) move
            p[~self.joints] = start[~self.joints]
        self.pts = np.array(pts)
        # segment length = steps needed at full speed (the slowest joint decides): a straight joint-space line
        d = np.abs(np.diff(self.pts, axis=0))[:, self.joints] / env.act_scale[self.joints]
        self.cum = np.r_[0.0, np.cumsum(d.max(axis=1) if d.size else np.zeros(len(pts) - 1))]
        self.total = float(self.cum[-1])
        # min-jerk peaks: speed 1.875 L/T, acceleration 5.774 L/T^2
        self.T = max(1.0, 1.875 * self.total / vmax, np.sqrt(5.774 * self.total / amax))
        self.k, self.s = 0, 0.0

    def next(self):
        """Advance one step; returns the target configuration."""
        self._init()
        self.k += 1
        tau = min(1.0, self.k / self.T)
        self.s = self.total * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)
        i = int(np.clip(np.searchsorted(self.cum, self.s, side="right") - 1, 0, len(self.pts) - 2))
        seg = self.cum[i + 1] - self.cum[i]
        f = 0.0 if seg <= 0 else min(1.0, (self.s - self.cum[i]) / seg)
        return self.pts[i] + f * (self.pts[i + 1] - self.pts[i])

    @property
    def done(self):
        self._init()
        return self.k >= self.T

    @property
    def end(self):
        self._init()
        return self.pts[-1]


class ScriptedExpert:
    def __init__(self, cfg: ExpertConfig | None = None):
        self.cfg = cfg or ExpertConfig()
        self.planner = None
        self.reset()

    def reset(self):
        self.phase, self.t, self.attempts, self.lost = PLAN, 0, 0, 0
        self.moves, self.settle_t, self.gq, self.retry = [], 0, None, False

    # ------------------------------------------------------------------ tracking
    def _action(self, env, q_des):
        """Action that brings the env's joint targets to q_des this step (inverts the env's EMA action smoothing)."""
        tc = env.cfg.task
        u = np.where(env.action_mask > 0, q_des - env.target, 0.0)
        want = u / env.act_scale
        a = (want - (1 - tc.ema_alpha) * env.smoothed) / tc.ema_alpha
        return (np.clip(a, -1, 1) * env.action_mask).astype(np.float32)

    def _gripper(self, env, q):
        """Ramp the active grippers' targets towards self.gq."""
        if self.gq is None:
            return q
        step = env.act_scale * self.cfg.gripper_speed
        for s in env.sides:
            g = env.sl[s].stop - 1
            q[g] = env.target[g] + np.clip(np.clip(self.gq, env.lo[g], env.hi[g]) - env.target[g], -step[g], step[g])
        return q

    def _start(self, phase, moves=(), gq=None):
        self.phase, self.t, self.moves, self.settle_t = phase, 0, list(moves), 0
        if gq is not None:
            self.gq = gq

    def _run(self, env, settle=True):
        """Step the current move list; returns (action, finished)."""
        q = env.target.copy()
        finished = not self.moves
        if self.moves:
            mv = self.moves[0]
            if not mv.done:
                q = mv.next()
            else:
                q = mv.end.copy()
                err = np.abs(np.where(mv.joints, mv.end - env.joint_pos(), 0.0))
                err[0] *= 10.0
                self.settle_t += 1
                if not settle or np.max(err) < self.cfg.settle_tol or self.settle_t > self.cfg.settle_timeout:
                    self.moves.pop(0)
                    self.settle_t = 0
                    finished = not self.moves
        return self._action(env, self._gripper(env, q)), finished

    def _move(self, env, pts, vmax, amax):
        return _Move(env, pts, vmax, amax)

    # ------------------------------------------------------------------ main
    def act(self, env) -> np.ndarray:
        c, tc = self.cfg, env.cfg.task
        if self.planner is None or self.planner.env is not env:
            self.planner = MotionPlanner(env, c.planner)
        pl = self.planner
        self.t += 1
        gq_open, gq_close = c.planner.pregrasp_q, tc.gripper_close_q     # open only as far as the grasp needs

        if self.phase == PLAN:
            pl.carry = None
            path = pl.plan_grasp(env.joint_pos())
            if path is None:
                self._start(FAIL)
                return self._run(env)[0]
            self.attempts += 1
            # to the pre-grasp at full speed (through any via points), then slowly into the grasp
            self._start(APPROACH, [self._move(env, path[:-1], c.speed, c.accel)], gq_open)
            self._grasp_q = path[-1]

        if self.phase == APPROACH:
            a, done = self._run(env)
            if done and self._grasp_q is not None:
                self.moves = [self._move(env, [self._grasp_q], c.approach_speed, c.accel)]
                self._grasp_q = None
            elif done:
                self._start(CLOSE, gq=gq_close)
            return a

        if self.phase == CLOSE:
            a, _ = self._run(env)
            if self.t >= c.close_steps:
                if env.is_grasping():
                    pl.attach()
                    out = pl.plan_carry(env.joint_pos(), env.goal_pos)
                    if out is None:
                        self._start(FAIL)
                    else:
                        # up + across now; the way down is re-planned above the goal from the measured object position
                        path, n_up, n_across = out
                        segs = [path[:n_up], path[n_up:n_up + n_across]]
                        self._start(CARRY, [self._move(env, sg, c.carry_speed, c.carry_accel) for sg in segs if sg])
                        self.lost, self.corrected = 0, False
                elif self.attempts < c.max_attempts:
                    self._start(RELEASE, gq=gq_open)
                    self.retry = True
                else:
                    self._start(FAIL)
            return a

        if self.phase == CARRY:
            lowering = self.corrected                        # contacts change once the object meets the table
            self.lost = 0 if (env.is_grasping() or lowering) else self.lost + 1
            if self.lost >= c.lost_steps:
                self.moves = []
                if self.attempts < c.max_attempts:
                    self._start(RELEASE, gq=gq_open)
                    self.retry = True
                else:
                    self._start(FAIL)
                return self._run(env)[0]
            a, done = self._run(env, settle=not self.corrected)
            if done and not self.corrected:
                # above the goal: correct for what the plan / tracking / grip missed, then go down onto the table
                self.corrected = True
                q = env.joint_pos()
                pl.attach()                                  # the object may have shifted in the grip since grasping
                out = pl.plan_carry(q, env.goal_pos, z_carry=env.object_pos()[2])
                if out is not None:
                    path, n_up, n_across = out
                    self.moves = [self._move(env, sg, c.carry_speed, c.carry_accel)
                                  for sg in (path[:n_up + n_across], path[n_up + n_across:]) if sg]
                else:                                        # no correction possible: just go down with the lift
                    q_dn = env.target.copy()
                    q_dn[0] -= env.object_pos()[2] - (env.goal_pos[2] + c.planner.place_drop)
                    self.moves = [self._move(env, [q_dn], c.carry_speed, c.carry_accel)]
                return a
            if done:
                self.settle_t += 1
                if self.settle_t >= c.place_settle_steps:
                    self._start(RELEASE, gq=gq_open)
                    self.retry = False
            return a

        if self.phase == RELEASE:
            a, _ = self._run(env)
            if self.t >= c.release_steps:
                self._start(RETREAT, [self._move(env, pl.plan_retreat(env.joint_pos()), c.speed, c.accel)])
            return a

        if self.phase == RETREAT:
            a, done = self._run(env)
            if done:
                if self.retry:
                    self.retry = False
                    self._start(PLAN)
                else:
                    self._start(DONE)
            return a

        return self._run(env)[0]                              # DONE / FAIL: keep still

"""Which carry height does the expert's planner choose? Per episode: shelf z, goal z, object z at grasp, the base height
max(goal, shelf, obj) + clearance and the height actually used (first plan_carry call only = the up+across height)."""
import sys, warnings, collections
warnings.simplefilter("ignore")
import numpy as np
from sysmic_rl.env import SysmicBotEnv, SysmicBotConfig
from sysmic_rl.imitation.expert import ScriptedExpert
from sysmic_rl.imitation import planner as P

N = int(sys.argv[1])
log = []
orig = P.MotionPlanner._carry_path
def wrapped(self, q_now, o0, goal, z_carry, targets):
    out = orig(self, q_now, o0, goal, z_carry, targets)
    log.append((z_carry, out is not None, float(o0[2]), float(goal[2])))
    return out
P.MotionPlanner._carry_path = wrapped
env = SysmicBotEnv(SysmicBotConfig()); ex = ScriptedExpert()
extra_c, rows = collections.Counter(), []
for ep in range(N):
    obs, info = env.reset(seed=1000 + ep); ex.reset(); log.clear()
    while True:
        obs, r, te, tr, si = env.step(ex.act(env))
        if te or tr: break
    if not log: extra_c["no carry"] += 1; continue
    base = max(log[0][3], env.shelf[2], log[0][2]) + ex.cfg.planner.carry_clearance
    first_ok = next((z for z, ok, *_ in log if ok), None)
    if first_ok is None: extra_c["carry failed"] += 1; continue
    extra = round(first_ok - base, 2); extra_c[extra] += 1
    rows.append((info["object"], env.shelf[2], log[0][3], log[0][2], base, first_ok, si["success"]))
    print(f"{info['object']:8s} shelf_z={env.shelf[2]:.3f} goal_z={log[0][3]:.3f} obj_z={log[0][2]:.3f} base={base:.3f} used={first_ok:.3f} success={si['success']}", flush=True)
print("extra height over base:", dict(extra_c))
R = np.array([r[1:6] for r in rows], float)
print("shelf_z range", R[:, 0].min(), R[:, 0].max(), "| goal_z range", R[:, 1].min(), R[:, 1].max(), "| base range", R[:, 3].min(), R[:, 3].max())

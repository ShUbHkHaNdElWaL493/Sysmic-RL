"""Last stage: for episodes that bring the object within 5 cm of the goal, how does placing / releasing fail?
Per such episode: lowest xy and z error, ever 'placed' (pose + tilt + speed criteria, gripper ignored), ever placed AND
released (no finger/jaw contact), longest run of success-condition steps (needs hold_steps), whether the gripper target
ever opened past the midpoint between closed (1.75) and pre-grasp (1.25).
  uv run python tests/diagnostics/place_diag.py <bc.zip> <episodes>      (cues models: via runs/cues/with_cues.py)"""
import sys, warnings, collections
warnings.simplefilter("ignore")
import numpy as np
from stable_baselines3 import SAC
from sysmic_rl.env import SysmicBotEnv, SysmicBotConfig

model, N = SAC.load(sys.argv[1], device="cpu"), int(sys.argv[2])
env = SysmicBotEnv(SysmicBotConfig()); tc = env.cfg.task
OPEN_MID = 0.5 * (tc.gripper_close_q + 1.25)
agg = collections.Counter(); near = 0
for ep in range(N):
    obs, info = env.reset(seed=1000 + ep)
    gmin, zmin, placed, placed_rel, streak, best, opened, grasped_near = 9, 9, 0, 0, 0, 0, 0, 0
    reached = False
    while True:
        obs, r, te, tr, si = env.step(model.predict(obs, deterministic=True)[0])
        pos = env.object_pos()
        exy = float(np.linalg.norm(pos[:2] - env.goal_pos[:2])); ez = float(abs(pos[2] - env.goal_pos[2]))
        reached |= exy < 0.05
        if reached:
            gmin, zmin = min(gmin, exy), min(zmin, ez)
            pl = exy < tc.place_tol_xy and ez < tc.place_tol_z and env.object_tilt() < tc.place_max_tilt \
                and env.object_speed() < tc.place_max_speed
            flags = [env._grasp_flags(s) for s in env.sides]
            released = not any(f or j for f, j in flags)
            placed |= pl; placed_rel |= pl and released
            streak = streak + 1 if (pl and released) else 0; best = max(best, streak)
            g = [env.target[env.sl[s].stop - 1] for s in env.sides]
            opened |= min(g) < OPEN_MID
        if te or tr: break
    if not reached: continue
    near += 1
    end = "success" if si["success"] else ("failed" if si["failed"] else "timeout")
    agg["placed (gripper ignored)"] += placed; agg["placed and released"] += placed_rel
    agg["gripper opened"] += opened; agg[f"end {end}"] += 1
    print(f"{info['object']:8s} min_xy={gmin:.3f} min_z={zmin:.3f} placed={placed} placed+released={placed_rel} "
          f"best_streak={best} gripper_opened={opened} {end}", flush=True)
print(f"\nSUMMARY {near}/{N} episodes within 5 cm:", dict(agg))

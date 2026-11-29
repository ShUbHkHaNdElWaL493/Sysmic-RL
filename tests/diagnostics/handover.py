"""Which stage can BC NOT do? The expert drives until a hand-over point, then BC drives to the end of the episode.
Hand-over points: start (BC from reset), grasped (expert phase CARRY begins), top (the up move is done, across begins),
above_goal (across done), release (expert phase RELEASE begins).
  uv run python tests/diagnostics/handover.py <bc.zip> <episodes>"""
import sys, warnings, collections
warnings.simplefilter("ignore")
import numpy as np
from stable_baselines3 import SAC
from sysmic_rl.env import SysmicBotEnv, SysmicBotConfig
from sysmic_rl.imitation.expert import ScriptedExpert, CARRY, RELEASE

model, N = SAC.load(sys.argv[1], device="cpu"), int(sys.argv[2])
env = SysmicBotEnv(SysmicBotConfig()); ex = ScriptedExpert()

def reached(point, carry_moves0):
    if point == "start": return True
    if point == "grasped": return ex.phase == CARRY
    if point == "top": return ex.phase == CARRY and carry_moves0 is not None and len(ex.moves) < carry_moves0
    if point == "above_goal": return ex.phase == CARRY and getattr(ex, "corrected", False)
    if point == "release": return ex.phase == RELEASE

res = collections.defaultdict(collections.Counter)
for point in ("start", "grasped", "top", "above_goal", "release"):
    for ep in range(N):
        obs, info = env.reset(seed=1000 + ep); ex.reset()
        bc, carry_moves0, gmin = point == "start", None, 9.0
        while True:
            if not bc:
                a = ex.act(env)
                if ex.phase == CARRY and carry_moves0 is None: carry_moves0 = len(ex.moves)
                if reached(point, carry_moves0): bc = True
            else:
                a = model.predict(obs, deterministic=True)[0]
            obs, r, te, tr, si = env.step(a)
            if bc: gmin = min(gmin, float(np.linalg.norm(env.object_pos()[:2] - env.goal_pos[:2])))
            if te or tr: break
        res[point]["handed over" if bc else "expert never got there"] += 1
        if bc:
            res[point]["success"] += int(si["success"])
            res[point]["got within 5cm of goal"] += int(gmin < 0.05)
    print(point, dict(res[point]), flush=True)

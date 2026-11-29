"""How far does a policy get? Per episode: ever grasped, max lift, min goal distance, reward-term sums, end reason."""
import sys, warnings, collections
warnings.simplefilter("ignore")
import numpy as np
from stable_baselines3 import SAC
from sysmic_rl.env import SysmicBotEnv, SysmicBotConfig
model, N = sys.argv[1], int(sys.argv[2])
env = SysmicBotEnv(SysmicBotConfig()); m = SAC.load(model, device="cpu")
rows, terms = [], collections.Counter()
for ep in range(N):
    obs, info = env.reset(seed=1000 + ep); z0 = env.object_pos()[2]
    grasped = lift = 0.0; gmin = 9; steps = 0
    while True:
        obs, r, te, tr, si = env.step(m.predict(obs, deterministic=True)[0]); steps += 1
        grasped = max(grasped, float(env.is_grasping())); lift = max(lift, env.object_pos()[2] - z0)
        gmin = min(gmin, float(np.linalg.norm(env.object_pos()[:2] - env.goal_pos[:2])))
        for k, v in si["reward_terms"].items(): terms[k] += v
        if te or tr: break
    end = "success" if si["success"] else ("failed" if si["failed"] else "timeout")
    rows.append((info["object"], grasped, lift, gmin, end, si["err_reach"]))
    print(f"{info['object']:8s} grasped={int(grasped)} max_lift={lift:.3f} min_goal_xy={gmin:.3f} final_reach_err={si['err_reach']:.3f} {end} ({steps} steps)", flush=True)
g = np.array([r[1] for r in rows]); l = np.array([r[2] for r in rows])
print(f"SUMMARY grasped {g.mean():.0%}, lifted >2cm {np.mean(l > 0.02):.0%}, within 5cm of goal {np.mean([r[3] < 0.05 for r in rows]):.0%}, ends {collections.Counter(r[4] for r in rows)}")
print("reward terms per episode:", {k: round(v / N, 1) for k, v in sorted(terms.items(), key=lambda kv: -abs(kv[1]))})

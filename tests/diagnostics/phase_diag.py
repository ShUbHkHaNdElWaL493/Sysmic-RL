"""Where does BC break? Per expert phase: how well the BC actor matches the expert's action.

  uv run python tests/diagnostics/phase_diag.py <bc_model.zip> <episodes> expert   # expert drives, BC is only queried
  uv run python tests/diagnostics/phase_diag.py <bc_model.zip> <episodes> bc       # BC drives, the expert labels (as in DAgger)

Mode "expert" measures BC on its own training distribution: a high error in a phase there means the observation does
not determine the expert's action in that phase (averaging), not compounding error. Per phase it prints the BC-vs-expert
MSE over the active action dims, R^2 = 1 - MSE / var(expert action), and |target - joint_pos| in action units (the env's
joint target is not in the observation, but the expert's action depends on it).
Mode "bc" additionally prints how far BC gets: time per expert phase and the expert phase at the episode's end.
"""
import collections
import sys
import warnings

warnings.simplefilter("ignore")
import numpy as np
from stable_baselines3 import SAC

from sysmic_rl.env import SysmicBotConfig, SysmicBotEnv
from sysmic_rl.imitation.expert import PHASE_NAMES, ScriptedExpert

path, N, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
env = SysmicBotEnv(SysmicBotConfig())
model = SAC.load(path, device="cpu")
expert = ScriptedExpert()

err = collections.defaultdict(list)     # phase -> per-step squared error (mean over active dims)
err_grip = collections.defaultdict(list)
acts = collections.defaultdict(list)    # phase -> expert actions (active dims zeroed elsewhere)
gap = collections.defaultdict(list)     # phase -> mean |target - q| / act_scale over active joints
steps_in = collections.Counter()
end_phase, max_phase, outcomes = collections.Counter(), collections.Counter(), collections.Counter()

for ep in range(N):
    obs, info = env.reset(seed=1000 + ep)
    expert.reset()
    reached = 0
    while True:
        a_exp = expert.act(env)
        ph = expert.phase
        a_bc = model.predict(obs, deterministic=True)[0]
        mask = env.action_mask > 0
        grip = np.zeros(13, bool)
        for s in env.sides:
            grip[env.sl[s].stop - 1] = True
        d2 = (a_bc - a_exp) ** 2
        err[ph].append(d2[mask & ~grip].mean())
        err_grip[ph].append(d2[grip].mean())
        acts[ph].append(np.where(mask & ~grip, a_exp, np.nan))
        gap[ph].append(np.mean(np.abs(env.target - env.joint_pos())[mask] / env.act_scale[mask]))
        steps_in[ph] += 1
        if ph not in (6, 7):                                     # done / fail are not progress
            reached = max(reached, ph)
        obs, r, te, tr, si = env.step(a_exp if mode == "expert" else a_bc)
        if te or tr:
            break
    end_phase[PHASE_NAMES[ph]] += 1
    max_phase[PHASE_NAMES[reached]] += 1
    outcomes["success" if si["success"] else ("failed" if si["failed"] else "timeout")] += 1
    print(f"[{ep + 1}/{N}] {info['object']:8s} end phase {PHASE_NAMES[ph]:8s} furthest {PHASE_NAMES[reached]:8s} "
          f"{outcomes.most_common()}", flush=True)

print(f"\nMODE {mode}  model {path}  episodes {N}  outcomes {dict(outcomes)}")
print(f"{'phase':9s} {'steps':>7s} {'arm MSE':>8s} {'arm R2':>7s} {'grip MSE':>9s} {'|tgt-q|':>8s}")
for ph in sorted(steps_in):
    A = np.array(acts[ph])
    var = np.nanmean(np.nanvar(A, axis=0)) if len(A) > 1 else np.nan
    mse = float(np.mean(err[ph]))
    print(f"{PHASE_NAMES[ph]:9s} {steps_in[ph]:7d} {mse:8.4f} {1 - mse / var if var > 0 else np.nan:7.2f} "
          f"{np.mean(err_grip[ph]):9.4f} {np.mean(gap[ph]):8.3f}")
if mode == "bc":
    print("episode ends in expert phase:", dict(end_phase))
    print("furthest expert phase reached:", dict(max_phase))

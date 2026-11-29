"""HDF5 demonstration storage: one group per episode."""
from __future__ import annotations

import h5py
import numpy as np


class DemoWriter:
    def __init__(self, path, mode="w"):
        self.f = h5py.File(path, mode)
        self.n = len(self.f.keys())

    def write_episode(self, obs, actions, expert_actions, rewards, terminated, truncated, phases=None, **attrs):
        g = self.f.create_group(f"ep_{self.n:05d}")
        kw = dict(compression="lzf")
        g.create_dataset("obs", data=np.asarray(obs, np.float32), **kw)  # (T+1, D)
        g.create_dataset("actions", data=np.asarray(actions, np.float32), **kw)  # executed
        g.create_dataset("expert_actions", data=np.asarray(expert_actions, np.float32), **kw)  # labels
        g.create_dataset("rewards", data=np.asarray(rewards, np.float32))
        g.create_dataset("terminated", data=np.asarray(terminated, bool))
        g.create_dataset("truncated", data=np.asarray(truncated, bool))
        if phases is not None:                                                  # expert phase per step (expert.PHASE_NAMES)
            g.create_dataset("phases", data=np.asarray(phases, np.int8))
        for k, v in attrs.items():
            g.attrs[k] = v
        self.n += 1
        self.f.flush()

    def close(self): self.f.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def load_demos(path, successful_only=True, max_episodes=None, drop_phases=None):
    """Return flat transition arrays (obs, next_obs, actions, expert_actions, rewards, terminated, truncated, phases;
    phases = -1 where the file has none).

    drop_phases: expert phases (ints, see expert.PHASE_NAMES) whose steps are left out, e.g. (DONE, FAIL) = the expert's
    "hold still" labels in states it could not plan from. Needs files written with phases; others load unchanged."""
    out = {k: [] for k in ("obs", "next_obs", "actions", "expert_actions", "rewards", "terminated", "truncated",
                           "phases")}
    used = 0
    with h5py.File(path, "r") as f:
        for name in sorted(f.keys()):
            g = f[name]
            if successful_only and not g.attrs.get("success", False):
                continue
            o = g["obs"][:]
            keep = slice(None)
            if drop_phases is not None and "phases" in g:
                keep = ~np.isin(g["phases"][:], list(drop_phases))
            out["obs"].append(o[:-1][keep]); out["next_obs"].append(o[1:][keep])
            for k in ("actions", "expert_actions", "rewards", "terminated", "truncated"):
                out[k].append(g[k][:][keep])
            ph = g["phases"][:] if "phases" in g else np.full(len(g["rewards"]), -1, np.int8)   # -1 = not recorded
            out["phases"].append(ph[keep])
            used += 1
            if max_episodes and used >= max_episodes:
                break
    if not used:
        raise ValueError(f"No usable episodes in {path} (successful_only={successful_only})")
    return {k: np.concatenate(v) for k, v in out.items()}, used

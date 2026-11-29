"""HDF5 demonstration storage: one group per episode.

  # rewrite the stored rewards of demo files for the current RewardConfig (replays every episode, ~3 s each):
  uv run python -m sysmic_rl.imitation.dataset --relabel data/fx_c05_s*.h5
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict

import h5py
import numpy as np


class DemoWriter:
    def __init__(self, path, mode="w", reward_config=None):
        """reward_config: the env's RewardConfig, stored as the file attribute `reward_config` (JSON) so a later
        reward change can tell which files need their rewards recomputed."""
        self.f = h5py.File(path, mode)
        self.n = len(self.f.keys())
        if reward_config is not None:
            self.f.attrs["reward_config"] = json.dumps(asdict(reward_config), sort_keys=True)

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


def load_many(paths, log=print, **kw):
    """load_demos() for several files; a file without usable episodes (e.g. a collect run where every episode failed:
    plain mode stores successes only) is skipped with a warning instead of aborting. Raises only if all are empty."""
    parts = []
    for p in paths:
        try:
            parts.append(load_demos(p, **kw)[0])
        except ValueError as e:
            if log:
                log(f"skipped: {e}")
    if not parts:
        raise ValueError(f"no usable episodes in any of {len(paths)} demo file(s)")
    return parts


def reward_config_of(path):
    """The RewardConfig fields (dict) a demo file's rewards were computed with, or None if it was not recorded."""
    with h5py.File(path, "r") as f:
        v = f.attrs.get("reward_config")
    return None if v is None else json.loads(v)


def rewards_match(path, reward_config):
    return reward_config_of(path) == json.loads(json.dumps(asdict(reward_config), sort_keys=True))


def relabel_rewards(path, env):
    """Rewards of every stored transition (all episodes, file order = load_demos(successful_only=False)), recomputed by
    replaying the executed actions in `env` (built with the reward configuration wanted). The reset seed is the
    episode's `reset_seed` attribute, or for older files found by searching collect's seeds (file seed from the name
    `..._s<seed>.h5`, episode counter upward) for the one that reproduces the first observation."""
    m = re.search(r"_s(\d+)\.h5$", str(path))
    file_seed, k = (int(m.group(1)) if m else None), 0
    out = []
    with h5py.File(path, "r") as f:
        for name in sorted(f.keys()):
            g = f[name]
            obs0, acts = g["obs"][0], g["actions"][:]
            if "reset_seed" in g.attrs:
                opts = {"object": str(g.attrs["reset_object"])} if "reset_object" in g.attrs else None
                env.reset(seed=int(g.attrs["reset_seed"]), options=opts)
            else:
                if file_seed is None:
                    raise ValueError(f"{path}: no reset_seed attribute and no _s<seed> in the file name")
                for k in range(k, k + 1000):
                    o, _ = env.reset(seed=file_seed * 100003 + k)
                    if np.abs(o - obs0).max() < 1e-5:
                        break
                else:
                    raise ValueError(f"{path}/{name}: no reset seed reproduces the first observation")
                k += 1
            r = np.empty(len(acts), np.float32)
            for t, a in enumerate(acts):
                _, r[t], *_ = env.step(a)
            out.append(r)
    return np.concatenate(out)


def rewrite_rewards(path, env):
    """Replace the stored rewards of every episode by the ones `env`'s reward gives, and record its RewardConfig."""
    r = relabel_rewards(path, env)
    with h5py.File(path, "r+") as f:
        i = 0
        for name in sorted(f.keys()):
            g = f[name]
            n = len(g["rewards"])
            g["rewards"][...] = r[i:i + n]
            i += n
        f.attrs["reward_config"] = json.dumps(asdict(env.cfg.reward), sort_keys=True)
    return r


if __name__ == "__main__":
    import argparse
    from sysmic_rl.env import SysmicBotConfig, SysmicBotEnv
    ap = argparse.ArgumentParser()
    ap.add_argument("--relabel", nargs="+", required=True, help="demo files to rewrite for the default RewardConfig")
    a = ap.parse_args()
    env = SysmicBotEnv(SysmicBotConfig())
    for p in a.relabel:
        if rewards_match(p, env.cfg.reward):
            print(f"{p}: already up to date")
            continue
        r = rewrite_rewards(p, env)
        print(f"{p}: {len(r)} rewards rewritten")

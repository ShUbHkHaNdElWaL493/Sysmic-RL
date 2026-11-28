"""Behaviour cloning: pre-train the actor of a fresh SAC model on demonstrations, save it as a SAC zip.

  uv run python -m sysmic_rl.training.pretrain_bc --demos data/demos.h5 data/dagger1.h5 --out runs/bc

The saved model's actor is the clone (its critic is untrained); start RL from it with train_sac --init.
"""
from __future__ import annotations

import argparse

import numpy as np

from sysmic_rl.env import SysmicBotConfig
from sysmic_rl.imitation.bc import pretrain_actor
from sysmic_rl.imitation.dataset import load_demos
from sysmic_rl.training.common import build_sac, make_vec_env

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", nargs="+", required=True, help="HDF5 files (successful episodes are used)")
    p.add_argument("--out", default="runs/bc")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--scene-xml", default=None)
    a = p.parse_args()
    cfg = SysmicBotConfig()
    if a.scene_xml:
        cfg.scene.scene_xml = a.scene_xml
    model = build_sac(make_vec_env(cfg), a.out, device=a.device, buffer_size=1)   # the buffer is not used here
    parts = [load_demos(f)[0] for f in a.demos]
    obs = np.concatenate([d["obs"] for d in parts])
    lab = np.concatenate([d["expert_actions"] for d in parts])
    print(f"BC on {len(obs)} transitions")
    pretrain_actor(model, obs, lab, epochs=a.epochs)
    model.save(f"{a.out}/bc_sac.zip")
    print(f"saved {a.out}/bc_sac.zip  -> evaluate with: python -m sysmic_rl.training.evaluate --model {a.out}/bc_sac.zip")

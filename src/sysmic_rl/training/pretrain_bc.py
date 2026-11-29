"""Behaviour cloning: pre-train the actor of a fresh SAC model on demonstrations, save it as a SAC zip.

  uv run python -m sysmic_rl.training.pretrain_bc --demos data/fx_c05_s*.h5 data/fx_c07_s*.h5 --out runs/bc --device cuda

Defaults (200 epochs, gripper weight 30 on close / release steps) are the settings of the best BC model so far.

--demos  : expert-driven files; only successful episodes are used.
--dagger : policy-driven files (collect --policy); ALL episodes are used, since the expert labels every state whether the
           episode succeeds or not, but steps the expert labelled while done / unable to plan ("hold still") are dropped.

The saved model's actor is the clone (its critic is untrained); start RL from it with train_sac --init.
"""
from __future__ import annotations

import argparse

import numpy as np

from sysmic_rl.env import SysmicBotConfig
from sysmic_rl.imitation.bc import pretrain_actor
from sysmic_rl.imitation.dataset import load_many
from sysmic_rl.imitation.expert import CLOSE, DONE, FAIL, RELEASE
from sysmic_rl.training.common import build_sac, make_vec_env

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", nargs="+", required=True, help="expert HDF5 files (successful episodes are used)")
    p.add_argument("--dagger", nargs="*", default=[], help="DAgger HDF5 files (all episodes, hold-still labels dropped)")
    p.add_argument("--out", default="runs/bc")
    p.add_argument("--keep-hold-still", action="store_true", help="keep the DAgger hold-still steps (ablation)")
    p.add_argument("--grip-weight", type=float, default=30.0,
                   help="loss weight of the gripper actions on the expert's close / release steps (needs recorded phases)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="auto")
    p.add_argument("--scene-xml", default=None)
    a = p.parse_args()
    cfg = SysmicBotConfig()
    if a.scene_xml:
        cfg.scene.scene_xml = a.scene_xml
    venv = make_vec_env(cfg)
    model = build_sac(venv, a.out, device=a.device, buffer_size=1)   # the buffer is not used here
    parts = load_many(a.demos)                                       # empty files are skipped with a warning
    if a.dagger:
        parts += load_many(a.dagger, successful_only=False, drop_phases=None if a.keep_hold_still else (DONE, FAIL))
    obs = np.concatenate([d["obs"] for d in parts])
    lab = np.concatenate([d["expert_actions"] for d in parts])
    print(f"BC on {len(obs)} transitions")
    w = None
    if a.grip_weight != 1.0:
        ph = np.concatenate([d["phases"] for d in parts])
        grip = [sl.stop - 1 for sl in venv.get_attr("sl")[0].values()]          # gripper column of each arm
        w = np.ones_like(lab)
        rows = np.isin(ph, [CLOSE, RELEASE])
        w[np.ix_(rows, grip)] = a.grip_weight
        print(f"gripper weight {a.grip_weight} on {rows.sum()} close/release steps ({rows.mean():.1%})")
    pretrain_actor(model, obs, lab, epochs=a.epochs, weights=w)
    model.save(f"{a.out}/bc_sac.zip")
    print(f"saved {a.out}/bc_sac.zip  -> evaluate with: python -m sysmic_rl.training.evaluate --model {a.out}/bc_sac.zip")

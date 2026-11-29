"""Behaviour-cloning pre-training of an SB3 SAC actor.

The BC policy *is* the SAC actor (deterministic head tanh(mu)), so no weight copying is needed
and RL fine-tuning starts from the cloned behaviour. Needs torch, nothing from sysmic_rl.training; the command line
that builds the SAC model and runs this is `python -m sysmic_rl.training.pretrain_bc`.
"""
from __future__ import annotations

import numpy as np
import torch as th


def pretrain_actor(model, obs, labels, epochs=100, batch_size=512, lr=3e-4, val_frac=0.1,
                   target_log_std=-2.0, std_weight=0.1, seed=0, weights=None, log=print):
    """MSE on the deterministic action + pull log-std down so early RL exploration doesn't wreck the clone.

    weights: optional (n, action_dim) per-entry loss weights (e.g. up-weight the gripper on the rare release steps);
    the training loss is sum(w * err^2) / sum(w) per batch. The reported val_mse stays unweighted."""
    actor, dev = model.actor, model.device
    n = len(obs)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    nv = max(1, int(n * val_frac))
    va, tr = perm[:nv], perm[nv:]
    X = th.as_tensor(obs, dtype=th.float32, device=dev)
    Y = th.as_tensor(labels, dtype=th.float32, device=dev)
    Wt = None if weights is None else th.as_tensor(np.array(np.broadcast_to(weights, labels.shape)), dtype=th.float32, device=dev)
    opt = th.optim.Adam(actor.parameters(), lr=lr, weight_decay=1e-5)
    sched = th.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = (1e9, None)
    for ep in range(epochs):
        actor.train()
        np.random.default_rng(seed + ep).shuffle(tr)
        for i in range(0, len(tr), batch_size):
            idx = th.as_tensor(tr[i:i + batch_size], device=dev)
            mean, log_std, _ = actor.get_action_dist_params(X[idx])
            pred = th.tanh(mean)
            se = (pred - Y[idx]) ** 2
            mse = se.mean() if Wt is None else (Wt[idx] * se).sum() / Wt[idx].sum()
            loss = mse + std_weight * ((log_std - target_log_std) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        with th.no_grad():
            actor.eval()
            vl = th.nn.functional.mse_loss(actor(X[th.as_tensor(va, device=dev)], deterministic=True), Y[th.as_tensor(va, device=dev)]).item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in actor.state_dict().items()})
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"[bc] epoch {ep:3d}  val_mse {vl:.5f}  (best {best[0]:.5f})")
    actor.load_state_dict(best[1])
    actor.eval()
    return {"val_mse": best[0]}


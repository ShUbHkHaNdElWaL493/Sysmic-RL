"""SAC fine-tuning initialised from demonstrations.

  1. (optional) load the BC-pretrained actor (actor only: critic and temperature start fresh)
  2. pre-fill the replay buffer with demo transitions (their rewards are stored in the demos)
  3. critic warm-up with the actor AND the entropy temperature frozen (a random critic must not reshape the BC actor)
  4. online SAC with a decaying BC term in the actor loss (default 1.0 -> 0.1; --bc-weight 0 = plain SAC) and a clipped
     critic target (training/sac_bc.py)

Reward variants (--success-bonus, --no-hold-pay): a demo file whose recorded reward configuration differs from the run's
(or is not recorded) has its rewards recomputed by replay (imitation.dataset.relabel_rewards), so the buffer and the
online data agree. `python -m sysmic_rl.imitation.dataset --relabel <files>` does it once, in place.

  uv run python -m sysmic_rl.training.train_sac --demos data/demos.h5 --init runs/bc/bc_sac.zip --out runs/sac
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from sysmic_rl.imitation.dataset import load_demos, rewards_match
from sysmic_rl.env import SysmicBotConfig
from sysmic_rl.imitation.expert import CLOSE, RELEASE
from sysmic_rl.training.sac_bc import q_bounds, relabel_rewards
from sysmic_rl.training.common import build_sac, make_vec_env


def prefill_buffer(model, demos):
    buf = model.replay_buffer
    n = len(demos["obs"])
    for i in range(n):
        trunc = bool(demos["truncated"][i] and not demos["terminated"][i])
        buf.add(demos["obs"][i][None], demos["next_obs"][i][None], demos["actions"][i][None],
                np.array([demos["rewards"][i]], dtype=np.float32),
                np.array([demos["terminated"][i] or demos["truncated"][i]]),
                [{"TimeLimit.truncated": trunc}])
    return n


def critic_warmup(model, steps, batch_size=256):
    """Train only the critics. SB3's SAC.train() also updates the actor and the entropy temperature: the actor is
    frozen via requires_grad, the temperature by detaching its optimizer. Otherwise the temperature keeps adapting
    to an actor that cannot respond and drifts far from its start before online training begins (measured with a
    briefly trained BC actor: 0.01 -> 0.0022 in 5 000 warm-up steps; the direction depends on the actor's entropy)."""
    log_ent_coef = getattr(model, "log_ent_coef", None)          # None when ent_coef is fixed
    log_ent = None if log_ent_coef is None else log_ent_coef.detach().clone()
    ent_opt, model.ent_coef_optimizer = model.ent_coef_optimizer, None
    had_tensor = hasattr(model, "ent_coef_tensor")
    if log_ent is not None:                                       # SB3 then uses this fixed value
        model.ent_coef_tensor = th.exp(log_ent)
    for p in model.actor.parameters():
        p.requires_grad_(False)
    try:
        model.train(gradient_steps=steps, batch_size=batch_size)
    finally:
        for p in model.actor.parameters():
            p.requires_grad_(True)
        model.ent_coef_optimizer = ent_opt
        if log_ent is not None:
            with th.no_grad():
                log_ent_coef.copy_(log_ent)
            if not had_tensor:
                del model.ent_coef_tensor


class BestSuccessCallback(EvalCallback):
    """EvalCallback that keeps the model with the best eval SUCCESS RATE (ties: higher mean return), not SB3's best mean
    return: return can rise while success falls (a policy holding a placed object). Every new best is saved as
    <models_dir>/<prefix>_<timesteps>_<success %>.zip (e.g. models/sysmic_rl_140000_55.zip) and as <out>/best_model.zip."""

    def __init__(self, eval_env, out, models_dir="models", prefix="sysmic_rl", **kw):
        super().__init__(eval_env, best_model_save_path=None, log_path=out, **kw)
        self.out, self.models_dir, self.prefix = out, models_dir, prefix
        self.best_success, self.best_return, self.best_path = -1.0, -np.inf, None

    def _on_step(self) -> bool:
        cont = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0 and len(self._is_success_buffer):
            sr, ret = float(np.mean(self._is_success_buffer)), float(self.last_mean_reward)
            if sr > self.best_success or (sr == self.best_success and ret > self.best_return):
                self.best_success, self.best_return = sr, ret
                Path(self.models_dir).mkdir(parents=True, exist_ok=True)
                self.best_path = f"{self.models_dir}/{self.prefix}_{self.num_timesteps}_{round(100 * sr)}.zip"
                self.model.save(self.best_path)
                self.model.save(f"{self.out}/best_model.zip")
                if self.verbose:
                    print(f"new best: success {sr:.0%}, return {ret:.0f} -> {self.best_path}")
            self.logger.record("eval/best_success_rate", self.best_success)
        return cont


def load_actor(model, path):
    """Copy only the actor from a SAC zip (e.g. runs/bc/bc_sac.zip) into model; the critic and the temperature stay
    the model's own (an auto temperature is not carried over from the checkpoint)."""
    src = SAC.load(path, device=model.device)
    model.actor.load_state_dict(src.actor.state_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="*", default=[])
    ap.add_argument("--init", default=None, help="BC checkpoint (SAC zip) to start from")
    ap.add_argument("--out", default="runs/sac")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--warmup", type=int, default=20_000, help="critic-only gradient steps")
    ap.add_argument("--buffer", type=int, default=1_000_000, help="replay buffer size (1 M ~ 0.9 GB)")
    ap.add_argument("--ent-coef", default="0.01", help="fixed temperature (float) or auto_<init> (tuned)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic", default="masked_ln", choices=["masked_ln", "mlp"], help="critic network (see policies.py)")
    ap.add_argument("--target-entropy", default="auto", help='entropy target for an auto temperature (float or "auto")')
    ap.add_argument("--success-bonus", type=float, default=None, help="RewardConfig.success (default 50)")
    ap.add_argument("--no-hold-pay", action="store_true", help="no reach/grasp/lift reward once the object is placed")
    ap.add_argument("--bc-weight", type=float, default=1.0, help="initial BC-term weight in the actor loss (0 = off; needs --demos)")
    ap.add_argument("--bc-final", type=float, default=0.1, help="BC-term weight after --bc-decay steps")
    ap.add_argument("--bc-decay", type=int, default=None, help="steps over which the BC weight decays (default steps/2)")
    ap.add_argument("--grip-weight", type=float, default=30.0, help="BC-term weight of the gripper on close/release steps")
    ap.add_argument("--no-q-clip", action="store_true", help="do not clip the critic target to the reward's bounds")
    ap.add_argument("--models-dir", default="models", help="where each new best model is saved as sysmic_rl_<steps>_<succ%%>.zip")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--scene-xml", default=None)
    a = ap.parse_args()

    cfg = SysmicBotConfig()
    if a.scene_xml:
        cfg.scene.scene_xml = a.scene_xml
    if a.success_bonus is not None:
        cfg.reward.success = a.success_bonus
    if a.no_hold_pay:
        cfg.reward.pay_holding_when_placed = False
    env, eval_env = make_vec_env(cfg, 0), make_vec_env(cfg, 10_000)
    ent = a.ent_coef if a.ent_coef.startswith("auto") else float(a.ent_coef)
    tgt = a.target_entropy if a.target_entropy == "auto" else float(a.target_entropy)
    model = build_sac(env, a.out, device=a.device, ent_coef=ent, target_entropy=tgt, buffer_size=a.buffer, lr=a.lr,
                      critic=a.critic)
    if not a.no_q_clip:
        model.q_clip = q_bounds(cfg.reward, model.gamma)
        print(f"critic target clipped to [{model.q_clip[0]:.0f}, {model.q_clip[1]:.0f}]")
    if a.init:
        load_actor(model, a.init)
        print(f"actor initialised from {a.init}")
    if a.demos:
        replay_env, n, n_rel = None, 0, 0
        for f in a.demos:
            d = load_demos(f, successful_only=False)[0]
            if not rewards_match(f, cfg.reward):                            # recorded under another reward
                if replay_env is None:
                    from sysmic_rl.env import SysmicBotEnv
                    replay_env = SysmicBotEnv(cfg)
                d["rewards"] = relabel_rewards(f, replay_env)
                n_rel += 1
            n += prefill_buffer(model, d)
        print(f"replay buffer pre-filled with {n} demo transitions ({n_rel}/{len(a.demos)} files relabelled)")
        if a.bc_weight > 0:
            parts = [load_demos(f)[0] for f in a.demos]                     # successful episodes: the BC targets
            obs = np.concatenate([p["obs"] for p in parts]); lab = np.concatenate([p["expert_actions"] for p in parts])
            w = None
            if a.grip_weight != 1.0:
                ph = np.concatenate([p["phases"] for p in parts])
                w = np.ones_like(lab)
                w[np.ix_(np.isin(ph, [CLOSE, RELEASE]), [6, 12])] = a.grip_weight   # gripper column of each arm
            model.set_bc(obs, lab, a.bc_weight, a.bc_final, a.bc_decay or a.steps // 2, w)
            print(f"BC term: weight {a.bc_weight} -> {a.bc_final} over {a.bc_decay or a.steps // 2} steps, "
                  f"{len(obs)} demo states, gripper weight {a.grip_weight}")
        if a.warmup:
            critic_warmup(model, a.warmup)
    cbs = [CheckpointCallback(100_000, a.out, name_prefix="sac"),
           BestSuccessCallback(eval_env, a.out, models_dir=a.models_dir, eval_freq=20_000, n_eval_episodes=20,
                               deterministic=True)]
    model.learn(a.steps, callback=cbs, reset_num_timesteps=True, progress_bar=False)
    model.save(f"{a.out}/final.zip")

"""SAC fine-tuning initialised from demonstrations.

  1. (optional) --init: a BC checkpoint's actor (--init-mode actor), or a saved SAC model's actor + critic (--init-mode
     full); --init best picks the best model in models/ by score (success + training amount)
  2. pre-fill the replay buffer with demo transitions (their rewards are stored in the demos)
  3. critic warm-up with the actor AND the entropy temperature frozen (a random critic must not reshape the BC actor)
  4. online SAC with a BC term in the actor loss (default constant 1.0; --bc-weight 0 = plain SAC) and a clipped
     critic target (training/sac_bc.py); every new best (by eval success) is saved as models/sysmic_rl_<steps>_<succ>.zip
     and models/ is pruned to the top 5 by score

Reward variants (--success-bonus, --no-hold-pay): a demo file whose recorded reward configuration differs from the run's
(or is not recorded) has its rewards recomputed by replay (imitation.dataset.relabel_rewards), so the buffer and the
online data agree. `python -m sysmic_rl.imitation.dataset --relabel <files>` does it once, in place.

  uv run python -m sysmic_rl.training.train_sac --demos data/demos.h5 --init runs/bc/bc_sac.zip --out runs/sac
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from sysmic_rl.imitation.dataset import load_demos, load_many, rewards_match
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


MODEL_PREFIX = "sysmic_rl"
_MODEL_RE = re.compile(rf"^{MODEL_PREFIX}_(\d+)_(\d+)\.zip$")


def parse_model_name(path):
    """(training_steps, success %) from a models/ file name sysmic_rl_<steps>_<success>.zip, else None."""
    m = _MODEL_RE.match(Path(path).name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def model_score(success_pct, steps, max_steps, w=0.8):
    """Preference of a saved model: w x success rate + (1 - w) x training amount (steps / the most-trained model's),
    both in [0, 1]. w = 0.8 by default: success dominates, longer training breaks near-ties."""
    return w * success_pct / 100.0 + (1.0 - w) * (steps / max_steps if max_steps else 0.0)


def find_best_models(models_dir, k=None, w=0.8):
    """Models directly in models_dir (no subfolders) named sysmic_rl_<steps>_<success>.zip, best first by
    model_score (ties: success, then steps). Returns [(path, steps, success %, score), ...], the top k if given."""
    found = [(str(p), *parse_model_name(p)) for p in Path(models_dir).glob(f"{MODEL_PREFIX}_*.zip")
             if p.is_file() and parse_model_name(p)]
    if not found:
        return []
    top = max(st for _, st, _ in found)
    ranked = sorted(((p, st, sc, model_score(sc, st, top, w)) for p, st, sc in found),
                    key=lambda t: (t[3], t[2], t[1]), reverse=True)
    return ranked[:k] if k else ranked


def prune_models(models_dir, keep=5, w=0.8, log=print):
    """Delete every sysmic_rl_<steps>_<success>.zip in models_dir outside the top `keep` by score (other files stay)."""
    removed = []
    for p, *_ in find_best_models(models_dir, w=w)[keep:]:
        Path(p).unlink()
        removed.append(Path(p).name)
    if removed and log:
        log(f"pruned {len(removed)} model(s): {', '.join(removed)}")
    return removed


class BestSuccessCallback(EvalCallback):
    """EvalCallback that keeps the model with the best eval SUCCESS RATE (ties: higher mean return), not SB3's best mean
    return: return can rise while success falls (a policy holding a placed object). Every new best is saved flat in
    models_dir as sysmic_rl_<training steps>_<success %>.zip, where training steps = step_offset (the steps of the
    model the run continued from) + this run's steps; then models_dir is pruned to the top `keep` by model_score.
    <out>/best_model.zip is written too."""

    def __init__(self, eval_env, out, models_dir="models", step_offset=0, keep=5, score_weight=0.8, **kw):
        super().__init__(eval_env, best_model_save_path=None, log_path=out, **kw)
        self.out, self.models_dir, self.step_offset = out, models_dir, int(step_offset)
        self.keep, self.score_weight = keep, score_weight
        self.best_success, self.best_return, self.best_path = -1.0, -np.inf, None

    def _on_step(self) -> bool:
        cont = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0 and len(self._is_success_buffer):
            sr, ret = float(np.mean(self._is_success_buffer)), float(self.last_mean_reward)
            if sr > self.best_success or (sr == self.best_success and ret > self.best_return):
                self.best_success, self.best_return = sr, ret
                Path(self.models_dir).mkdir(parents=True, exist_ok=True)
                steps = self.step_offset + self.num_timesteps
                self.best_path = f"{self.models_dir}/{MODEL_PREFIX}_{steps}_{round(100 * sr)}.zip"
                self.model.save(self.best_path)
                self.model.save(f"{self.out}/best_model.zip")
                if self.verbose:
                    print(f"new best: success {sr:.0%}, return {ret:.0f} -> {self.best_path}")
                if self.keep:
                    prune_models(self.models_dir, self.keep, self.score_weight, log=print if self.verbose else None)
            self.logger.record("eval/best_success_rate", self.best_success)
        return cont


def _eval_model_file(path, episodes, cfg):
    """Worker: success / mean return of one SAC zip over `episodes` fixed-seed episodes (own process, CPU)."""
    from sysmic_rl.training.evaluate import evaluate
    m = SAC.load(path, device="cpu")
    out = {}
    evaluate(lambda o, e: m.predict(o, deterministic=True)[0], cfg, episodes=episodes, out=out, quiet=True)
    return out["ALL"], out["mean_return"]


def pick_best_model(models_dir, w=0.8, verify_episodes=0, k=3, cfg=None):
    """The best model in models_dir by model_score (instant, from the file names). With verify_episodes > 0 the top k
    are also evaluated (in parallel processes) and the one with the best verified success (ties: return) is taken:
    the success in a name comes from only 20 episodes."""
    ranked = find_best_models(models_dir, w=w)
    if not ranked:
        raise FileNotFoundError(f"no {MODEL_PREFIX}_<steps>_<success>.zip models in {models_dir}")
    print(f"{'model':40s} {'steps':>8s} {'success':>8s} {'score':>6s}")
    for p, st, sc, score in ranked:
        print(f"{p:40s} {st:8d} {sc:7d}% {score:6.3f}")
    if verify_episodes <= 0:
        print(f"best (score, w={w}): {ranked[0][0]}")
        return ranked[0][0]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    cands = ranked[:k]
    with ProcessPoolExecutor(len(cands), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_eval_model_file, [c[0] for c in cands], [verify_episodes] * len(cands), [cfg] * len(cands)))
    print(f"{'candidate':40s} {f'verified ({verify_episodes} ep)':>18s} {'return':>8s}")
    for c, (sr, ret) in zip(cands, res):
        print(f"{c[0]:40s} {100 * sr:17.1f}% {ret:8.0f}")
    best = max(range(len(cands)), key=lambda i: res[i])
    print(f"best (verified): {cands[best][0]} ({100 * res[best][0]:.1f} % over {verify_episodes} episodes)")
    return cands[best][0]


def load_full(model, path):
    """Continue a SAC model: copy its whole policy (actor, critics, target critics) into `model`. The temperature, the
    optimizers and the replay buffer stay the new run's. Needs the same architecture (critic type, net sizes)."""
    src = SAC.load(path, device=model.device)
    try:
        model.policy.load_state_dict(src.policy.state_dict())
    except RuntimeError as e:
        raise RuntimeError(f"{path} does not match this model's architecture (critic type / net sizes): {e}") from None


def load_actor(model, path):
    """Copy only the actor from a SAC zip (e.g. runs/bc/bc_sac.zip) into model; the critic and the temperature stay
    the model's own (an auto temperature is not carried over from the checkpoint)."""
    src = SAC.load(path, device=model.device)
    model.actor.load_state_dict(src.actor.state_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="*", default=[])
    ap.add_argument("--init", default=None,
                    help='SAC zip to start from (a BC checkpoint, or a SAC model), or "best": the best model in --models-dir')
    ap.add_argument("--init-mode", default="actor", choices=["actor", "full"],
                    help="actor: copy the actor only (BC checkpoints); full: actor + critics (continue a SAC model)")
    ap.add_argument("--score-weight", type=float, default=0.8,
                    help="model score = w x success + (1-w) x training amount (picking --init best and pruning)")
    ap.add_argument("--keep-models", type=int, default=5, help="models kept in --models-dir (top by score; 0 = keep all)")
    ap.add_argument("--verify-episodes", type=int, default=0,
                    help="--init best: also evaluate the top --best-k over this many episodes (0 = score only)")
    ap.add_argument("--best-k", type=int, default=3, help="--init best with --verify-episodes: candidates evaluated")
    ap.add_argument("--prune-only", action="store_true", help="print the model ranking, prune --models-dir, exit")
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
    ap.add_argument("--bc-final", type=float, default=None,
                    help="BC-term weight after --bc-decay steps (default = --bc-weight: no decay; fading it to 0.1 collapsed a run)")
    ap.add_argument("--bc-decay", type=int, default=None, help="steps over which the BC weight decays (default steps/2)")
    ap.add_argument("--grip-weight", type=float, default=30.0, help="BC-term weight of the gripper on close/release steps")
    ap.add_argument("--no-q-clip", action="store_true", help="do not clip the critic target to the reward's bounds")
    ap.add_argument("--models-dir", default="models",
                    help="flat folder of saved models, sysmic_rl_<training steps>_<success %%>.zip (saving + --init best)")
    ap.add_argument("--eval-freq", type=int, default=20_000, help="steps between evaluations (each may save a best model)")
    ap.add_argument("--eval-episodes", type=int, default=20, help="episodes per evaluation (the success in model names)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--scene-xml", default=None)
    a = ap.parse_args()
    if a.prune_only:
        for p, st, sc, score in find_best_models(a.models_dir, w=a.score_weight):
            print(f"{p:40s} {st:8d} {sc:4d}% score {score:.3f}")
        prune_models(a.models_dir, a.keep_models, a.score_weight)
        raise SystemExit(0)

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
        init = (pick_best_model(a.models_dir, a.score_weight, a.verify_episodes, a.best_k, cfg) if a.init == "best"
                else a.init)
        if a.init_mode == "full":
            load_full(model, init)
            print(f"actor + critic loaded from {init}")
        else:
            load_actor(model, init)
            print(f"actor initialised from {init}")
    if a.demos:
        replay_env, n, n_rel = None, 0, 0
        for f in a.demos:
            try:
                d = load_demos(f, successful_only=False)[0]
            except ValueError as e:                                          # an empty file (every episode failed)
                print(f"skipped: {e}")
                continue
            if not rewards_match(f, cfg.reward):                            # recorded under another reward
                if replay_env is None:
                    from sysmic_rl.env import SysmicBotEnv
                    replay_env = SysmicBotEnv(cfg)
                d["rewards"] = relabel_rewards(f, replay_env)
                n_rel += 1
            n += prefill_buffer(model, d)
        print(f"replay buffer pre-filled with {n} demo transitions ({n_rel}/{len(a.demos)} files relabelled)")
        if a.bc_weight > 0:
            parts = load_many(a.demos)                                      # successful episodes: the BC targets
            obs = np.concatenate([p["obs"] for p in parts]); lab = np.concatenate([p["expert_actions"] for p in parts])
            w = None
            if a.grip_weight != 1.0:
                ph = np.concatenate([p["phases"] for p in parts])
                w = np.ones_like(lab)
                w[np.ix_(np.isin(ph, [CLOSE, RELEASE]), [6, 12])] = a.grip_weight   # gripper column of each arm
            bc_final = a.bc_weight if a.bc_final is None else a.bc_final
            model.set_bc(obs, lab, a.bc_weight, bc_final, a.bc_decay or a.steps // 2, w)
            print(f"BC term: weight {a.bc_weight} -> {bc_final} over {a.bc_decay or a.steps // 2} steps, "
                  f"{len(obs)} demo states, gripper weight {a.grip_weight}")
        if a.warmup:
            critic_warmup(model, a.warmup)
    offset = (parse_model_name(init) or (0, 0))[0] if a.init else 0    # names count total training steps
    cbs = [CheckpointCallback(100_000, a.out, name_prefix="sac"),
           BestSuccessCallback(eval_env, a.out, models_dir=a.models_dir, step_offset=offset, keep=a.keep_models,
                               score_weight=a.score_weight, eval_freq=a.eval_freq, n_eval_episodes=a.eval_episodes,
                               deterministic=True,
                               verbose=1)]
    model.learn(a.steps, callback=cbs, reset_num_timesteps=True, progress_bar=False)
    model.save(f"{a.out}/final.zip")

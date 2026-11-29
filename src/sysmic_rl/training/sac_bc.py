"""SAC with a behaviour-cloning term in the actor loss and a clipped critic target, plus demo reward relabelling.

Why (measured): with plain SAC the BC actor drifted, within 20 k steps, to actions the demos never cover, where the critic
overestimates (Q climbed past anything the task can pay), and lost its grasping. Here
* the actor loss is (alpha log pi - Q) / mean|Q| + w * weighted ||tanh(mu(s_demo)) - a_expert||^2 on a demo batch
  (TD3+BC-style normalisation: w is scale-free). w decays linearly from bc_weight to bc_final over bc_decay steps, so
  RL can improve on the demos once the critic is trustworthy. The gripper entries on close / release steps can be
  up-weighted exactly as in BC pre-training.
* the critic target is clipped to [q_min, q_max], the discounted return bounds of the reward (see q_bounds).

Demo rewards recorded under another reward configuration are recomputed with imitation.dataset.relabel_rewards()
(re-exported here).
"""
from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F

from sysmic_rl.imitation.dataset import relabel_rewards  # noqa: F401  (re-export)


def q_bounds(rw, gamma):
    """Discounted-return bounds of the reward: the most each step can pay / cost, forever, plus the one-off terms."""
    r_max = rw.reach + rw.grasp + rw.lift + rw.goal + rw.place + rw.release
    r_min = -rw.collision_cap
    return r_min / (1 - gamma) - rw.fail, r_max / (1 - gamma) + rw.success


class SACBC(SAC):
    """SAC + decaying BC term + clipped target. Call set_bc() before learn(); without it this is SAC with the clip."""

    bc_obs = bc_act = bc_w = None
    bc_weight, bc_final, bc_decay, q_clip = 0.0, 0.0, 1, None

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["bc_obs", "bc_act", "bc_w"]

    def set_bc(self, obs, labels, weight=1.0, final=0.1, decay=250_000, entry_weights=None):
        dev = self.device
        self.bc_obs = th.as_tensor(obs, dtype=th.float32, device=dev)
        self.bc_act = th.as_tensor(labels, dtype=th.float32, device=dev)
        self.bc_w = None if entry_weights is None else th.as_tensor(entry_weights, dtype=th.float32, device=dev)
        self.bc_weight, self.bc_final, self.bc_decay = float(weight), float(final), max(1, int(decay))

    def current_bc_weight(self):
        if self.bc_obs is None or self.bc_weight <= 0:
            return 0.0
        f = min(1.0, self.num_timesteps / self.bc_decay)
        return self.bc_weight + f * (self.bc_final - self.bc_weight)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """SB3 2.x SAC.train() with the target clip and the BC term added (marked below)."""
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)
        ent_coef_losses, ent_coefs, actor_losses, critic_losses, bc_losses, q_means = [], [], [], [], [], []
        w_bc = self.current_bc_weight()

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            if self.use_sde:
                self.actor.reset_noise()
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
                if self.q_clip is not None:                                   # added: clipped target
                    target_q_values = target_q_values.clamp(*self.q_clip)

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            q_means.append(min_qf_pi.mean().item())
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            if w_bc > 0:                                                      # added: BC term
                idx = th.randint(0, len(self.bc_obs), (batch_size,), device=self.device)
                pred = self.actor(self.bc_obs[idx], deterministic=True)
                se = (pred - self.bc_act[idx]) ** 2
                bc = se.mean() if self.bc_w is None else (self.bc_w[idx] * se).sum() / self.bc_w[idx].sum()
                bc_losses.append(bc.item())
                actor_loss = actor_loss / min_qf_pi.abs().mean().detach().clamp(min=1.0) + w_bc * bc
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/q_pi_mean", np.mean(q_means))
        self.logger.record("train/bc_weight", w_bc)
        if bc_losses:
            self.logger.record("train/bc_mse", np.mean(bc_losses))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

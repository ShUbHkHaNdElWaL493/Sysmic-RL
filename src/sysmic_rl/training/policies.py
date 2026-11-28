"""SAC policy for the Sysmic env: a layer-normalised critic that ignores the idle arm's action dimensions.

Why (measured in a demo-seeded run): with SB3's plain MLP critic the Q estimates diverged to ~9e4 against true values of a few
hundred. The actor drifted to actions absent from the demos, where the critic overestimates, and bootstrapping spread the
error everywhere.
* LayerNorm after every hidden layer keeps the critic's outputs bounded on unseen actions (the key ingredient of RLPD,
  Ball et al. 2023, "Efficient Online RL with Offline Data").
* In single-arm episodes the env ignores the idle arm's 6 action dimensions (demo actions are 0 there, the actor's are
  arbitrary). The critic multiplies them by 0, using the `active_arm` flags in the observation, so it cannot be fooled
  through inputs that change nothing.
"""
from __future__ import annotations

import torch as th
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.sac.policies import SACPolicy
from torch import nn


def action_mask_from_obs(obs: th.Tensor, active_slice: tuple[int, int]) -> th.Tensor:
    """(batch, 13) mask: lift always 1, each arm's 6 entries (5 joints + gripper) = that arm's active flag."""
    flags = obs[:, active_slice[0]:active_slice[1]]                  # [left active, right active]
    ones = th.ones_like(flags[:, :1])
    return th.cat([ones, flags[:, :1].expand(-1, 6), flags[:, 1:2].expand(-1, 6)], dim=1)


class MaskedLayerNormCritic(ContinuousCritic):
    def __init__(self, *args, active_slice=None, layer_norm=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_slice = tuple(active_slice) if active_slice is not None else None
        if layer_norm:                                               # rebuild the Q networks with LayerNorm
            net_arch, act_fn = kwargs["net_arch"], kwargs.get("activation_fn", nn.ReLU)   # SB3 passes keywords
            in_dim = kwargs["features_dim"] + int(self.action_space.shape[0])
            self.q_networks = []
            for idx in range(self.n_critics):
                layers, d = [], in_dim
                for h in net_arch:
                    layers += [nn.Linear(d, h), nn.LayerNorm(h), act_fn()]
                    d = h
                q_net = nn.Sequential(*layers, nn.Linear(d, 1))
                self.add_module(f"qf{idx}", q_net)
                self.q_networks.append(q_net)

    def _mask(self, obs, actions):
        return actions if self.active_slice is None else actions * action_mask_from_obs(obs, self.active_slice)

    def forward(self, obs: th.Tensor, actions: th.Tensor) -> tuple[th.Tensor, ...]:
        with th.set_grad_enabled(not self.share_features_extractor):
            features = self.extract_features(obs, self.features_extractor)
        x = th.cat([features, self._mask(obs, actions)], dim=1)
        return tuple(q_net(x) for q_net in self.q_networks)

    def q1_forward(self, obs: th.Tensor, actions: th.Tensor) -> th.Tensor:
        with th.no_grad():
            features = self.extract_features(obs, self.features_extractor)
        return self.q_networks[0](th.cat([features, self._mask(obs, actions)], dim=1))


class SysmicSACPolicy(SACPolicy):
    """SACPolicy whose critic is a MaskedLayerNormCritic. Extra policy_kwargs: active_slice=(start, stop) of the
    `active_arm` entries in the observation (None = no masking), layer_norm=True."""

    def __init__(self, *args, active_slice=None, layer_norm=True, **kwargs):
        self._active_slice, self._layer_norm = active_slice, layer_norm      # read by make_critic during super().__init__
        super().__init__(*args, **kwargs)

    def make_critic(self, features_extractor=None) -> ContinuousCritic:
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return MaskedLayerNormCritic(**critic_kwargs, active_slice=self._active_slice,
                                     layer_norm=self._layer_norm).to(self.device)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(active_slice=self._active_slice, layer_norm=self._layer_norm)
        return data

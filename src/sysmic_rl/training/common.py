from __future__ import annotations

from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from sysmic_rl.env import SysmicBotConfig, SysmicBotEnv
from sysmic_rl.training.policies import SysmicSACPolicy
from sysmic_rl.training.sac_bc import SACBC


def make_vec_env(cfg: SysmicBotConfig | None = None, seed: int = 0):
    """Single-env VecEnv. (Demo pre-filling assumes n_envs == 1.)"""
    def _thunk():
        env = Monitor(SysmicBotEnv(cfg or SysmicBotConfig()), info_keywords=("is_success",))
        env.reset(seed=seed)
        return env
    return DummyVecEnv([_thunk])


def _active_slice(env):
    """(start, stop) of the `active_arm` observation entries, from a SysmicBotEnv or a VecEnv of them."""
    layout = env.get_attr("obs_layout")[0] if hasattr(env, "get_attr") else env.unwrapped.obs_layout
    sl = layout["active_arm"]
    return sl.start, sl.stop


def build_sac(env, log_dir: str, device="auto", ent_coef=0.01, target_entropy="auto", lr=3e-4, net=(256, 256),
              buffer_size=1_000_000, critic="masked_ln") -> SAC:
    """SAC for the Sysmic env.

    critic: "masked_ln" (default) = SysmicSACPolicy: LayerNorm critic that ignores the idle arm's action dims (with SB3's
    plain MLP critic, "mlp", demo-seeded runs diverged: Q ~9e4 vs true values of a few hundred; see training/policies.py).
    ent_coef: a float = fixed temperature (default 0.01); "auto_<init>" = tuned towards target_entropy (SB3's "auto"
    target is -13 = -dim(action), far below a BC actor's entropy, and the temperature then grows without bound).
    buffer_size: 1 M transitions take ~0.9 GB.
    Returns an SACBC (training/sac_bc.py): identical to SB3's SAC until set_bc() / q_clip are used."""
    policy_kwargs = dict(net_arch=dict(pi=list(net), qf=list(net)))
    policy = "MlpPolicy"
    if critic == "masked_ln":
        policy = SysmicSACPolicy
        policy_kwargs.update(active_slice=_active_slice(env), layer_norm=True)
    elif critic != "mlp":
        raise ValueError(f"critic must be 'masked_ln' or 'mlp', got {critic!r}")
    model = SACBC(
        policy, env, learning_rate=lr, buffer_size=buffer_size, learning_starts=0, batch_size=256,
        tau=0.005, gamma=0.99, train_freq=1, gradient_steps=1, ent_coef=ent_coef, target_entropy=target_entropy,
        policy_kwargs=policy_kwargs, device=device, verbose=1,
    )
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    # custom logger => SB3 keeps it inside learn(), so BC / warm-up metrics land in the same TensorBoard run
    model.set_logger(configure(log_dir, ["stdout", "tensorboard"]))
    return model

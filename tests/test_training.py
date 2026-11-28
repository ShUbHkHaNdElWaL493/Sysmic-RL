"""Tests of the training package (common, train_sac, pretrain_bc path, evaluate); SB3 + torch, real scene."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

import torch as th  # noqa: E402

from sysmic_rl.imitation.bc import pretrain_actor  # noqa: E402
from sysmic_rl.imitation.collect import collect  # noqa: E402
from sysmic_rl.imitation.dataset import load_demos  # noqa: E402
from sysmic_rl.training.common import build_sac, make_vec_env  # noqa: E402
from sysmic_rl.training.evaluate import evaluate  # noqa: E402
from sysmic_rl.training.train_sac import critic_warmup, load_actor, prefill_buffer  # noqa: E402


@pytest.fixture(scope="module")
def demos(cfg, tmp_path_factory):
    """One recorded expert episode (kept even if it fails)."""
    out = tmp_path_factory.mktemp("demos") / "d.h5"
    collect(1, str(out), cfg, seed=0, keep_failures=True, log=lambda *_: None)
    return load_demos(str(out), successful_only=False)[0]


def _sac(env, tmp_path, **kw):
    return build_sac(env, str(tmp_path / "log"), device="cpu", buffer_size=kw.pop("buffer_size", 5000), **kw)


def test_make_vec_env_and_build_sac(cfg, env, tmp_path):
    venv = make_vec_env(cfg, seed=0)
    assert venv.num_envs == 1
    assert venv.observation_space.shape == env.observation_space.shape and venv.action_space == env.action_space
    model = _sac(venv, tmp_path)
    assert model.replay_buffer.buffer_size == 5000 and model.gamma == 0.99
    assert [m.out_features for m in model.actor.latent_pi if hasattr(m, "out_features")] == [256, 256]
    assert model.ent_coef_optimizer is None and np.isclose(float(model.ent_coef_tensor), 0.01)   # default: fixed
    assert (tmp_path / "log").is_dir()
    auto = _sac(venv, tmp_path / "auto", ent_coef="auto_0.01", target_entropy=-8.0)
    assert auto.ent_coef_optimizer is not None and auto.target_entropy == -8.0
    assert np.isclose(float(th.exp(auto.log_ent_coef)), 0.01)
    venv.close()


def test_prefill_buffer_matches_demos(env, demos, tmp_path):
    model = _sac(env, tmp_path)
    n = prefill_buffer(model, demos)
    buf = model.replay_buffer
    assert n == len(demos["obs"]) and buf.pos == n
    assert np.allclose(buf.observations[:n, 0], demos["obs"]) and np.allclose(buf.next_observations[:n, 0], demos["next_obs"])
    assert np.allclose(buf.actions[:n, 0], demos["actions"]) and np.allclose(buf.rewards[:n, 0], demos["rewards"])
    end = demos["terminated"] | demos["truncated"]
    assert np.array_equal(buf.dones[:n, 0].astype(bool), end)
    assert np.array_equal(buf.timeouts[:n, 0].astype(bool), demos["truncated"] & ~demos["terminated"])


@pytest.mark.parametrize("ent_coef", ["auto_0.01", 0.01])
def test_critic_warmup_freezes_actor_and_temperature(env, demos, tmp_path, ent_coef):
    model = _sac(env, tmp_path, ent_coef=ent_coef)
    prefill_buffer(model, demos)
    actor0 = [p.detach().clone() for p in model.actor.parameters()]
    critic0 = [p.detach().clone() for p in model.critic.parameters()]
    auto = isinstance(ent_coef, str)
    ent0 = (model.log_ent_coef if auto else model.ent_coef_tensor).detach().clone()
    critic_warmup(model, 50, batch_size=64)
    assert all(th.equal(a, b) for a, b in zip(actor0, model.actor.parameters()))
    assert th.equal(ent0, (model.log_ent_coef if auto else model.ent_coef_tensor).detach())   # temperature untouched
    assert not all(th.equal(a, b) for a, b in zip(critic0, model.critic.parameters()))
    assert (model.ent_coef_optimizer is not None) == auto and all(p.requires_grad for p in model.actor.parameters())


def test_load_actor_from_bc_checkpoint(env, demos, tmp_path):
    bc = _sac(env, tmp_path / "bc", ent_coef="auto_0.01")
    pretrain_actor(bc, demos["obs"], demos["expert_actions"], epochs=3, batch_size=64, log=lambda *_: None)
    with th.no_grad():
        bc.log_ent_coef.fill_(3.0)                                         # must not be carried over
    bc.save(tmp_path / "bc_sac.zip")
    model = _sac(env, tmp_path / "rl", ent_coef="auto_0.01")
    critic0 = [p.detach().clone() for p in model.critic.parameters()]
    load_actor(model, str(tmp_path / "bc_sac.zip"))
    obs = demos["obs"][:20]
    assert np.allclose(model.predict(obs, deterministic=True)[0], bc.predict(obs, deterministic=True)[0], atol=1e-6)
    assert all(th.equal(a, b) for a, b in zip(critic0, model.critic.parameters()))
    assert np.isclose(float(th.exp(model.log_ent_coef)), 0.01)


def test_short_learn_and_evaluate(cfg, env, tmp_path):
    model = _sac(env, tmp_path)
    model.learn(200)
    assert model.num_timesteps == 200 and model.replay_buffer.pos == 200
    rate = evaluate(lambda obs, e: model.predict(obs, deterministic=True)[0], cfg, episodes=1)
    assert 0.0 <= rate <= 1.0


def test_masked_layernorm_critic(env, demos, tmp_path):
    """Default critic: LayerNorm in every hidden layer, blind to the idle arm's action dims, kept through save / load."""
    from stable_baselines3 import SAC
    model = _sac(env, tmp_path)
    q = model.critic.q_networks[0]
    assert sum(isinstance(m, th.nn.LayerNorm) for m in q) == 2
    obs = th.as_tensor(demos["obs"][:64], dtype=th.float32)
    act = th.as_tensor(demos["actions"][:64], dtype=th.float32)
    sl = env.obs_layout["active_arm"]
    flags = obs[:, sl]
    idle = th.cat([th.zeros(64, 1), (1 - flags[:, :1]).expand(-1, 6), (1 - flags[:, 1:2]).expand(-1, 6)], dim=1)
    noisy = act + idle * (th.rand_like(act) * 2 - 1)                    # change only the ignored entries
    with th.no_grad():
        assert all(th.allclose(a, b) for a, b in zip(model.critic(obs, act), model.critic(obs, noisy)))
        if (flags.sum(1) == 1).any():                                   # ... but the active arm's entries matter
            active_noise = act + (1 - idle) * 0.5
            assert not th.allclose(model.critic(obs, act)[0], model.critic(obs, active_noise)[0])
    model.save(tmp_path / "m.zip")
    loaded = SAC.load(tmp_path / "m.zip", device="cpu")
    with th.no_grad():
        assert th.allclose(loaded.critic(obs, noisy)[0], model.critic(obs, noisy)[0], atol=1e-6)
    assert isinstance(loaded.critic, type(model.critic))

"""Tests of the training package (common, train_sac, pretrain_bc path, evaluate); SB3 + torch, real scene."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

import torch as th  # noqa: E402

from sysmic_rl.imitation.bc import pretrain_actor  # noqa: E402
from sysmic_rl.imitation.collect import collect  # noqa: E402
from sysmic_rl.imitation.dataset import load_demos, rewards_match, rewrite_rewards  # noqa: E402
from sysmic_rl.training.common import build_sac, make_vec_env  # noqa: E402
from sysmic_rl.training.evaluate import evaluate  # noqa: E402
from sysmic_rl.imitation.dataset import relabel_rewards  # noqa: E402
from sysmic_rl.training.sac_bc import q_bounds  # noqa: E402
from sysmic_rl.training.train_sac import critic_warmup, load_actor, prefill_buffer  # noqa: E402


@pytest.fixture(scope="module")
def demo_file(cfg, tmp_path_factory):
    """One recorded expert episode (kept even if it fails)."""
    out = tmp_path_factory.mktemp("demos") / "d.h5"
    collect(1, str(out), cfg, seed=0, keep_failures=True, log=lambda *_: None)
    return str(out)


@pytest.fixture(scope="module")
def demos(demo_file):
    return load_demos(demo_file, successful_only=False)[0]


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


def test_relabel_rewards_replays_exactly(cfg, demo_file, demos):
    """Replaying the demo under the same reward reproduces the stored rewards; a bigger success bonus changes only the
    success step."""
    import copy
    from sysmic_rl.env import SysmicBotEnv
    assert np.allclose(relabel_rewards(demo_file, SysmicBotEnv(cfg)), demos["rewards"])
    c = copy.deepcopy(cfg)
    c.reward.success = cfg.reward.success + 100.0
    diff = relabel_rewards(demo_file, SysmicBotEnv(c)) - demos["rewards"]
    n_succ = int(np.isclose(diff, 100.0).sum())
    assert n_succ <= 1 and np.allclose(np.delete(diff, np.where(np.isclose(diff, 100.0))), 0.0)


def test_reward_config_recorded_and_rewritten(cfg, demo_file, tmp_path):
    """collect() records the reward configuration; rewrite_rewards() updates rewards + record in place, so train_sac
    only relabels files whose rewards do not match the run's reward."""
    import copy
    import shutil
    from sysmic_rl.env import SysmicBotEnv
    assert rewards_match(demo_file, cfg.reward)
    c = copy.deepcopy(cfg)
    c.reward.success = cfg.reward.success + 100.0
    assert not rewards_match(demo_file, c.reward)
    f2 = str(tmp_path / "copy.h5")
    shutil.copy(demo_file, f2)
    r = rewrite_rewards(f2, SysmicBotEnv(c))
    assert rewards_match(f2, c.reward) and np.allclose(load_demos(f2, successful_only=False)[0]["rewards"], r)


def test_q_bounds_and_target_clip(env, demos, tmp_path):
    lo, hi = q_bounds(env.cfg.reward, 0.99)
    rw = env.cfg.reward
    assert hi == pytest.approx((rw.reach + rw.grasp + rw.lift + rw.goal + rw.place + rw.release) / 0.01 + rw.success)
    assert lo < 0 < hi
    q = {}
    for clip in (None, (-0.5, 0.5)):                                    # demo rewards are ~1-10 per step
        model = _sac(env, tmp_path)
        model.q_clip = clip
        prefill_buffer(model, demos)
        model.train(gradient_steps=400, batch_size=64)
        o = th.as_tensor(demos["obs"][:256]); a = th.as_tensor(demos["actions"][:256])
        with th.no_grad():
            q[clip] = th.cat(model.critic(o, a), 1).abs().mean().item()
    assert q[(-0.5, 0.5)] < 1.0 < q[None]


def test_bc_term_pulls_the_actor_to_the_demos(env, demos, tmp_path):
    model = _sac(env, tmp_path)
    prefill_buffer(model, demos)
    obs, lab = demos["obs"], demos["expert_actions"]
    o = th.as_tensor(obs)
    with th.no_grad():
        before = ((model.actor(o, deterministic=True).numpy() - lab) ** 2).mean()
    model.set_bc(obs, lab, weight=10.0, final=10.0, decay=1)
    assert model.current_bc_weight() == 10.0
    model.train(gradient_steps=300, batch_size=64)
    with th.no_grad():
        after = ((model.actor(o, deterministic=True).numpy() - lab) ** 2).mean()
    assert after < 0.5 * before


def test_best_success_callback_saves_named_models(cfg, tmp_path):
    """Each new best is saved flat as models/sysmic_rl_<offset + steps>_<success %>.zip (+ best_model.zip), and
    models/ is pruned to the top `keep` by score."""
    import copy
    from sysmic_rl.training.train_sac import BestSuccessCallback
    c = copy.deepcopy(cfg)
    c.task.max_episode_steps = 20                                       # short eval episodes (no success possible)
    env, eval_env = make_vec_env(c, 0), make_vec_env(c, 1)
    models = tmp_path / "models"
    models.mkdir()
    (models / "sysmic_rl_100_0.zip").touch()                            # an older, weaker model: pruned
    model = _sac(env, tmp_path)
    cb = BestSuccessCallback(eval_env, str(tmp_path / "out"), models_dir=str(models), step_offset=1000, keep=1,
                             eval_freq=40, n_eval_episodes=1, deterministic=True, verbose=0)
    model.learn(80, callback=cb)
    # at 80 steps success ties at 0 %; it is a new best only if the mean return is higher
    assert cb.best_path in {str(models / f"sysmic_rl_{t}_0.zip") for t in (1040, 1080)}
    assert sorted(p.name for p in models.iterdir()) == [cb.best_path.split("/")[-1]]   # keep=1: only the best stays
    assert (tmp_path / "out" / "best_model.zip").exists() and cb.best_success == 0.0


def test_model_score_and_ranking(tmp_path):
    """Score = w x success + (1 - w) x steps / max steps; only flat sysmic_rl_<steps>_<succ>.zip files count."""
    from sysmic_rl.training.train_sac import find_best_models, model_score
    assert model_score(40, 320_000, 320_000) == pytest.approx(0.8 * 0.40 + 0.2)
    assert model_score(35, 140_000, 320_000) == pytest.approx(0.8 * 0.35 + 0.2 * 140 / 320)
    for name in ["sysmic_rl_80000_35.zip", "sysmic_rl_140000_35.zip", "sysmic_rl_320000_40.zip", "sysmic_rl_80000_50.zip",
                 "sub/sysmic_rl_900000_90.zip", "final.zip", "other_10_20.zip"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    names = [p.split("/")[-1] for p, *_ in find_best_models(tmp_path)]  # subfolder and foreign names ignored
    assert names == ["sysmic_rl_320000_40.zip", "sysmic_rl_80000_50.zip", "sysmic_rl_140000_35.zip",
                     "sysmic_rl_80000_35.zip"]
    by_success = [p.split("/")[-1] for p, *_ in find_best_models(tmp_path, k=2, w=1.0)]
    assert by_success == ["sysmic_rl_80000_50.zip", "sysmic_rl_320000_40.zip"]
    assert find_best_models(tmp_path / "missing") == []


def test_prune_models_keeps_the_top_by_score(tmp_path):
    from sysmic_rl.training.train_sac import find_best_models, prune_models
    for st, sc in [(20_000, 15), (40_000, 25), (60_000, 25), (80_000, 35), (140_000, 35), (320_000, 40)]:
        (tmp_path / f"sysmic_rl_{st}_{sc}.zip").touch()
    (tmp_path / "notes.txt").touch()
    removed = prune_models(tmp_path, keep=3, log=None)
    assert sorted(removed) == ["sysmic_rl_20000_15.zip", "sysmic_rl_40000_25.zip", "sysmic_rl_60000_25.zip"]
    assert len(find_best_models(tmp_path)) == 3 and (tmp_path / "notes.txt").exists()


def test_load_full_copies_actor_and_critic(env, demos, tmp_path):
    from sysmic_rl.training.train_sac import load_full
    src = _sac(env, tmp_path / "src")
    prefill_buffer(src, demos)
    src.train(gradient_steps=50, batch_size=64)                         # make it differ from a fresh model
    src.save(tmp_path / "src.zip")
    dst = _sac(env, tmp_path / "dst")
    load_full(dst, str(tmp_path / "src.zip"))
    o, a = th.as_tensor(demos["obs"][:32]), th.as_tensor(demos["actions"][:32])
    with th.no_grad():
        assert th.allclose(src.actor(o, deterministic=True), dst.actor(o, deterministic=True))
        for q_s, q_d in zip(src.critic(o, a), dst.critic(o, a)):
            assert th.allclose(q_s, q_d)
        for q_s, q_d in zip(src.critic_target(o, a), dst.critic_target(o, a)):
            assert th.allclose(q_s, q_d)


def test_pick_best_model_by_score_or_verified(cfg, env, tmp_path, capsys):
    """By score from the names; with verify_episodes, evaluates the candidates (2 short episodes, worker processes)."""
    import copy
    from sysmic_rl.training.train_sac import pick_best_model
    c = copy.deepcopy(cfg)
    c.task.max_episode_steps = 15
    c.scene.reach_samples = 3000
    for i, name in enumerate(("sysmic_rl_100_10.zip", "sysmic_rl_200_20.zip")):
        _sac(env, tmp_path / f"log{i}").save(tmp_path / name)
    assert pick_best_model(tmp_path) == str(tmp_path / "sysmic_rl_200_20.zip")          # score only: instant
    best = pick_best_model(tmp_path, verify_episodes=2, k=2, cfg=c)
    assert best in {str(tmp_path / "sysmic_rl_100_10.zip"), str(tmp_path / "sysmic_rl_200_20.zip")}
    assert "verified (2 ep)" in capsys.readouterr().out

"""Tests of the imitation package (planner, expert, dataset, collect, bc) on the real scene; fixtures in conftest.py."""
import copy

import numpy as np
import pytest

from sysmic_rl.imitation.collect import collect
from sysmic_rl.imitation.dataset import DemoWriter, load_demos
from sysmic_rl.imitation.expert import PHASE_NAMES, ScriptedExpert, _Move
from sysmic_rl.imitation.planner import MotionPlanner

# seed per utensil at which the expert completes the task with the test config (conftest: 30 000-sample reach cloud)
SUCCESS_SEEDS = {"plate": 1, "bowl": 0, "tumbler": 0, "ramekin": 1}


def _arm_mask(env):
    m = np.zeros(13, dtype=bool)
    for s in env.sides:
        m[env.sl[s].start:env.sl[s].stop - 1] = True          # the active arms' 5 joints (not the gripper)
    return m


def test_expert_runs_bimanual_and_single(env):
    ex = ScriptedExpert()
    for name in ("plate", "bowl"):
        env.reset(seed=1, options={"object": name}); ex.reset()
        for _ in range(60):
            a = ex.act(env)
            assert a.shape == (13,) and a.dtype == np.float32 and np.all(np.abs(a) <= 1.0)
            assert np.all(a[~(env.action_mask > 0)] == 0)          # nothing sent to the inactive arm
            env.step(a)


def test_min_jerk_move_profile(env):
    """A move starts and ends at rest, never exceeds its peak speed and ends exactly at its last waypoint."""
    env.reset(seed=0, options={"object": "tumbler"})
    mask = _arm_mask(env)
    q1 = env.target.copy()
    q1[mask] = np.clip(q1[mask] + 0.4, env.lo[mask], env.hi[mask])
    vmax = 0.6
    mv = _Move(env, [q1], vmax, 0.02)
    pts = [env.target.copy()]
    while not mv.done:
        pts.append(mv.next())
    speed = np.max(np.abs(np.diff(pts, axis=0)) / env.act_scale, axis=1)      # per step, in full-speed units
    assert speed.max() <= vmax + 1e-9
    assert speed[0] < 0.05 * vmax and speed[-1] < 0.05 * vmax
    assert np.allclose(pts[-1][mask], q1[mask]) and np.allclose(pts[-1][~mask], pts[0][~mask])


def test_expert_action_inverts_ema(env):
    """_action() undoes the env's EMA smoothing: one step later the joint targets are exactly where asked."""
    env.reset(seed=0, options={"object": "tumbler"})
    mask = _arm_mask(env)
    q_des = env.target.copy()
    # a step the smoothed action can make without clipping: from rest the EMA moves at most ema_alpha * act_scale
    q_des[mask] += 0.002 * np.sign(0.5 * (env.lo[mask] + env.hi[mask]) - q_des[mask])
    env.step(ScriptedExpert()._action(env, q_des))
    assert np.allclose(env.target[mask], q_des[mask], atol=1e-6)


@pytest.mark.parametrize("name", ["plate", "tumbler"])
def test_planner_grasp_path_is_collision_free(env, name):
    env.reset(seed=SUCCESS_SEEDS[name], options={"object": name})
    pl = MotionPlanner(env)
    q0 = env.joint_pos()
    path = pl.plan_grasp(q0)
    assert path is not None, pl.why
    for qa, qb in zip([q0] + path[:-1], path):
        assert pl.segment_free(qa, qb, allow_obj=True), pl.hit       # the last segment may touch the object (pinch)
    plan = env.grasp_plan()
    for s in env.sides:                                               # the final pose puts each hand on its grasp point
        p, _, _ = pl.frame(path[-1], s)
        assert np.linalg.norm(p - plan[s][0]) < 0.005, (s, np.linalg.norm(p - plan[s][0]))


@pytest.mark.parametrize("name", list(SUCCESS_SEEDS))
def test_expert_completes_episodes(env, name):
    """End-to-end regression of planner + expert + env: a full successful pick-and-place per utensil."""
    env.reset(seed=SUCCESS_SEEDS[name], options={"object": name})
    ex = ScriptedExpert()
    for _ in range(env.cfg.task.max_episode_steps):
        _, _, term, trunc, info = env.step(ex.act(env))
        if term or trunc:
            break
    assert info["success"], (name, PHASE_NAMES[ex.phase], ex.planner.why)


def test_dataset_roundtrip_and_filter(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "d.h5"
    eps = []
    with DemoWriter(path) as w:
        for T, ok in ((5, True), (3, False), (4, True)):
            obs = rng.standard_normal((T + 1, 7)).astype(np.float32)
            act = rng.uniform(-1, 1, (T, 13)).astype(np.float32)
            w.write_episode(obs, act, act * 0.5, rng.standard_normal(T), [False] * (T - 1) + [ok], [False] * T,
                            success=ok, object="plate", arm="both")
            eps.append((obs, act, ok))
    d, n = load_demos(path)                                            # successful only (default)
    assert n == 2 and len(d["obs"]) == 5 + 4
    assert np.allclose(d["obs"][:5], eps[0][0][:-1]) and np.allclose(d["next_obs"][:5], eps[0][0][1:])
    assert np.allclose(d["actions"][:5], eps[0][1]) and np.allclose(d["expert_actions"][:5], eps[0][1] * 0.5)
    d_all, n_all = load_demos(path, successful_only=False)
    assert n_all == 3 and len(d_all["obs"]) == 12
    _, n_one = load_demos(path, max_episodes=1)
    assert n_one == 1


def test_collect_and_load(cfg, env, tmp_path):
    out = tmp_path / "d.h5"
    collect(2, str(out), cfg, noise=0.0, seed=0, keep_failures=True, log=lambda *_: None)
    d, n = load_demos(str(out), successful_only=False)
    assert n == 2 and d["obs"].shape[1] == env.observation_space.shape[0]
    assert d["actions"].shape[1] == 13 and len(d["obs"]) == len(d["rewards"]) == len(d["next_obs"])


class _ConstantPolicy:
    """Stand-in for an SB3 model in DAgger mode."""
    def predict(self, obs, deterministic=True):
        return np.full(13, 0.25, dtype=np.float32), None


def test_collect_dagger_mode_keeps_failures(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c.task.max_episode_steps = 30                                      # the constant policy never succeeds
    out = tmp_path / "dagger.h5"
    stats = collect(2, str(out), c, seed=0, policy=_ConstantPolicy(), beta=0.0, log=lambda *_: None)
    assert stats["fail"] == 2
    d, n = load_demos(str(out), successful_only=False)
    assert n == 2 and np.allclose(d["actions"], 0.25)                  # the policy drove every step ...
    assert not np.allclose(d["expert_actions"], 0.25)                  # ... while the expert still labelled them


def test_bc_pretrain_reduces_val_mse(env, cfg, tmp_path):
    pytest.importorskip("torch")
    sac = pytest.importorskip("stable_baselines3")
    from sysmic_rl.imitation.bc import pretrain_actor
    out = tmp_path / "d.h5"
    collect(1, str(out), cfg, seed=0, keep_failures=True, log=lambda *_: None)
    d, _ = load_demos(str(out), successful_only=False)
    model = sac.SAC("MlpPolicy", env, buffer_size=1000, policy_kwargs=dict(net_arch=[64, 64]), device="cpu", seed=0)
    log = []
    res = pretrain_actor(model, d["obs"], d["expert_actions"], epochs=20, batch_size=64, log=log.append)
    first = float(log[0].split("val_mse")[1].split()[0])
    assert res["val_mse"] < first

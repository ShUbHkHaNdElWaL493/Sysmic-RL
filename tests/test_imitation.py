"""Tests of the imitation package (planner, expert, dataset, collect, bc) on the real scene; fixtures in conftest.py."""
import copy

import h5py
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


def test_stage_cues_follow_the_expert(env):
    """Along a successful expert episode the stage flags switch on in task order, and while the object goes up the
    sub-goal points straight up (the cues that let a cloned policy carry across and release)."""
    env.reset(seed=SUCCESS_SEEDS["bowl"], options={"object": "bowl"})
    ex, first, up_ok = ScriptedExpert(), {}, []
    names = ["at_grasp_pose", "grasped", "at_carry_height", "above_goal", "resting_at_goal"]
    for t in range(env.cfg.task.max_episode_steps):
        obs, _, term, trunc, info = env.step(ex.act(env))
        flags, sub = obs[env.obs_layout["stage_flags"]], obs[env.obs_layout["subgoal_rel"]]
        for k, f in zip(names, flags):
            if f and k not in first:
                first[k] = t
        if flags[1] and not flags[2] and not flags[3]:                  # grasped, on the way up
            up_ok.append(sub[2] > 0 and np.linalg.norm(sub[:2]) < 1e-6)
        if term or trunc:
            break
    assert info["success"]
    # (at_grasp_pose is not checked: contact usually happens while the hands are still > 1 cm from the planned point)
    assert first["grasped"] < first["at_carry_height"] < first["above_goal"] <= first["resting_at_goal"], first
    assert up_ok and all(up_ok)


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
    d_ph, _ = load_demos(path, successful_only=False, drop_phases=(7,))  # no phases stored: drop_phases is a no-op
    assert len(d_ph["obs"]) == 12


def test_dataset_phases_drop_hold_still_steps(tmp_path):
    path = tmp_path / "p.h5"
    obs = np.arange(6 * 2, dtype=np.float32).reshape(6, 2)
    act = np.tile(np.arange(5, dtype=np.float32)[:, None], (1, 13))
    phases = [1, 1, 3, 7, 7]                                            # approach, approach, carry, fail, fail
    with DemoWriter(path) as w:
        w.write_episode(obs, act, act, np.zeros(5), [False] * 5, [False] * 4 + [True], phases=phases, success=False)
    d, _ = load_demos(path, successful_only=False)
    assert len(d["obs"]) == 5
    d, _ = load_demos(path, successful_only=False, drop_phases=(6, 7))
    assert len(d["obs"]) == 3 and np.allclose(d["actions"][:, 0], [0, 1, 2])
    assert np.allclose(d["obs"], obs[:3]) and np.allclose(d["next_obs"], obs[1:4])  # pairs stay aligned
    assert list(d["phases"]) == [1, 1, 3]                               # phases come back with the steps


def test_collect_and_load(cfg, env, tmp_path):
    out = tmp_path / "d.h5"
    collect(2, str(out), cfg, noise=0.0, seed=0, keep_failures=True, log=lambda *_: None)
    d, n = load_demos(str(out), successful_only=False)
    assert n == 2 and d["obs"].shape[1] == env.observation_space.shape[0]
    assert d["actions"].shape[1] == 13 and len(d["obs"]) == len(d["rewards"]) == len(d["next_obs"])


def test_collect_forced_object_and_replay(cfg, tmp_path):
    """collect(object_name=...) uses that utensil every episode and records it, so a reward replay reproduces it."""
    from sysmic_rl.imitation.dataset import relabel_rewards
    out = tmp_path / "plate.h5"
    collect(2, str(out), cfg, noise=0.0, seed=3, keep_failures=True, object_name="plate", log=lambda *_: None)
    with h5py.File(out, "r") as f:
        eps = [f[k] for k in sorted(f.keys())]
        assert all(g.attrs["object"] == "plate" and g.attrs["arm"] == "both" and g.attrs["reset_object"] == "plate"
                   for g in eps)
    d, _ = load_demos(str(out), successful_only=False)
    # replay in a fresh env, as train_sac / dataset --relabel do (the shared test env has seen resets with special
    # options such as forced table poses, which other tests leave behind)
    from sysmic_rl.env import SysmicBotEnv
    assert np.allclose(relabel_rewards(str(out), SysmicBotEnv(cfg)), d["rewards"])


def test_load_many_skips_empty_files(tmp_path):
    """A demo file without stored episodes (every episode failed) is skipped, not fatal; all empty raises."""
    from sysmic_rl.imitation.dataset import load_many
    full, empty = tmp_path / "full.h5", tmp_path / "empty.h5"
    with DemoWriter(full) as w:
        w.write_episode(np.zeros((3, 4)), np.zeros((2, 13)), np.zeros((2, 13)), np.zeros(2), [False, True],
                        [False, False], success=True)
    DemoWriter(empty).close()
    msgs = []
    parts = load_many([str(empty), str(full)], log=msgs.append)
    assert len(parts) == 1 and len(parts[0]["obs"]) == 2 and "skipped" in msgs[0]
    with pytest.raises(ValueError):
        load_many([str(empty)], log=None)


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
    with h5py.File(out, "r") as f:                                     # the expert's phase is stored per step
        g = f[sorted(f.keys())[0]]
        assert g["phases"].shape == g["rewards"].shape and set(g["phases"][:]) <= set(range(8))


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


def test_bc_weights_pull_the_weighted_entries(env):
    """A large weight on one action entry makes BC fit that entry (here: a label only some samples carry)."""
    pytest.importorskip("torch")
    sac = pytest.importorskip("stable_baselines3")
    from sysmic_rl.imitation.bc import pretrain_actor
    rng = np.random.default_rng(0)
    n, D = 2000, env.observation_space.shape[0]
    obs = rng.standard_normal((n, D)).astype(np.float32)
    lab = np.zeros((n, 13), np.float32)
    rare = obs[:, 0] > 1.5                                              # ~7 % of the samples
    lab[rare, 6] = -0.6                                                 # e.g. "open the left gripper"
    errs = []
    for w6 in (1.0, 30.0):
        model = sac.SAC("MlpPolicy", env, buffer_size=10, policy_kwargs=dict(net_arch=[64, 64]), device="cpu", seed=0)
        w = np.ones_like(lab); w[rare, 6] = w6
        pretrain_actor(model, obs, lab, epochs=15, batch_size=128, weights=w, log=lambda *_: None)
        pred = model.actor(__import__("torch").as_tensor(obs[rare]), deterministic=True).detach().numpy()
        errs.append(float(np.mean((pred[:, 6] + 0.6) ** 2)))
    assert errs[1] < errs[0]

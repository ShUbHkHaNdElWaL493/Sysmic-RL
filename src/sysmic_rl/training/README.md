# `sysmic_rl.training` — the learner

Builds the SAC agent, pre-trains its actor on demonstrations, fine-tunes it with RL and measures any policy. Needs
stable-baselines3 (SB3) and PyTorch; imports `env` and `imitation` (never the other way round).

```
training/
├── common.py        make_vec_env() and build_sac(): the shared setup
├── pretrain_bc.py   behaviour cloning CLI: fresh SAC model + imitation.bc.pretrain_actor() → bc_sac.zip
├── train_sac.py     demo-seeded SAC fine-tuning (the long run)
└── evaluate.py      success rate of the expert, a BC model or an RL model
```

**SAC in brief.** An off-policy actor-critic for continuous actions: the actor is updated towards actions two critics rate highly,
plus an entropy bonus (temperature `ent_coef`, tuned automatically) that keeps it exploring. Because it learns from a replay buffer,
expert demonstrations can be put in it directly. Its deterministic action is `tanh(mean)`, exactly what BC trains.

---

## `common.py`

`make_vec_env(cfg=None, seed=0)` — a `DummyVecEnv` with one `Monitor`-wrapped `SysmicBotEnv` (`Monitor` logs return, length and
`is_success`). Exactly one env: `prefill_buffer` assumes it. Observations are already normalised inside the env — no `VecNormalize`
(it would desynchronise BC and RL).

`build_sac(env, log_dir, device="auto", ent_init=0.01, lr=3e-4, net=(256, 256), buffer_size=1_000_000)`:

| Setting | Value | Note |
|---|---|---|
| `learning_rate` | 3e-4 | 1e-4 if training is unstable |
| `buffer_size` | 1 M | ~0.9 GB (106-D observations stored twice); must hold the demos + the online data to keep |
| `learning_starts`, `batch_size` | 0, 256 | learn from the first step (the buffer starts with demos) |
| `gamma`, `tau` | 0.99, 0.005 | ~100-step horizon vs 700-step episodes (expert successes take ~560–610 steps): the dense reward terms carry the signal |
| `train_freq`, `gradient_steps` | 1, 1 | one update per env step |
| `ent_coef` | `auto_0.01` | starts small so the BC policy isn't drowned in noise |
| `net_arch` | pi = qf = (256, 256) | a BC checkpoint only loads into the same size |

The logger (stdout + TensorBoard in `log_dir`) is set explicitly so warm-up and training land in the same run.

---

## `pretrain_bc.py` — behaviour cloning

```bash
uv run python -m sysmic_rl.training.pretrain_bc --demos data/demos.h5 data/dagger1.h5 --out runs/bc --epochs 100   # [--device cuda]
```
Builds a fresh SAC model, trains its actor with `imitation.bc.pretrain_actor()` on the successful episodes' `expert_actions` (see the
imitation README), and saves `runs/bc/bc_sac.zip`. Flags: `--demos` (one or more files), `--out`, `--epochs`, `--device`, `--scene-xml`.

## `train_sac.py` — demo-seeded fine-tuning

```bash
uv run python -m sysmic_rl.training.train_sac --demos data/demos.h5 data/dagger1.h5 --init runs/bc2/bc_sac.zip --out runs/sac
```

| Flag | Default | Meaning |
|---|---|---|
| `--demos` | none | demo files put into the replay buffer (all episodes, failures included) |
| `--init` | none | BC checkpoint: its **actor only** is loaded (without it: RL from scratch) |
| `--steps` | 1 000 000 | online environment steps |
| `--warmup` | 20 000 | critic-only gradient steps after the pre-fill (0 = skip) |
| `--buffer` | 1 000 000 | replay buffer size |
| `--out`, `--device`, `--scene-xml` | `runs/sac`, auto, — | output folder, `cpu` / `cuda`, scene override |

Order of operations:
1. Build the agent, a training env and an eval env (different seeds).
2. **`load_actor()`** copies the actor from `--init`; the critic stays freshly initialised and the temperature restarts at `ent_init`.
3. **`prefill_buffer()`** adds every demo transition with its stored reward, the *executed* action and `done` / time-limit flags
   matching the env (`TimeLimit.truncated` only for timeouts), so the critic sees reward-bearing states from the start.
4. **`critic_warmup()`** trains the critics only: the actor **and the entropy temperature** are frozen. A random critic must not
   reshape the BC actor, and the temperature must not drift while the actor cannot respond (without the freeze it moved from 0.01
   to 0.0022 in 5 000 warm-up steps on a BC actor).
5. **`model.learn()`** with `CheckpointCallback` (every 100 k steps) and `EvalCallback` (every 20 k steps: 20 deterministic
   episodes, `eval/success_rate`, keeps `best_model.zip`; ~40 % extra env steps).
6. Save `final.zip`. Outputs in `--out`: TensorBoard events, `best_model.zip`, `final.zip`, `sac_*_steps.zip`, `evaluations.npz`.

Speed: ~110 env steps/s on one CPU env with one gradient update per step, so 1 M steps take ~2.5 h (plus evaluation); 1 M steps
are only ~1 400 episodes.

### <a name="troubleshooting"></a>Troubleshooting
| Symptom | Likely reason | Try |
|---|---|---|
| Success drops to ~0 right after the start | critic not ready / too much entropy | `--warmup` 50–100 k; `ent_init` 0.001 or `lr` 1e-4 in `build_sac` |
| Never improves beyond BC | reward doesn't separate better from worse, or too little exploration | inspect `info["reward_terms"]`; `ent_init` 0.05 |
| Reward rises, success doesn't | reward hacking | rebalance `RewardConfig`, then **re-collect demos** |
| `critic_loss` explodes | reward scale | scale rewards down (the success bonus 50 is the largest term) |
| Shape errors in `prefill_buffer` / `load_actor` | demos or checkpoint from another observation size / `net` | re-collect demos, re-run `pretrain_bc` |

## `evaluate.py` — measure success

```bash
uv run python -m sysmic_rl.training.evaluate --expert --episodes 200
uv run python -m sysmic_rl.training.evaluate --model runs/sac/best_model.zip --episodes 200 [--render]
```
Fixed seeds (1000 + i), so models are compared on the same episodes; deterministic actions. Prints success overall, per utensil and
per arm mode (`arm:both` = bimanual) and the mean return. Python: `evaluate(policy_fn, cfg, episodes, seed)` with
`policy_fn(obs, env) -> action` (give it a `.reset()` if it has state, like the expert). **Judge progress by success rate, not return**.

---

## Testing strategy

**1. Unit checks** (`tests/test_training.py`, part of `PYTHONPATH= uv run pytest`, ~40 s; skipped without torch / SB3):

| Test | Checks |
|---|---|
| `test_make_vec_env_and_build_sac` | one env with the env's spaces; SAC with (256, 256) actor, `ent_coef` 0.01, the requested buffer, a log dir |
| `test_prefill_buffer_matches_demos` | buffer rows equal the demo obs / next_obs / actions / rewards; `done` and timeout flags as the env sets them |
| `test_critic_warmup_freezes_actor_and_temperature` | after warm-up the actor and the temperature are unchanged, the critic has moved, gradients and the optimizer are restored |
| `test_load_actor_from_bc_checkpoint` | a saved BC model's actions are reproduced exactly; the critic is not overwritten; the temperature is reset |
| `test_short_learn_and_evaluate` | 200 steps of `model.learn()` on the real env; `evaluate()` returns a rate in [0, 1] |

`pretrain_actor()` itself is tested in `tests/test_imitation.py`.

**2. CLI smoke run** (minutes; run after changing any script — this is the full pipeline at toy size):
```bash
uv run python -m sysmic_rl.imitation.collect --episodes 4 --out /tmp/s/demos.h5
uv run python -m sysmic_rl.training.pretrain_bc --demos /tmp/s/demos.h5 --out /tmp/s/bc --epochs 3
uv run python -m sysmic_rl.training.train_sac --demos /tmp/s/demos.h5 --init /tmp/s/bc/bc_sac.zip --out /tmp/s/sac \
    --steps 3000 --warmup 300 --buffer 20000
uv run python -m sysmic_rl.training.evaluate --model /tmp/s/sac/final.zip --episodes 2
```
Expect every stage to finish and write its file; success is ~0 at this size.

**3. Real runs** — compare BC-only, BC + RL and RL-from-scratch (`train_sac` without `--demos` / `--init`) on the same `evaluate`
seeds; the expert's rate (78 %) is the reference.

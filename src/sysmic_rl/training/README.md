# `sysmic_rl.training` — the learner

Builds the SAC agent, pre-trains its actor on demonstrations, fine-tunes it with RL and measures any policy. Needs
stable-baselines3 (SB3) and PyTorch; imports `env` and `imitation` (never the other way round).

```
training/
├── common.py        make_vec_env() and build_sac(): the shared setup
├── policies.py      SysmicSACPolicy: LayerNorm critic that ignores the idle arm's action entries
├── sac_bc.py        SACBC: SAC + decaying BC term + clipped critic target; q_bounds(); relabel_rewards()
├── pretrain_bc.py   behaviour cloning CLI: fresh SAC model + imitation.bc.pretrain_actor() → bc_sac.zip
├── train_sac.py     demo-seeded SAC fine-tuning (the long run)
└── evaluate.py      success rate of the expert, a BC model or an RL model
```

**SAC in brief.** An off-policy actor-critic for continuous actions: the actor is updated towards actions two critics rate highly,
plus an entropy bonus (temperature `ent_coef`) that keeps it exploring. Because it learns from a replay buffer, expert demonstrations
can be put in it directly. Its deterministic action is `tanh(mean)`, exactly what BC trains.

**Pipeline:** `imitation.collect` (noisy expert demos) → `pretrain_bc` → `train_sac --init <bc> --demos <demos>` → `evaluate`.
DAgger is supported but not part of the recommended pipeline (it made BC worse with this expert, see the imitation README).

---

## `common.py`

`make_vec_env(cfg=None, seed=0)` — a `DummyVecEnv` with one `Monitor`-wrapped `SysmicBotEnv` (`Monitor` logs return, length and
`is_success`). Exactly one env: `prefill_buffer` assumes it. Observations are already normalised inside the env — no `VecNormalize`
(it would desynchronise BC and RL).

`build_sac(env, log_dir, device="auto", ent_coef=0.01, target_entropy="auto", lr=3e-4, net=(256, 256), buffer_size=1_000_000,
critic="masked_ln")` returns an `SACBC` (identical to SB3's SAC until its extras are switched on):

| Setting | Value | Note |
|---|---|---|
| `learning_rate` | 3e-4 | |
| `buffer_size` | 1 M | ~0.9 GB (114-D observations stored twice); must hold the demos + the online data to keep |
| `learning_starts`, `batch_size` | 0, 256 | learn from the first step (the buffer starts with demos) |
| `gamma`, `tau` | 0.99, 0.005 | ~100-step horizon vs 700-step episodes: the dense reward terms carry the signal |
| `train_freq`, `gradient_steps` | 1, 1 | one update per env step |
| `ent_coef` | 0.01 (fixed) | `"auto_<init>"` tunes it towards `target_entropy`; SB3's default target (−13) is far below a BC actor's entropy and the temperature grew without bound (0.01 → 11) |
| `critic` | `masked_ln` | `SysmicSACPolicy` (below); `mlp` = SB3's plain critic |
| `net_arch` | pi = qf = (256, 256) | a BC checkpoint only loads into the same size |

The logger (stdout + TensorBoard in `log_dir`) is set explicitly so warm-up and training land in the same run.

## `policies.py` — the critic
`SysmicSACPolicy` builds a `MaskedLayerNormCritic`: LayerNorm after every hidden layer (keeps Q bounded on actions the data never
covers, as in RLPD) and the idle arm's 6 action entries multiplied by 0 using the observation's `active_arm` flags (the env ignores
them, demos have 0 there, so the critic must not be fooled through them). Extra policy kwargs `active_slice`, `layer_norm` are saved
with the model.

## `sac_bc.py` — keeping RL close to the demos
* **BC term** (`model.set_bc(obs, labels, weight, final, decay, entry_weights)`): the actor loss becomes
  `(α log π − Q) / mean|Q| + w · weighted MSE(tanh(μ(s_demo)), a_expert)` on a demo batch (TD3+BC-style normalisation, so `w` is
  scale-free). `w` decays linearly from `weight` to `final` over `decay` steps. `entry_weights` can up-weight the gripper on close /
  release steps exactly as in BC.
* **Clipped target** (`model.q_clip = q_bounds(cfg.reward, gamma)`): the critic target is clipped to the reward's discounted return
  bounds, `[−collision_cap / (1−γ) − fail, (reach+grasp+lift+goal+place+release) / (1−γ) + success]` (e.g. [−310, 1050]).
* **`relabel_rewards(path, env)`** (in `imitation.dataset`, re-exported): replays every stored episode (`reset_seed` attribute, or a seed search for older files) in an env
  with another reward and returns the new rewards. Exact: the simulation is deterministic.
* Logged extras: `train/q_pi_mean`, `train/bc_weight`, `train/bc_mse`.

---

## `pretrain_bc.py` — behaviour cloning

```bash
uv run python -m sysmic_rl.training.pretrain_bc --demos data/fx_*.h5 --out runs/bc --device cuda
```
Builds a fresh SAC model, trains its actor with `imitation.bc.pretrain_actor()` and saves `runs/bc/bc_sac.zip`.

| Flag | Default | Meaning |
|---|---|---|
| `--demos` | (required) | expert files; successful episodes only |
| `--dagger` | none | DAgger files: all episodes, the expert's hold-still (DONE / FAIL) steps dropped |
| `--keep-hold-still` | off | keep those steps (ablation) |
| `--grip-weight` | 30 | loss weight of the gripper entries on close / release steps (needs recorded phases; 1 = off). 30 was best of 1 / 10 / 30 / 60 / 100 |
| `--epochs` | 200 | the validation loss still falls at 100 |
| `--out`, `--device`, `--scene-xml` | `runs/bc`, auto, — | |

## `train_sac.py` — demo-seeded fine-tuning

```bash
uv run python -m sysmic_rl.training.train_sac --init runs/bc/bc_sac.zip --demos data/fx_*.h5 --buffer 2000000 \
    --out runs/sac --steps 500000            # defaults: BC term 1.0 (constant), gripper weight 30, success bonus 1000
```

| Flag | Default | Meaning |
|---|---|---|
| `--demos` | none | demo files put into the replay buffer (all episodes, failures included) |
| `--init` | none | a SAC zip to start from (BC checkpoint or SAC model), or `best` = the best model in `--models-dir` by score (without it: RL from scratch) |
| `--init-mode` | `actor` | `actor`: copy the actor only (BC checkpoints; their critic is untrained); `full`: actor + critics (continue a SAC model) |
| `--score-weight` | 0.8 | model score = w × success rate + (1 − w) × training amount (steps ÷ the most-trained model's), for `--init best` and pruning |
| `--keep-models` | 5 | models kept in `--models-dir`: the top by score, the rest deleted after every save (0 = keep all) |
| `--verify-episodes`, `--best-k` | 0, 3 | `--init best`: also evaluate the top k over this many episodes and take the verified best (0 = score only) |
| `--prune-only` | — | print the ranking of `--models-dir`, prune it, exit |
| `--eval-freq`, `--eval-episodes` | 20 000, 20 | steps between evaluations (each may save a best model); episodes per evaluation |
| `--steps`, `--warmup`, `--buffer` | 1 M, 20 000, 1 M | online steps; critic-only gradient steps after the pre-fill (0 = skip); buffer size |
| `--ent-coef`, `--target-entropy` | 0.01, auto | fixed temperature, or `auto_<init>` with a target |
| `--lr`, `--critic` | 3e-4, masked_ln | |
| `--bc-weight`, `--bc-final`, `--bc-decay` | 1.0, = bc-weight (no decay), steps/2 | BC term in the actor loss (needs `--demos`; `--bc-weight 0` = plain SAC, which destroyed the BC policy) |
| `--grip-weight` | 30 | gripper weight inside the BC term (as in `pretrain_bc`) |
| `--no-q-clip` | off | do not clip the critic target |
| `--success-bonus`, `--no-hold-pay` | 1000 (config default), off | reward variants (see the env README: with a small bonus, holding a placed object pays more than releasing) |
| `--models-dir` | `models` | flat folder of saved models, `sysmic_rl_<training steps>_<success %>.zip` (no subfolders) |
| `--out`, `--device`, `--scene-xml` | `runs/sac`, auto, — | |

Order of operations:
1. Build the agent (`SACBC`), a training env and an eval env (different seeds), both with the chosen reward; set the target clip.
2. `--init best` picks a model by score (below). **`load_actor()`** (`--init-mode actor`) copies the actor; the critic stays
   freshly initialised. **`load_full()`** (`--init-mode full`) copies actor + critics + target critics, to continue a SAC model.
   The temperature, optimizers and buffer are always the new run's.
3. **`prefill_buffer()`** adds every demo transition with the *executed* action and `done` / time-limit flags matching the env
   (`TimeLimit.truncated` only for timeouts). A file whose recorded reward configuration (`reward_config` attribute, written by
   `collect`) differs from the run's, or is missing, has its rewards recomputed by replay first (`relabel_rewards`, ~3 s per episode).
   To do that once and in place: `uv run python -m sysmic_rl.imitation.dataset --relabel data/*.h5`.
4. **`set_bc()`** with the successful demo episodes' labels (if `--bc-weight` > 0).
5. **`critic_warmup()`** trains the critics only: the actor **and the entropy temperature** are frozen (a random critic must not
   reshape the BC actor; an auto temperature drifted 0.01 → 0.0022 in 5 000 steps when not frozen).
6. **`model.learn()`** with `CheckpointCallback` (every 100 k steps) and **`BestSuccessCallback`** (every 20 k steps: 20
   deterministic episodes; ~40 % extra env steps). It keeps the model with the best **success rate** (ties: higher mean return),
   not SB3's best mean return, which can rise while success falls. Each new best is saved as `<out>/best_model.zip` and as
   `models/sysmic_rl_<training steps>_<success %>.zip`, then `models/` is pruned to the top `--keep-models`. Then `final.zip`.

### Saved models: `models/`
* **Name:** `sysmic_rl_<training steps>_<success %>.zip`, all in one flat folder. Training steps count the whole history: a run
  continued from `sysmic_rl_320000_40.zip` saves its first best after 20 k steps as `sysmic_rl_340000_<success>.zip`.
* **Score** (`model_score`): `0.8 × success / 100 + 0.2 × steps / max steps over the folder` (`--score-weight`). Success dominates;
  training amount breaks near-ties. `--init best` takes the top score; `--keep-models 5` keeps the top 5 and deletes the rest.
* The success in a name comes from 20 evaluation episodes (±10 %): e.g. R1b's `…_320000_40` was 34 % over 200 episodes and
  `…_140000_35` was 38 %. For a decision, `evaluate` the candidates (or `--verify-episodes 200`).

Speed: ~120 env steps/s for one run (~85 with three in parallel); 500 k steps ≈ 1.5–2 h.

### What made SAC fine-tuning fail, and the fixes (in order)
| Attempt (from a 0 %-success BC actor) | What happened | Fix |
|---|---|---|
| SB3 defaults, auto temperature | `ent_coef` 0.01 → 11, critic loss 1e6–1e7, 0 % | fixed `ent_coef` 0.01 |
| fixed temperature, plain critic | Q ≈ 9e4 (true values ≤ ~1000), actor chased it | LayerNorm critic + idle-arm masking |
| LayerNorm critic | Q bounded but still climbing; the actor drifted into collisions within 20 k steps (grasps 58 → 0 %) | BC term + clipped target; and first a BC actor that actually succeeds (20 %: noise, stage cues, gripper weight, expert fix) |

### BC weight: fade or keep
| Run (from the 20 % BC model) | BC weight | 20-episode evals | Best over 200 episodes |
|---|---|---|---|
| R1 | 1.0 → 0.1 over 250 k | 25–55 % until 220 k, then 0–5 % | 29 % (at 140 k) |
| R1b | 1.0 constant | 10–40 %, no collapse to 380 k | 38 % (at 140 k) |

| pilot | 0.4 constant | 5–50 %, no collapse to 300 k | 39 % (at 80 k), plate 22 % |

The default is therefore a constant weight (`--bc-final` = `--bc-weight`). 0.4 matched 1.0 in fewer steps; 1.0 stays the default
as the setting proven over the longer runs.

### Continuing from the best model, with 3× demos (the current best policy)
`--init best --init-mode full` from R1b's `sysmic_rl_320000_40` (34 % over 200 episodes), demos ≈ 4× (≈ 1 800 episodes incl.
≈ 530 plate-only), `--buffer 2000000`, BC weight 1.0, 500 k more steps. 20-episode evals 20–70 %; the best checkpoint,
**`sysmic_rl_620000_70`, scored 58 % over 200 episodes** (ramekin 74 %, bowl 60 %, tumbler 59 %, plate 34 %, left arm 61 %, right
67 %). The run's final model scored 42 %: keep the best checkpoint, not the last.

### Reward comparison
Three runs from the 20 % BC model (BC term 1.0 → 0.1 over 250 k steps, gripper weight 30, clipped target), `eval/success_rate`
(20 episodes per point):

| Reward | 20 k | 40 k | 60 k | 80 k | 100 k | 120 k | 140 k | then |
|---|---|---|---|---|---|---|---|---|
| **success bonus 1000 (R1)** | 25 % | 35 % | 20 % | 40 % | 20 % | 35 % | **55 %** | 30–35 % to 220 k, then 0–5 % (see below) |
| no pay for holding once placed (R2) | 0 % | 10 % | 5 % | 0 % | 10 % | 5 % | 0 % | stopped |
| success bonus 50 (R3, the old default) | 15 % | 10 % | 10 % | 20 % | 0 % | 5 % | 5 % | 0–5 % to 200 k, stopped |

R3's return kept rising while its success fell to 0 %: it learned to hold the placed object. R2 removes part of the holding pay but
still makes finishing worth less than continuing. The success bonus of 1000 is now the default (`RewardConfig.success`). All three
critics stayed inside their clip bounds (`q_pi_mean` ≈ 400–540).

**The BC term must not fade out.** R1 collapsed from 30–35 % to 0–5 % right after its BC weight reached the floor of 0.1 at 250 k
steps, with the critic still bounded: without the anchor the actor drifts away from the demos again. Its best checkpoint (140 k)
scored **29 % over 200 episodes** (BC start: 20 %; ramekin 44 %, bowl 32 %, tumbler 29 %, plate 7 % = the first bimanual successes).
The rerun keeps the weight at 1.0 (`--bc-final 1.0`).

### <a name="troubleshooting"></a>Troubleshooting
| Symptom | Likely reason | Try |
|---|---|---|
| Success drops right after the start | the actor follows an untrained critic | longer `--warmup`; larger `--bc-weight` or slower `--bc-decay` |
| Success collapses once the BC weight has decayed | the actor drifts from the demos without the anchor | `--bc-final` = `--bc-weight` (no decay) |
| `train/q_pi_mean` climbs towards the clip bound | critic overestimation on unseen actions | keep the clip; larger `--bc-weight` |
| `ent_coef` keeps growing (auto) | target entropy far below the actor's | fixed `--ent-coef 0.01`, or `--target-entropy` near the BC actor's log π |
| Places but stops releasing | holding pays more than finishing | `--success-bonus 1000` or `--no-hold-pay` |
| Reward rises, success doesn't | reward hacking | inspect `info["reward_terms"]`; change `RewardConfig` (demo rewards are relabelled automatically) |
| Shape errors in `prefill_buffer` / `load_actor` | demos or checkpoint from another observation size / `net` | re-collect demos, re-run `pretrain_bc` |

## `evaluate.py` — measure success

```bash
uv run python -m sysmic_rl.training.evaluate --expert --episodes 200
uv run python -m sysmic_rl.training.evaluate --model runs/sac/best_model.zip --episodes 200 [--render]
```
Default 200 episodes on fixed seeds (1000 + i), so models are compared on the same episodes; deterministic actions. Prints success overall, per utensil and
per arm mode (`arm:both` = bimanual) and the mean return. Python: `evaluate(policy_fn, cfg, episodes, seed)` with
`policy_fn(obs, env) -> action` (give it a `.reset()` if it has state, like the expert). **Judge progress by success rate, not return**
(gripper-weighted BC has a lower return but 20× the success).

---

## Testing strategy

**1. Unit checks** (`tests/test_training.py`, 16 tests, part of `PYTHONPATH= uv run pytest`, ~1–3 min; skipped without torch / SB3):

| Test | Checks |
|---|---|
| `test_make_vec_env_and_build_sac` | one env with the env's spaces; (256, 256) actor, fixed / auto temperature, the requested buffer, a log dir |
| `test_prefill_buffer_matches_demos` | buffer rows equal the demo obs / next_obs / actions / rewards; `done` and timeout flags as the env sets them |
| `test_critic_warmup_freezes_actor_and_temperature` (fixed, auto) | after warm-up the actor and the temperature are unchanged, the critic has moved, gradients and the optimizer are restored |
| `test_load_actor_from_bc_checkpoint` | a saved BC model's actions are reproduced exactly; the critic and temperature are not overwritten |
| `test_short_learn_and_evaluate` | 200 steps of `model.learn()` on the real env; `evaluate()` returns a rate in [0, 1] |
| `test_masked_layernorm_critic` | LayerNorm present; Q ignores the idle arm's entries but not the active arm's; save / load round trip |
| `test_relabel_rewards_replays_exactly` | replay reproduces the stored rewards; a bigger success bonus changes only the success step |
| `test_best_success_callback_saves_named_models` | each new best is saved flat as `sysmic_rl_<offset + steps>_<success %>.zip` (+ `best_model.zip`); the folder is pruned |
| `test_model_score_and_ranking` | the score formula and order; subfolders and foreign names ignored; `w = 1` = success only |
| `test_prune_models_keeps_the_top_by_score` | pruning keeps the top k and leaves other files alone |
| `test_load_full_copies_actor_and_critic` | `load_full` reproduces the source's actor, critics and target critics |
| `test_pick_best_model_by_score_or_verified` | score-only pick from names; with `verify_episodes`, candidates are evaluated in worker processes |
| `test_reward_config_recorded_and_rewritten` | `collect` records the reward configuration; `rewrite_rewards` updates rewards and record in place |
| `test_q_bounds_and_target_clip` | the bound formula; with a tight clip the critic stays inside it, without it Q grows past it |
| `test_bc_term_pulls_the_actor_to_the_demos` | the BC term halves the actor's error on the demo labels in 300 updates |

`pretrain_actor()` itself (incl. weights) is tested in `tests/test_imitation.py`.

**2. CLI smoke run** (~5 min; run after changing any script — the full pipeline at toy size):
```bash
S=/tmp/smoke
uv run python -m sysmic_rl.imitation.collect --episodes 4 --noise 0.5 --out $S/demos.h5
uv run python -m sysmic_rl.training.pretrain_bc --demos $S/demos.h5 --out $S/bc --epochs 3 --grip-weight 30
uv run python -m sysmic_rl.imitation.collect --episodes 2 --policy $S/bc/bc_sac.zip --beta 0.5 --out $S/dag.h5
uv run python -m sysmic_rl.training.pretrain_bc --demos $S/demos.h5 --dagger $S/dag.h5 --out $S/bc2 --epochs 2
uv run python -m sysmic_rl.training.train_sac --demos $S/demos.h5 --init $S/bc/bc_sac.zip --out $S/sac --steps 2000 \
    --warmup 200 --buffer 20000 --success-bonus 1000 --no-hold-pay --bc-weight 1 --grip-weight 30
uv run python -m sysmic_rl.training.evaluate --model $S/sac/final.zip --episodes 2
```
Expect every stage to finish and write its file; success is ~0 at this size.

**3. Real runs** — always 200 `evaluate` episodes on seeds 1000–1199, compared with the expert (85 %) and the BC model the run
started from; `tests/diagnostics/` explains failures (see the imitation README).

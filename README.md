# Sysmic RL

Pick-and-place for the simulated two-armed Sysmic robot: the RL vocabulary mapped to the code, how the three packages fit together,
and the workflow from a fresh checkout to a trained policy.

| Package | Doc | Purpose |
|---|---|---|
| `sysmic_rl.env` | [env/README.md](src/sysmic_rl/env/README.md) | The *world*: scene, utensils, the Gym environment, reward |
| `sysmic_rl.imitation` | [imitation/README.md](src/sysmic_rl/imitation/README.md) | The *teacher*: scripted expert, demo recording, behaviour cloning, DAgger |
| `sysmic_rl.training` | [training/README.md](src/sysmic_rl/training/README.md) | The *learner*: SAC fine-tuning from demos, evaluation |

---

## 1. The problem

A simulated two-armed robot on a lift must pick up a plate, bowl, tumbler or ramekin from a shelf and place it at a goal on a table.
We want a **policy** (a neural network) that does this from what the robot senses.

RL from scratch is slow: the robot must stumble into a successful grasp before it learns anything. So:
1. a **scripted expert** does the task already (it cheats: it reads the simulator's exact state);
2. the network **copies the expert** (imitation learning), then **improves by trial and error** (RL fine-tuning).

```
 scripted expert ──demos──► behaviour cloning ──initial policy──► RL fine-tuning ──► final policy
```

## 2. RL vocabulary, mapped to this code

| Term | Meaning | Where |
|---|---|---|
| **Environment** | the simulated world: action in, what happened out | `env/env.py` → `SysmicBotEnv` |
| **Observation** | the numbers the policy sees (joints, object pose, goal, contacts, stage cues, …): 114 with 4 utensils | `_obs_parts()`, `env.obs_layout` |
| **Action** | 13 numbers in [−1, 1] (lift + 2 arms × 6 joints), each nudging a joint target | `step()` |
| **Reward** | a number per step; RL maximises the sum | `_reward_and_flags()`, `RewardConfig` |
| **Step / episode** | one decision (20 ms) / one attempt (≤ 700 steps) | `step()` / `reset()` |
| **Terminated / truncated** | ended by success or failure / by the time limit | `step()` return values |
| **Policy (actor) / critic** | network obs → action / network estimating future reward (training only) | SB3 SAC `model.actor` / `model.critic` |
| **Replay buffer, off-policy** | SAC learns from stored transitions, including demos | `training/train_sac.py` |
| **Entropy** | SAC keeps actions slightly random to explore (fixed temperature 0.01) | `ent_coef` in `training/common.py` |
| **Behaviour cloning / DAgger** | supervised copy of the expert / the policy drives, the expert labels | `imitation/bc.py` (+ `training/pretrain_bc.py`) / `collect.py --policy` |
| **Domain randomisation** | random friction, mass and poses against overfitting | `TaskConfig.randomize_physics`, `reset()` |

## 3. Package map

```
src/sysmic_rl/
├── __init__.py              lazy subpackage access, __version__, the `sysmic-rl` command (collect, relabel, pretrain-bc, train-sac, evaluate)
├── env/                     THE WORLD (no learning code, no torch)
│   ├── config.py            every tunable number (dataclasses) + OBJECT_SPECS
│   ├── env.py               the Gymnasium environment
│   └── object_generator.py  generates the utensils (meshes, collision geoms, OBJECT_SPECS)
├── imitation/               THE TEACHER
│   ├── planner.py, expert.py  scripted privileged expert (motion planning + tracking)
│   ├── dataset.py           HDF5 demonstrations
│   ├── collect.py           expert (or DAgger) rollouts → demos
│   └── bc.py                pretrain_actor(): supervised pre-training of an SAC actor
└── training/                THE LEARNER (stable-baselines3 / torch)
    ├── common.py            env factory + SAC constructor
    ├── policies.py          LayerNorm critic that ignores the idle arm
    ├── sac_bc.py            SAC + BC term + clipped critic target; demo reward relabelling
    ├── pretrain_bc.py       behaviour cloning CLI → bc_sac.zip
    ├── train_sac.py         demo-seeded SAC fine-tuning
    └── evaluate.py          success rate of any policy (or the expert)

tests/test_mjcf.py           MJCF checks (robot + scene XML); also opens a model in the viewer
tests/test_env.py            env package tests
tests/test_imitation.py      imitation package tests
tests/test_training.py       training package tests
tests/test_package.py        package root: lightweight import, lazy attributes, the sysmic-rl command line
tests/conftest.py            shared fixtures (one env per session)
tests/diagnostics/          scripts (not pytest tests) that explain a learned policy's failures: stage rates, BC vs expert, hand-overs, placing
mjcf/sysmic_v2.xml           the robot — never edited by the code
mjcf/sysmic_v2_scene.xml     the scene: the robot + shelf riser + table + goal marker + 4 utensils (generated blocks)
mjcf/meshes/utensils/        utensil visual meshes (generated)
```

Dependencies point one way: `env` ← `imitation` ← `training`. `env` needs only MuJoCo / Gymnasium / NumPy; `imitation/bc.py` needs
torch; `training` needs torch and SB3. Neither `env` nor `imitation` imports `training`.

## 4. One environment step

```
policy output a (13 numbers in [-1, 1])
 │ 1. clip, multiply by action_mask                 → the inactive arm is forced to 0
 │ 2. EMA smoothing: smooth = 0.25·a + 0.75·smooth   (removes jitter)
 │ 3. target += smooth · per-joint scale            → "move the position target a little"
 │ 4. clamp target to qpos ± max_lag and the joint limits (anti-windup)
 │ 5. 10 × { ctrl → target ; mj_step }               → 20 ms, 50 Hz control
 ▼
 observation (114) → reward terms → success / failure / timeout → (obs, reward, terminated, truncated, info)
```
The robot is **position-controlled** (MuJoCo position actuators chase `ctrl`); the policy never outputs torques.

## 5. The scene in brief (details: [env/README.md](src/sysmic_rl/env/README.md))

* **Shelf:** a riser in the robot's shelf, top at z = 0.725 (the lowest height where the expert still handles the plate, bowl and
  tumbler). The active utensil and 0–2 others start on it in a shuffled row; the others are obstacles.
* **Table:** in front of the robot at a fixed 0.85 m; new x, y and yaw every episode, kept only if the goal is reachable.
* **Utensils:** plate (Ø 11.2 cm, sloped rim), bowl (Ø 9 cm, vertical wall), tumbler, ramekin — all gripped at the rim. Fork, spoon,
  spatula and a saucer were tested and dropped (≤ 40 % expert success).
* **One arm or both:** the plate always with both arms (both hands must grip), the others with the arm on their side.
* **Torque limits:** `sysmic_v2.xml` limits every joint to ±3 N·m, too weak to hold an outstretched arm; the env raises the arms to
  11 and the grippers to 6 N·m in the compiled model only (`SceneConfig.arm_torque_limit`, `gripper_torque_limit`).

## 6. Workflow, stage by stage

Each stage: command → output → how to know it worked. Later stages hide earlier problems, so don't skip ahead.

**Command line.** Every `uv run python -m sysmic_rl.<package>.<module> …` below can also be written with the `sysmic-rl` script:
`sysmic-rl collect | relabel | pretrain-bc | train-sac | evaluate …` (e.g. `uv run sysmic-rl train-sac --help`; `sysmic-rl relabel
FILES` = `python -m sysmic_rl.imitation.dataset --relabel FILES`). `import sysmic_rl` itself loads nothing heavy: the subpackages
(and `sysmic_rl.SysmicBotEnv` / `SysmicBotConfig`) are imported on first use.

**0 — install and test**
```bash
uv sync                            # installs pyproject.toml's dependencies (MuJoCo, Gymnasium, SB3 + torch, h5py) + the dev group (pytest)
PYTHONPATH= uv run pytest          # PYTHONPATH= keeps ROS pytest plugins out
```
**Success:** `71 passed` (~5 min). This also re-checks the gripper calibration and that every utensil gets a reachable layout.

**1 — look at it**
```bash
uv run python -m sysmic_rl.training.evaluate --expert --episodes 3 --render
```
By eye: goal sphere on the table, gripper closing on the rim, object carried and placed.

**2 — measure the expert**
```bash
uv run python -m sysmic_rl.training.evaluate --expert --episodes 200
```
**Success:** ≥ 75 % overall and per object (currently 85 %; see [imitation §Current performance](src/sysmic_rl/imitation/README.md#current-performance)).
Everything downstream copies the expert, so its success rate is the ceiling.

**3 — collect demonstrations** (24 × 50 episodes at noise 0.5, 24 × 50 at 0.7, 16 × 50 plate-only; run in waves of 8, i.e.
≤ 16 collectors at once: each needs ~0.85 GB)
```bash
for w in 0 1 2; do                     # 3 waves x 8: noise 0.5 and 0.7, random utensil
  for i in 1 2 3 4 5 6 7 8; do s=$((100*w+i))
    uv run python -m sysmic_rl.imitation.collect --episodes 50 --noise 0.5 --seed $((1000+s)) --out data/fx_c05_s$((1000+s)).h5 &
    uv run python -m sysmic_rl.imitation.collect --episodes 50 --noise 0.7 --seed $((2000+s)) --out data/fx_c07_s$((2000+s)).h5 &
  done; wait
done
for w in 0 1; do                       # 2 waves x 8: plate only (always both arms)
  for i in 1 2 3 4 5 6 7 8; do s=$((3000+100*w+i))
    uv run python -m sysmic_rl.imitation.collect --episodes 50 --object plate --seed $s --out data/fx_p05_s$s.h5 &
  done; wait
done
```
**Success:** ≈ 1 800 stored (successful) episodes, ≈ 530 of them the plate. Noise teaches BC to recover (0.1 gave 0 % BC success);
the plate-only files took the plate from 0 % to 12 % (BC) and 34 % (SAC).

**4 — behaviour cloning**
```bash
uv run python -m sysmic_rl.training.pretrain_bc --demos data/fx_*.h5 --out runs/bc --device cuda
                                   # defaults: 200 epochs, gripper weight 30
uv run python -m sysmic_rl.training.evaluate --model runs/bc/bc_sac.zip --episodes 200
```
**Success:** `val_mse` decreases and plateaus; currently **29 %** success (plate, carried with both arms, 12 %). This model is kept
as `models/bc.zip`.
DAgger (`collect --policy`) is available but made BC worse with this expert (imitation README, Results).

**5 — RL fine-tuning**
```bash
uv run python -m sysmic_rl.training.train_sac --init runs/bc/bc_sac.zip --demos data/fx_*.h5 --buffer 2000000 \
    --out runs/sac --steps 500000    # defaults: BC term 1.0 (constant), gripper weight 30, success bonus 1000
# continue from the best saved model (by score) with its critic:
uv run python -m sysmic_rl.training.train_sac --init best --init-mode full --demos data/fx_*.h5 --buffer 2000000 --out runs/sac2
tensorboard --logdir runs
```
Hours. **Success:** `eval/success_rate` starts near the BC level and climbs; if it collapses early see
[training §Troubleshooting](src/sysmic_rl/training/README.md#troubleshooting).

**6 — final evaluation**
```bash
uv run python -m sysmic_rl.training.train_sac --prune-only        # ranks models/ by score (prunes to the top 5)
uv run python -m sysmic_rl.training.evaluate --model models/sysmic_rl_<steps>_<succ>.zip   # 200 episodes by default
```

### Files the workflow creates
| Path | Created by | Contents |
|---|---|---|
| `data/*.h5` | `collect.py` | demonstrations |
| `runs/bc*/bc_sac.zip` | `pretrain_bc.py` | BC-pretrained SAC model |
| `runs/sac/` | `train_sac.py` | TensorBoard logs, checkpoints, `best_model.zip`, `final.zip` |
| `models/sysmic_rl_<steps>_<succ%>.zip` | `train_sac.py` | saved best models (flat; training steps counted across continued runs); the top 5 by score are kept |

**Compatibility:** demos and models are only valid for the code that made them. Demos store 114-D observations, rewards and actions:
changing the observation, action scales, utensil set, torque limits, scene or the expert means re-collecting. A reward change alone
does not: `train_sac` recomputes the demo rewards by replay. Models have fixed
input / output sizes: a different observation size or network means retraining.

## 7. Testing

| Layer | What | How |
|---|---|---|
| MJCF | robot + scene XML: well-formed, robot unchanged, matches `ARMS` / `SceneConfig` / the generator, utensils settle | `PYTHONPATH= uv run pytest tests/test_mjcf.py` (8 tests, ~2 s) |
| Env | Gym API, rendering, torque overrides, gripper calibration, shelf / table / grasp geometry, episode rules | `PYTHONPATH= uv run pytest tests/test_env.py` (25 tests) |
| Imitation | planner paths, min-jerk tracking, one full successful episode per utensil, stage cues, dataset / phases / collect / DAgger, BC (+ weights) | `PYTHONPATH= uv run pytest tests/test_imitation.py` (18 tests) |
| Training | SAC setup, demo pre-fill, critic warm-up, actor-only loading, masked LayerNorm critic, reward relabelling, target clip, BC term, short learn + evaluate | `PYTHONPATH= uv run pytest tests/test_training.py` (16 tests) |
| Package root | `import sysmic_rl` loads no MuJoCo / torch / SB3; lazy attributes; `sysmic-rl` usage, unknown command, dispatch to a module's argparse | `PYTHONPATH= uv run pytest tests/test_package.py` (4 tests, < 1 s) |
| Pipeline smoke run | collect → `pretrain_bc` → `train_sac` → `evaluate` at toy size | [training §Testing strategy](src/sysmic_rl/training/README.md#testing-strategy) |
| Workspace gate | every utensil gets a reachable shelf spot and goal, no spawn overlaps (part of test_env) | `PYTHONPATH= uv run pytest -k workspace` |
| Expert benchmark | the acceptance test for env + expert: ≥ 75 % per object | `evaluate --expert --episodes 200` |
| Learned policies | BC / SAC success | `evaluate --model …` |

Details: [env §Testing strategy](src/sysmic_rl/env/README.md#testing-strategy), [imitation §Testing strategy](src/sysmic_rl/imitation/README.md#testing-strategy).

## 8. Reading the training curves

| Curve (`tensorboard --logdir runs`) | Healthy | Worrying |
|---|---|---|
| `eval/success_rate` | trending up | flat at 0 after ≥ 300 k steps, or collapses early |
| `eval/mean_reward` | trending up | up while success stays 0 → reward hacking |
| `train/critic_loss` | bounded | exploding → reward scale too big |
| `train/q_pi_mean` | well inside the clip bounds | climbing to the bound → overestimation; raise `--bc-weight` |
| `train/bc_weight`, `train/bc_mse` | weight decays as set; bc_mse small and stable | bc_mse rising fast → the actor leaves the demos |

**Reward hacking:** if reward rises but success doesn't, print `info["reward_terms"]` during a rollout to see which term is farmed
(e.g. hovering near the object collects `reach`), then rebalance `RewardConfig`.

## 9. Common problems

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError` loading the scene | wrong scene path | `--scene-xml …` or `export SYSMIC_SCENE_XML=…` |
| pytest fails importing `yaml` / `launch` | ROS on `PYTHONPATH` | `PYTHONPATH= uv run pytest` |
| Expert in `fail` | no collision-free grasp / carry plan | print `expert.planner.why` (usually forearm vs lift carriage) |
| `RuntimeWarning: No reachable table pose` | table ranges outside the arms' reach | adjust `SceneConfig.table_*`; `info["reach_fallback"]` marks those episodes |
| Plate grasp not detected / slips | gripper force | keep `gripper_torque_limit` ≥ 6 |
| Arms sag, expert misses targets | MJCF torque limit in use | keep `arm_torque_limit` = 11 (not `None`) |
| BC loss fine, rollouts bad | distribution shift | demos with `--noise 0.5–0.7`; see `tests/diagnostics/` for where it fails |
| BC places but never releases | release is a rare label | `pretrain_bc --grip-weight 30` |
| RL destroys the BC policy early | actor follows an untrained / overestimating critic | `--bc-weight`, longer `--warmup` (training README, Troubleshooting) |
| Machine freezes / IDE killed while collecting | out of memory | ≤ 16 collectors at once |
| Shape mismatch loading a checkpoint | observation / network changed | retrain |

## 10. Status and limitations

* The env and the scripted expert are tested on the real scene; the expert succeeds in 85 % of episodes (plate 80 %, bowl 78 %,
  tumbler 95 %, ramekin 84 %). Remaining failures are mostly grasps or carries the planner cannot find.
* Best BC policy (`models/bc.zip`): 29 % over 200 episodes (ramekin 46 %, bowl 40 %, tumbler 17 %, plate 12 %).
* **Best policy: `models/sysmic_rl_620000_70.zip`, 58 % over 200 episodes** (ramekin 74 %, bowl 60 %, tumbler 59 %, plate 34 %;
  left arm 61 %, right 67 %); the expert reaches 85 %.
* SAC fine-tuning: plain SAC destroyed the BC policy (temperature blow-up, then critic overestimation). What works: fixed
  temperature, LayerNorm masked critic, a constant BC term, clipped target, success bonus 1000, and continuing from the best
  saved model (actor + critic) with more demos (the 58 % model). Success swings between checkpoints (the final model of that run:
  42 %), so the best checkpoint by evaluated success is what is kept.
* State-based observations (perfect object pose); vision would be a later distillation step.
* One environment per training run; fixed base (the wheels are not used).

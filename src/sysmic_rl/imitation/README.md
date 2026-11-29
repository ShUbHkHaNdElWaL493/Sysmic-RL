# `sysmic_rl.imitation` — the teacher

Turns "a program that can do the task" into "a neural network that can do the task".

```
imitation/
├── planner.py   motion planning on a scratch copy of the sim: IK, collision checks, grasp / carry / retreat plans
├── expert.py    scripted privileged expert: tracks the plans with a phase state machine
├── dataset.py   save / load demonstrations (HDF5)
├── collect.py   run the expert (optionally mixed with a policy = DAgger) and record a dataset
└── bc.py        behaviour cloning: pretrain_actor() trains an SAC actor on a dataset (CLI: training/pretrain_bc.py)
```

RL from scratch must discover *by luck* that closing the gripper on a rim and lifting pays off; imitation gives it a head start.

| Method | What it does | Weakness |
|---|---|---|
| **Behaviour cloning** | supervised: predict the expert's action from the observation | errors compound; drifts into states the expert never visited |
| **DAgger** | the policy drives, the expert labels the visited states | needs an expert whose label is right from any state; ours follows plans made at the start, so it made BC **worse** here (see [Results](#bc-results)) |
| **Demo-seeded RL** | RL whose replay buffer starts with expert data | needs the RL machinery → [training/README.md](../training/README.md) |

---

## The scripted expert (`expert.py` + `planner.py`)

A controller that **cheats**: it reads the exact object pose, goal and contacts from the simulator (the policy only gets the 114-number
observation). It handles one arm or both (the plate) and outputs actions in the **same 13-D normalised space** as the policy, so its
outputs are directly usable as labels. Any controller with `reset()` / `act(env) -> (13,)` can replace it.

### Plan, then track
`planner.MotionPlanner` plans on a scratch `MjData` (it never disturbs the episode):
* **IK** (`ik()`): damped least squares over the lift + the active arms' 5 joints (both arms together: they share the lift). Targets keep
  the pitch and closing direction while the heading follows the arm (`heading_frame()`).
* **Collisions** (`collides()`): MuJoCo's collision check. Allowed: fingertips on table / shelf, fingers on the grasped object
  (≤ `grip_tol`), pairs touching at home. While carrying, the object is attached to the hand and must clear everything else.
* **Seeds** from the env's reach cloud (both wrist half-turns for symmetric bar grasps).

| Plan | What |
|---|---|
| `plan_grasp()` | grasp pose, a pre-grasp `pre_dist` back (along the tool, diagonal or from above), and a collision-free joint path to it |
| `plan_carry()` | **up with the lift** until clear (+6 / 12 cm if blocked), **across** in 1 cm IK steps, **down with the lift** onto the table. One arm: the object turns with the hand's heading; two arms: the dish turns with the hands' mean heading |
| `plan_retreat()` | open hand(s) back off horizontally, then up |

`ScriptedExpert` tracks the waypoints with a **minimum-jerk** timing law (speed and acceleration start and end at zero), inverting the
env's EMA smoothing so the targets land exactly. A move reads its start from the env's joint targets when it **begins**, not when it is
queued: the carry queues "up" and "across" together, and with the start fixed at queue time the expert lowered the object back down
before going across (fixed; expert success 78 → 85 %, ~100 steps shorter episodes, and BC could learn the carry). The gripper opens only to `planner.pregrasp_q` (the long jaw would swing into the
neighbours). Above the goal the descent is **re-planned from the measured object pose**, so slip in the grip does not reach the placement.

| Phase | Does | Next when |
|---|---|---|
| `plan` | `plan_grasp()` | a plan exists (else `fail`) |
| `approach` | to the pre-grasp, then slowly into the grasp | settled at the grasp pose |
| `close` | close the gripper(s) | after `close_steps`: grasped → `plan_carry()` → `carry`; else release, retreat, re-plan (`max_attempts`) |
| `carry` | track the carry, re-plan above the goal, lower | on the table + `place_settle_steps` (grasp lost → re-plan) |
| `release` → `retreat` → `done` | open, back off | `release_steps`, retreat finished |

### API
```python
from sysmic_rl.imitation.expert import ScriptedExpert, ExpertConfig, PHASE_NAMES
expert = ScriptedExpert(ExpertConfig())
obs, info = env.reset(seed=0); expert.reset()      # reset at every episode start
action = expert.act(env)                            # takes the ENV (privileged), returns a (13,) float32 action
print(PHASE_NAMES[expert.phase], expert.planner.why)   # why = reason of the last failed plan
```

### `ExpertConfig` / `PlannerConfig`
| Field | Default | Meaning |
|---|---|---|
| `speed`, `approach_speed`, `carry_speed` | 1.0, 0.35, 0.6 | peak speed (fraction of the env's max) |
| `accel`, `carry_accel` | 0.06, 0.02 | peak acceleration |
| `settle_tol`, `settle_timeout` | 0.03 rad, 60 | a move ends when every joint is this close, or after this many steps |
| `close_steps`, `release_steps`, `place_settle_steps` | 30, 15, 5 | gripper close / open time, pause before opening |
| `max_attempts`, `lost_steps` | 2, 8 | grasp retries; steps without grasp while carrying before re-planning |
| `planner.pregrasp_q` | 1.25 | gripper angle while approaching / releasing |
| `planner.pre_dist`, `planner.n_seeds` | 0.06 m, 40 | pre-grasp stand-off; reach-cloud seeds tried |
| `planner.carry_path_tol`, `carry_goal_tol` | 0.02, 0.012 m | IK error allowed on the carry path / above the goal (carry height: `TaskConfig.carry_clearance`, always 0.89 m in the default scene) |
| `planner.grip_tol`, `tol`, `obj_tol` | 3, 1, 4 mm | allowed penetration: fingers ↔ object, arm contacts, carried object ↔ table |

Grasp points, offsets and pitches come from the env (`OBJECT_SPECS`, `TaskConfig.*_pitch`), not from here.

### <a name="current-performance"></a>Current performance
Default scene (riser 0.725 m, arms 11 N·m, grippers 6 N·m), `evaluate --expert`, 200 episodes (seeds 1000–1199):

| plate (both arms) | bowl | tumbler | ramekin | all |
|---|---|---|---|---|
| 33/41 (80 %) | 39/50 (78 %) | 56/59 (95 %) | 42/50 (84 %) | **170/200 (85 %)** |

By arm: both 80 %, left 81 %, right 91 %. Most failures are a grasp or carry the planner cannot find; a few run out of time.

**How the utensils, riser and limits were chosen** (expert successes out of 20 episodes, 40 where marked; arms at 11 N·m; these sweeps
ran before the move-start fix above, which raised every object):

| riser | plate | bowl | tumbler | ramekin | fork | spoon | spatula | saucer |
|---|---|---|---|---|---|---|---|---|
| 0.65 m | 2 | 4 | 7 | 10 | 0 | 0 | 0 | 0 |
| 0.70 m | 12 | 17 | 13 | 15 | 5 | 5 | 4 | 0 |
| **0.725 m** | **34/40**¹ | 32/40 | 33/40 | 35/40 | 4 | 4 | 2 | 0 |
| 0.75 m | 15 | 17 | 19 | 16 | 7–8² | 7–8² | 7–8² | 0 |

¹ with `rim_pitch` 1.0 and the −6 mm offset (14/20 with 0.9). ² best over handle arch, pitch and grasp depth.

* **Torques:** `sysmic_v2.xml` clamps the arm joints to ±3 N·m; holding the heavy arm out needs 4–5 N·m at the shoulder. With 11 N·m
  the expert uses 1–1.6 N·m median, 8–11 N·m at the 99th percentile. The gripper needs 6 N·m: at 3 the two-hand plate pinch slips (2–7/20).
* **Riser:** 0.725 m matches 0.75 m; at 0.70 m the plate stays ≤ 13/20; at 0.65 m the arms fold into the lift carriage.
* **Bowl with two arms:** 0 % — the folded forearms hit the lift carriage on the first carry step; at 9 cm it is carried with one arm.
* **Cutlery / spatula:** the low handle near the robot puts the forearm into the lift carriage at most grasp poses, and the bar tips in the pinch.
* **Grasp offsets** (depth ±6 mm, closing axis ±1.5 mm): mostly noise; kept where two sweeps agreed (plate −6 mm, tumbler +3 mm).

Open problems: ~20 % of plate / bowl episodes have no plannable grasp or carry (forearm vs lift carriage); the left arm is weaker
than the right (81 vs 91 %); carry smoothness (hand acceleration p95 ~2–3 m/s²).

---

## `dataset.py` — demonstrations (HDF5)

```
demos.h5
├── ep_00000/
│   ├── obs             (T+1, 114) float32   observation before every step + the final one
│   ├── actions         (T, 13)              what was EXECUTED (may include noise) → RL replay
│   ├── expert_actions  (T, 13)              what the expert WANTED (clean labels) → BC
│   ├── rewards, terminated, truncated (T,)
│   ├── phases          (T,) int8            the expert's phase that produced each label (PHASE_NAMES)
│   └── attrs: success, object, arm, reset_seed (the env seed: replaying the actions reproduces the episode exactly)
└── attrs: reward_config (JSON of the RewardConfig the rewards were computed with)
└── ep_00001/ …
```
* `DemoWriter(path)` — context manager; `.write_episode(obs, actions, expert_actions, rewards, terminated, truncated, phases=None,
  **attrs)`. Also the way to add your own demos (e.g. teleoperation): observations from `env._get_obs()`, actions in the env's 13-D space.
* `load_demos(path, successful_only=True, max_episodes=None, drop_phases=None)` → `(flat arrays, n_episodes)` with `obs, next_obs,
  actions, expert_actions, rewards, terminated, truncated, phases` (−1 where the file has none). `drop_phases=(DONE, FAIL)` leaves out
  the expert's "hold still" labels (used for DAgger files).
* `load_many(paths, **kw)`: `load_demos` over several files, skipping files without usable episodes (a collect run where every
  episode failed stores none) with a warning; used by `pretrain_bc` and `train_sac`.
* `relabel_rewards(path, env)`, `rewrite_rewards(path, env)`, `rewards_match(path, reward_config)`: recompute rewards by exact
  replay for another reward; `uv run python -m sysmic_rl.imitation.dataset --relabel <files>` rewrites files for the current one.
* Changing the observation (utensils, cues) invalidates old files: their `obs` width no longer matches the env. A reward change
  does not (relabel instead).

## `collect.py` — record demonstrations

```bash
uv run python -m sysmic_rl.imitation.collect --episodes 50 --noise 0.7 --seed 71 --out data/demos_s71.h5       # expert (run ~8 in parallel)
uv run python -m sysmic_rl.imitation.collect --episodes 100 --policy runs/bc/bc_sac.zip --beta 0.3 --out data/dagger1.h5   # DAgger
```

| Flag | Meaning |
|---|---|
| `--episodes`, `--out`, `--seed`, `--scene-xml` | episodes attempted; output file; base seed; scene override |
| `--noise` | std of Gaussian noise on the **executed** action (labels stay clean): shows BC off-course states with their correction. Default 0.5; **0.5–0.7 works best** (0.1 gave 0 % BC success) (see [Results](#bc-results)); 1.0 leaves too few successful episodes |
| `--object` | force one utensil every episode (e.g. `plate`, always both arms); recorded per episode so replays reproduce it |
| `--policy`, `--beta` | DAgger: SB3 SAC zip; probability that the expert drives a step |

Plain mode keeps only successful episodes; DAgger mode keeps all. The expert runs every step, also when the policy drives, and its
phase is recorded per step. Prints the running success rate and a per-object summary.

**Memory:** one collector peaks at ~0.85 GB. Running 40 at once ran a 31 GB machine out of memory (the kernel killed the IDE too);
16 in parallel is safe.

## `bc.py` — behaviour cloning

`pretrain_actor(model, obs, labels, epochs=100, ..., weights=None)` needs torch only. `weights` (n, 13) are per-entry loss weights:
`pretrain_bc --grip-weight 30` puts weight 30 on the gripper entries of the expert's close / release steps. The command line that builds the SAC model, loads the demos
and saves the result is `python -m sysmic_rl.training.pretrain_bc` (see the training README).

`pretrain_actor()` trains **the SAC actor itself** on `MSE(tanh(mean(obs)), expert_action)` (the deterministic SAC action), pulls
`log_std` towards −2 so SAC's exploration does not drown the clone, holds out 10 % for validation (best checkpoint kept), Adam + cosine
decay. The critic stays random (trained in `train_sac.py`, which loads only the actor).

| Problem | Cause | Fix |
|---|---|---|
| `val_mse` plateaus high | inconsistent expert actions or too little data | improve the expert; more demos |
| `val_mse` low but rollouts fail | distribution shift | more `--noise` (0.5–0.7) |
| hovers after lifting / never moves on | the expert's next move is not visible in the observation | stage cues (in the env); check the expert's own trajectory first (the move-start bug looked exactly like this) |
| places the object but never opens the gripper | release is ~3 % of the steps, on 1 of 13 action entries | `--grip-weight 30` |
| train ≪ val loss | overfitting | more data, fewer epochs |

### <a name="bc-results"></a>Results (BC only, 200 episodes, seeds 1000–1199)
| Demos | Cues | `--grip-weight` | Success | Notes |
|---|---|---|---|---|
| noise 0.1, old expert | — | 1 | 0 % | grasps 47 %, lifts 27 %, stalls |
| noise 0.5, old expert (+ 3 DAgger rounds) | — | 1 | 0 % | grasps 87 % → DAgger lowered it every round (33, 23, 13 %), with or without the hold-still labels |
| noise 0.7, fixed expert | — | 1 | 0.5 % | 53 % reach the goal, never release |
| noise 0.7, fixed expert | ✓ | 1 / 30 / 100 | 0 / 10.5 / 7 % | weight teaches release, cues tell when |
| noise 0.5 + 0.7, fixed expert (427 episodes) | ✓ | 30 | 20 % | tumbler 41 %, ramekin 18 %, bowl 14 %, plate (both arms) 0 % |
| **4.2× demos: + 32 × 50 noise 0.5 / 0.7 and 16 × 50 plate-only (≈ 1 800 episodes, ≈ 530 plate)** | ✓ | **30** | **29 %** | ramekin 46 %, bowl 40 %, tumbler 17 %, **plate 12 %**; right arm 55 %, left arm 10 % |

---

## Testing strategy

**1. Unit and integration checks** (`tests/test_imitation.py`, 18 tests, part of `PYTHONPATH= uv run pytest`, ~1–2 min; shared env from `conftest.py`):

| Test | Checks |
|---|---|
| `test_expert_runs_bimanual_and_single` | 60 expert steps for the plate (both arms) and the bowl (one arm): shape (13,), float32, in [−1, 1], nothing sent to the inactive arm |
| `test_min_jerk_move_profile` | a `_Move` starts and ends at rest, never exceeds its peak speed, ends exactly at its waypoint, leaves other joints alone |
| `test_expert_action_inverts_ema` | `_action()` undoes the env's EMA smoothing: the joint targets land exactly where asked |
| `test_planner_grasp_path_is_collision_free` (plate, tumbler) | `plan_grasp()` finds a path, every segment is collision-free, the final pose puts each hand within 5 mm of its grasp point |
| `test_expert_completes_episodes` (×4 utensils) | end-to-end regression: one full successful pick-and-place per utensil at a fixed seed (`SUCCESS_SEEDS`) |
| `test_stage_cues_follow_the_expert` | along a successful expert episode the stage flags switch on in task order; the sub-goal points straight up while lifting |
| `test_dataset_roundtrip_and_filter` | `DemoWriter` → `load_demos`: `next_obs` alignment, labels vs executed actions, the `successful_only` filter, `max_episodes` |
| `test_dataset_phases_drop_hold_still_steps` | `phases` written and returned; `drop_phases` removes those steps and keeps obs / next_obs aligned |
| `test_collect_and_load` | `collect()` of 2 expert episodes → HDF5: observation width equals the env's, array lengths agree |
| `test_load_many_skips_empty_files` | a demo file without stored episodes is skipped with a warning (not fatal); all empty raises |
| `test_collect_forced_object_and_replay` | `collect(object_name="plate")`: every episode is the plate with both arms, recorded so the reward replay reproduces it |
| `test_collect_dagger_mode_keeps_failures` | DAgger mode (stub policy, `beta=0`): failed episodes kept, the policy's actions executed, the expert's actions and phases stored |
| `test_bc_pretrain_reduces_val_mse` | `pretrain_actor()` on a small SB3 SAC actor and one collected episode: the validation MSE drops |
| `test_bc_weights_pull_the_weighted_entries` | a large per-entry weight makes BC fit a rare label it otherwise ignores |

`test_expert_completes_episodes` is the most sensitive test: a change to the env, planner or expert that breaks one utensil fails it.
If a deliberate change shifts which seeds succeed, re-pick `SUCCESS_SEEDS`, but only after the benchmark below still passes.

**2. Expert benchmark** — the real acceptance test for the env + expert (and the ceiling for everything learned from it):
```bash
uv run python -m sysmic_rl.training.evaluate --expert --episodes 200      # per-object and per-arm success
```
Target ≥ 75 % overall and for every object (now 85 %). Results are noisy: 20 episodes resolve only ±2/20, and the seed range alone moved
the plate from 15/20 (seeds 0–19) to 10/20 (seeds 20–39). Screen a change with 20 episodes per object, confirm it with 40 on fresh seeds,
and accept it only if it holds on both; this is how the riser, torque and offset sweeps above were run.

**3. Diagnosing failures** — `expert.planner.why` gives the reason of the last failed plan (e.g. `across: ('lift_carriage_link',
'arm_left_forearm_link') at 1/19`); the final `PHASE_NAMES[expert.phase]` says where it stopped: `fail` = no plan found,
`carry` + tipped = object lost in the grip, `done` without success = placement off.

**4. Learning pipeline** — BC: `val_mse` falls and plateaus, then `evaluate --model runs/bc/bc_sac.zip` (expect below the expert).
Where a BC policy fails, `tests/diagnostics/` has the scripts used above: `diag.py` (grasp / lift / goal rates), `phase_diag.py` (BC vs expert
per phase), `handover.py` (the expert drives up to a stage, then BC), `place_diag.py` (placing and releasing). The training side (BC command line, SAC fine-tuning) is tested in `tests/test_training.py`
and by the CLI smoke run in the training README.

# `sysmic_rl.imitation` — the teacher

This package turns "a human-written program that can do the task" into "a neural network that can do the task".

```
imitation/
├── expert.py    scripted privileged expert: Jacobian IK + a phase state machine
├── dataset.py   save / load demonstrations (HDF5)
├── collect.py   run the expert (optionally mixed with a policy = DAgger) and record a dataset
└── bc.py        behaviour cloning: supervised training of the SAC actor on a dataset
```

## Why imitation learning at all?

RL from scratch must discover *by luck* that closing the gripper around a rim while lifting gives reward.
With 13 action dimensions that can take millions of steps — or never happen. Imitation gives the network a head
start: it already knows roughly what a good grasp looks like, so RL only has to refine it.

| Method | What it does | Strength | Weakness |
|---|---|---|---|
| **Behaviour cloning (BC)** | supervised: predict the expert's action from the observation | simple, fast, stable | errors compound; the policy drifts into states the expert never visited |
| **DAgger** | policy drives, expert labels the states the policy actually visits | fixes the drift | needs the expert to be queryable at any state (ours is, because it reads simulator state) |
| **Demo-seeded RL** | RL whose replay buffer starts with expert data | improves beyond the expert | needs RL machinery → see [training/README.md](../training/README.md) |

---

## `expert.py` + `planner.py` — the scripted expert

### What it is
A hand-written controller that **cheats**: it reads the exact object pose, goal, contacts from the simulator
(the neural network only gets the 101-number observation). It handles **one arm or both** (plates/bowls are carried bimanually). It
outputs actions in the **same 13-D normalised space** as the policy, so its outputs are directly usable as supervised labels.

### How it works: plan, then track
`planner.MotionPlanner` plans on a **scratch copy** of the simulation (it never disturbs the episode):
* **IK** (`ik()`): damped least squares over the lift + the active arms' 5 joints (both arms solved together: they share the lift).
  Targets are functions of the current tool axis, which expresses the 5-joint constraint "the heading follows the arm, keep the pitch and
  the jaw roll" (`heading_frame()`).
* **Collisions** (`collides()`): MuJoCo's own collision check of a configuration. Allowed: fingertips on the table/shelf, the fingers on the
  object being grasped (≤ `grip_tol` penetration), pairs touching at the home pose. While carrying, the object is attached to the hand and
  must clear everything else.
* **Seeds** come from the env's reach cloud (both wrist half-turns for the stem/handle grasps: the wrist housing is not symmetric).

| Plan | What | |
|---|---|---|
| `plan_grasp()` | for each seed: the grasp pose, then a pre-grasp `pre_dist` away (back along the tool, diagonally, or from above), then a collision-free joint path from the current pose (direct, or via a fold at one lift height) | at episode start |
| `plan_carry()` | object attached to the hand: straight **up with the lift** until it clears the table/shelf by `carry_clearance` (+6/12 cm if blocked), **across** along a straight line (dense IK, 1 cm steps), **down with the lift** onto the table. One arm: the object turns with the hand's heading and stays upright. Two arms: the dish turns with the hands' mean heading; each pinch may pivot about its closing axis | after the gripper closed |
| `plan_retreat()` | open hand(s) back off horizontally (not along the tilted tool: that would lift the fingers into e.g. the glass bowl), then up | after release |

`ScriptedExpert` then **tracks** the waypoints smoothly (it may carry food): each move follows its waypoints along straight joint-space
lines with a **minimum-jerk** timing law (speed and acceleration start and end at zero; peak speed / acceleration bounded), inverting the
env's EMA action smoothing so the joint targets land exactly. The gripper opens only to `planner.pregrasp_q` (the long jaw would
otherwise swing ~90° out into the neighbours) and ramps at `gripper_speed`. Above the goal the carry is **re-planned from the measured
object position** before going down, so tracking errors and slip in the grip don't end up in the placement.

| Phase | Does | Moves on when |
|---|---|---|
| `plan` | `plan_grasp()` | a plan exists (else `fail`) |
| `approach` | track to pre-grasp, then slowly into the grasp, gripper open | joints settled at the grasp pose |
| `close` | close the gripper(s) | after `close_steps`: grasping → `plan_carry()` → `carry`; not grasping → release, retreat, re-plan (`max_attempts`) |
| `carry` | track the carry path, gripper closed | arrived on the table + `place_settle_steps` (grasp lost before lowering → re-plan) |
| `release` | open | `release_steps` |
| `retreat` | `plan_retreat()` | done → `done` |
| `done` / `fail` | hold still | — |

`planner.why` holds the reason of the last failed plan (useful when tuning).

### API
```python
from sysmic_rl.imitation.expert import ScriptedExpert, ExpertConfig, PHASE_NAMES
expert = ScriptedExpert(ExpertConfig())
obs, info = env.reset(seed=0); expert.reset()      # reset at every episode start!
action = expert.act(env)                            # takes the ENV (privileged), returns a (13,) float32 action
print(PHASE_NAMES[expert.phase], expert.planner.why)
```

### `ExpertConfig` / `PlannerConfig` reference <a name="tuning-the-expert"></a>

| Field | Default | Meaning |
|---|---|---|
| `speed`, `approach_speed`, `carry_speed` | 1.0, 0.35, 0.6 | peak speed (fraction of the env's max): free moves / last move into the grasp / carrying |
| `accel`, `carry_accel` | 0.06, 0.02 | peak acceleration (that unit per step): lower = gentler, slower |
| `gripper_speed` | 0.5 | fraction of the env's max gripper speed |
| `settle_tol`, `settle_timeout` | 0.03 rad, 60 | a move is finished when every joint is this close (lift: ÷10 m), or after this many steps |
| `close_steps`, `release_steps`, `place_settle_steps` | 30, 15, 5 | gripper close / open time, pause on the table before opening |
| `max_attempts`, `lost_steps` | 2, 8 | grasp retries; steps without grasp while carrying before re-planning |
| `planner.pregrasp_q` | 1.25 | gripper angle while approaching / releasing (jaw ~2.6 cm from the finger at the grasp point) |
| `planner.pre_dist`, `planner.approaches` | 0.06 m, (tool, mix, up) | pre-grasp stand-off and the directions tried |
| `planner.n_seeds` | 40 | reach-cloud seeds tried |
| `planner.carry_clearance`, `carry_path_tol`, `carry_goal_tol` | 0.04 m, 0.02 m, 0.012 m | carry height above table/shelf; IK error allowed along the path / above the goal |
| `planner.grip_tol`, `tol`, `obj_tol` | 3 mm, 1 mm, 4 mm | penetration allowed: fingers↔grasped object, arm contacts, carried object↔table |

> Grasp points live in `config.OBJECT_SPECS` and the pitches in `TaskConfig.*_pitch` (the env's grasp plan), not here.
> The expert relies on the calibrated `ArmSpec` (grasp offset, tool and closing axes) and gripper angles — `uv run pytest -k gripper`
> re-checks them against the robot model.

### Current performance (700-step episodes, 16 per object, riser top 0.75 m)
| arm joint torque limit | plate | bowl | glass |
|---|---|---|---|
| 3 N·m (as in `sysmic_v2.xml`) | 2/16 | 1/16 | 0/16 |
| 11 N·m (experiment: `model.jnt_actfrcrange` raised in memory) | 9/16 | 10/16 | 0/16 |

**Main limit: the arms cannot hold themselves out towards the table.** The model's arm links are heavy (≈3.5 kg per arm) but every arm
joint is clamped to ±3 N·m (`actuatorfrcrange`, while the actuators' own `forcerange` is ±11). Holding the arm out over the table needs
4–5 N·m at the shoulder (and ~3 at the 30°-tilted pan joint) even without a load, so the hands sag by several cm. Either the joint limit
or the link masses in the robot model have to change for reliable demos.
Other limits: about a third of the grasps find no collision-free plan (the fixed finger + wrist housing collide as one convex hull,
next to the tall glass / the lift carriage); the glass, pinched on its thin stem, slips in the grip while carried and tips over when
placed or released. Smoothness while carrying (11 N·m runs): hand acceleration median 0.2, p95 1.8 m/s².

## `dataset.py` — demonstration storage

**Why HDF5:** one file, fast sequential reads, per-episode metadata, compressed, no loading everything into RAM unless asked.

### Layout
```
demos.h5
├── ep_00000/
│   ├── obs             (T+1, 101) float32   observation before every step + the final one
│   ├── actions         (T, 13)             what was EXECUTED (may include noise)
│   ├── expert_actions  (T, 13)             what the expert WANTED (clean labels)
│   ├── rewards         (T,)
│   ├── terminated      (T,) bool
│   ├── truncated       (T,) bool
│   └── attrs: success, object, arm
└── ep_00001/ …
```
**Why two action arrays?** BC wants the clean label (`expert_actions`). RL replay needs the action that actually produced the next
observation (`actions`). With noise injection they differ.

### API
* `DemoWriter(path)` — context manager; `.write_episode(obs, actions, expert_actions, rewards, terminated, truncated, **attrs)`.
* `load_demos(path, successful_only=True, max_episodes=None)` → `(dict_of_flat_arrays, n_episodes)` with keys
  `obs, next_obs, actions, expert_actions, rewards, terminated, truncated`.

Inspect a file:
```python
import h5py
with h5py.File("data/demos.h5") as f:
    print(len(f.keys()), f["ep_00000"]["obs"].shape, dict(f["ep_00000"].attrs))
```

---

## `collect.py` — record demonstrations

```bash
# plain expert demos
uv run python -m sysmic_rl.imitation.collect --episodes 300 --noise 0.1 --out data/demos.h5
# DAgger round
uv run python -m sysmic_rl.imitation.collect --episodes 100 --policy runs/bc/bc_sac.zip --beta 0.3 --out data/dagger1.h5
```

| Flag | Meaning |
|---|---|
| `--episodes` | episodes to attempt (not necessarily saved) |
| `--out` | output HDF5 path |
| `--noise` | std of Gaussian noise added to the **executed** action; labels stay clean |
| `--seed` | base seed; episode *i* uses `seed·100003 + i` |
| `--policy` | SB3 SAC zip; enables DAgger mode |
| `--beta` | probability that the **expert** drives each step (1.0 = pure expert; lower = more policy) |
| `--scene-xml` | override scene path |

Behaviour:
* Prints running expert success every 10 episodes and a per-object summary at the end.
* **Plain mode** keeps only *successful* episodes. **DAgger mode** keeps *all* episodes (even failed — the labels are still valid and failures are exactly the states you need).
* The expert runs **in parallel** every step even when the policy drives, so its labels reflect the visited state.

### Why noise?
A perfect expert only visits perfect states. Adding noise to what's executed (but not to the label) shows the network states slightly off the ideal path *together with the correction*, making BC far more robust (this is the DART idea). 0.05–0.2 works well; too much and the expert fails.

---

## `bc.py` — behaviour cloning

```bash
uv run python -m sysmic_rl.imitation.bc --demos data/demos.h5 data/dagger1.h5 --out runs/bc --epochs 100
```

| Flag | Meaning |
|---|---|
| `--demos` | one or more HDF5 files (concatenated; each loaded with `successful_only=True`) |
| `--out` | folder; writes `bc_sac.zip` and TensorBoard logs |
| `--epochs` | passes over the data |
| `--device` | `auto` / `cpu` / `cuda` |

### What `pretrain_actor(model, obs, labels, ...)` does
* Trains **the SAC actor itself** by minimising `MSE(tanh(mean(obs)), expert_action)`. The deterministic SAC action is `tanh(mean)`, so the cloned
  behaviour transfers with no weight copying.
* Adds a small penalty pulling the actor's `log_std` toward −2 (≈ 0.14 std). Without it SAC starts with std ≈ 1 and its random exploration immediately overpowers the clone.
* Holds out 10 % of transitions, keeps the best validation checkpoint, uses Adam + cosine learning-rate decay.
* The critic is **not** trained here (random) — that's handled in `train_sac.py`.

### Reading the output
`val_mse` is the average squared error per action dimension on unseen transitions. Low is good but **not sufficient**: always
evaluate by running the policy (`training/evaluate.py`), because small per-step errors compound over an episode.

### Common BC issues
| Problem | Cause | Fix |
|---|---|---|
| val loss plateaus high | expert actions inconsistent (e.g. phase thrashing) or too little data | improve the expert; more demos |
| val low but rollouts fail | distribution shift | DAgger, more `--noise` |
| train loss ≪ val loss | overfitting | more data, `weight_decay`, fewer epochs |
| grasps then drops | label for "keep gripper closed" is subtle | more demos; check `close_steps` |

---

## Making changes safely

* **Bring your own demos (teleoperation):** record episodes yourself and write them with `DemoWriter.write_episode(...)`. Observations must come
  from `env._get_obs()`, actions must be in the env's 13-D normalised space, and set `success=True` in attrs. Pass `expert_actions=actions`.
* **Replace the expert** with a different controller: keep the `reset()` / `act(env) -> (13,)` interface and everything else works.
* **Change the BC network:** don't edit `bc.py`; change `net` in `training/common.py:build_sac` (BC trains whichever actor it is given).
* **Add a grasp style:** extend `SysmicBotEnv.grasp_plan()` (styles: `rim`, `stem`, `handle`).
* After changing the expert always re-run `evaluate --expert`, then **re-collect** — old demos reflect the old expert.

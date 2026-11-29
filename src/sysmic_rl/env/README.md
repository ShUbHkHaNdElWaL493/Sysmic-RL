# `sysmic_rl.env` — the world

Everything about the *simulated world*: the scene, where objects start and end, what the robot senses and the reward.
No learning code and no torch, so it runs and tests on its own.

```
env/
├── __init__.py         registers the Gym id "SysmicBot-v1" and re-exports the main classes
├── config.py           all tunable numbers, as dataclasses (+ OBJECT_SPECS: utensil dimensions)
├── env.py              SysmicBotEnv — the Gymnasium environment
└── object_generator.py generates the utensils: meshes, collision geoms in the scene XML, OBJECT_SPECS
```

```python
from sysmic_rl.env import SysmicBotEnv, SysmicBotConfig

env = SysmicBotEnv(SysmicBotConfig(), render_mode="human")      # scene: mjcf/sysmic_v2_scene.xml (or $SYSMIC_SCENE_XML)
obs, info = env.reset(seed=0, options={"object": "plate"})      # plate -> info["arm"] == "both"
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## The task

```
 the active utensil + 0-2 others  ──►  carried by ONE or BOTH arms   ──►  PLACED on a table in front
 START in a row on the shelf riser     (plate: both; bowl, tumbler,       (new x, y, yaw every episode;
 (shuffled order / spacing / yaw)       ramekin: one)                      goal sampled where reachable)
```

---

## <a name="scene-xml"></a>Scene XML — `mjcf/sysmic_v2_scene.xml`

Compiled once per env. It `<include>`s the robot `sysmic_v2.xml` (never edited) and adds:

| Element | What | Changed at every `reset()` |
|---|---|---|
| site `shelf` + geom `shelf_top` | a riser in the robot's shelf (z = 0.496) up to **z = 0.725** (13.5 × 45.5 cm, 12.5 cm below the table); the utensils start on it. The lowest height where the expert still handles plate, bowl and tumbler (see the imitation README) | — |
| `<exclude>` base_link ↔ each utensil | `base_link` collides as its convex hull, which fills the shelf recess; the utensils rest on `shelf_top` instead | — |
| body `table` (`table_top` + visual legs) | destination table, origin = centre of the top face, top at a fixed 0.85 m (`table_z`) | `model.body_pos` (x, y), `model.body_quat` (yaw) |
| body `goal` (mocap) | red marker 3 cm above the goal | `data.mocap_pos` |
| bodies `obj_<name>` (free joints) | utensils, origin = centre of the base bottom | `data.qpos` (shelf row, or parked off-scene) |
| `multiccd` flag, more `<exclude>`s | flat resting contacts; robot links whose convex hulls overlap although the real parts never touch | — |

**Utensils.** Visual mesh (`mjcf/meshes/utensils/*.obj`, group 2, no collision) + primitive collision geoms (group 3) that keep
the hollow shape (a mesh would collide as its convex hull). Masses come from the collision geoms.

| Utensil | Shape | Grasp |
|---|---|---|
| plate | flat floor + 55° conical rim, Ø 11.2 cm, 2.2 cm high, 0.146 kg | rim, finger inside, **both arms**; pitch 1.0; offset −6 mm |
| bowl | vertical wall, 1 cm rounded floor edge, Ø 9 × 4.5 cm, 0.112 kg | rim, finger outside, one arm |
| tumbler | tapered wall Ø 5.8 → 6.6 cm, 9.5 cm tall, 6 mm base, 0.13 kg | rim, finger outside, one arm; offset +3 mm |
| ramekin | terracotta, tapered wall Ø 6.2 → 6.8 cm, 4 cm tall, 0.11 kg | rim, finger outside, one arm |

The gripper's fixed finger is a wedge whose inner face is tilted ~29° to the fingers. Sloped walls (plate) are pinched with that finger
inside the dish; on a steep wall it would cut into the wall, so steep walls are pinched with the finger **outside**, face flat on the wall.

**Tried and dropped** (scripted-expert success; details in the imitation README):

| Candidate | Result | Why |
|---|---|---|
| fork, spoon, spatula (`bar` grasp across an arched handle) | ≤ 40 % (only at 0.75 m) | forearm hits the lift carriage at most grasp poses; tips in the pinch |
| saucer | 0 % | no reachable one-arm rim grasp; looks like a small plate |
| bowl with both arms | 0 % | forearms hit the lift carriage on the first step of the carry |

### `object_generator.py`
Builds the utensil meshes, their collision geoms and `OBJECT_SPECS`. `--write` rewrites the `generated utensils` blocks of the scene
XML (mesh assets, riser + `shelf` site, bodies, excludes), the `OBJECT_SPECS` block and `SceneConfig.objects`. Edit shapes here, never
in the XML. Changing the utensil set changes the observation size (demos / models become invalid).

```bash
uv run python -m sysmic_rl.env.object_generator --write                       # the default scene
uv run python -m sysmic_rl.env.object_generator --write --names plate,bowl,tumbler,fork --shelf-z 0.75
```

| Flag | Default | Meaning |
|---|---|---|
| `--names` | plate,bowl,tumbler,ramekin | utensils to write, from `CATALOG` (+ saucer, fork, spoon, spatula) |
| `--shelf-z` | 0.725 | riser top |
| `--bowl-r`, `--bowl-fillet` | 0.045, 0.010 | bowl radius, rounded floor edge radius |
| `--plate-alpha` | 55 | plate rim angle (deg) |
| `--handle-z` | 0.016 | cutlery handle height at the grasp |

Per-object grasp offsets live in `GRASP_OFFSET` in the generator.

---

## `config.py`

Dataclasses nested in `SysmicBotConfig(scene, task, reward)`; override fields in code (`cfg.task.max_episode_steps = 300`).

### `ArmSpec` (`ARMS["left"|"right"]`) — gripper geometry, calibrated from the MJCF
| Field | Meaning |
|---|---|
| `joints` | pan, shoulder, elbow, wrist_flex, wrist_roll, gripper (code relies on this order) |
| `finger_body`, `jaw_body` | wrist-roll link (carries the fixed finger) and the moving jaw |
| `grasp_offset` | where a 1 cm rod rests against the fixed finger when clamped, in the finger frame (0.120, ±0.0027, 0.0047) |
| `tool_axis`, `close_axis` | finger direction (= wrist-roll axis) and jaw closing direction, finger frame |
| `face_normal`, `face_dist` | the fixed finger's inner face (tilted ~29°) and its distance from the grasp point (4.2 mm) |

### `ObjectSpec` / `OBJECT_SPECS` — generated
`height`, `radius`, `extent`, `grasp_style` (`rim` / `bar`), grasp point `grasp_r`, `grasp_z`, `wall_slope`, `footprint_y` (half-width in
the shelf row), `grip_half` (half the gripped thickness) and `grasp_offset` = (depth along the tool, shift along the closing axis):
a per-object correction of the shared 1 cm-rod calibration.

### `SceneConfig`
| Field | Default | Meaning |
|---|---|---|
| `scene_xml` | `mjcf/sysmic_v2_scene.xml` | or `$SYSMIC_SCENE_XML` |
| `objects` | plate, bowl, tumbler, ramekin | must exist in the XML; order/length set the observation size |
| `arm_torque_limit` | 11.0 | N·m on the 5 arm joints, applied to the compiled model (`sysmic_v2.xml` says ±3, too weak to hold the arm out). `None` = MJCF value |
| `gripper_torque_limit` | 6.0 | N·m on the grippers (MJCF ±3: the two-hand plate pinch slips). `None` = MJCF value |
| `n_others` | (0, 2) | other utensils on the shelf with the active one; the rest are parked |
| `shelf_min_gap` | 0.01 | min gap between neighbours in the row |
| `table_z`, `table_gap`, `table_y`, `table_yaw` | 0.85, (0, 0.05), (±0.15), (±π/2) | table height (must match the XML), distance beyond the shelf front, centre y, yaw |
| `table_clearance`, `goal_margin` | 0.005, 0.005 | min table ↔ robot gap; min object ↔ table-edge gap |
| `reach_check`, `reach_samples` | True, 50 000 | reach cloud for the feasibility filter (~10 s at start-up) |
| `reach_tol`, `reach_axis_tol`, `reach_heading_tol` | 0.02 m, 0.3, 0.6 rad | point / pitch / heading tolerance against the cloud, then a short IK (`reach_ik*`) |

### `TaskConfig`
| Group | Fields (default) |
|---|---|
| Episode | `arm_mode` (`auto` = the arm on the object's side), `max_episode_steps` (700), `frame_skip` (10 → 50 Hz) |
| Action | `ema_alpha` (0.25), `*_action_scale` (arm 0.05 rad, gripper 0.08, lift 0.005 m per step), `*_max_lag` (anti-windup) |
| Gripper / home | `gripper_open_q` (−0.1), `gripper_close_q` (1.75), `arm_home`, `home_noise`, `lift_home_range` (0.08–0.30 m) |
| Grasp pitch | `rim_pitch` (1.0, plate), `reach_pitch` (0.95 rad at 0.24 m → 0.25 rad at 0.40 m from the pan joints; steep rims and bars), `rim_side_slope` (1.2 rad), `bar_yaw_jitter` (0.1) |
| Bimanual | `bimanual_objects` (plate), `bimanual_y_max` (0.10), `bimanual_rim_angle` (0.8 rad) |
| Success / failure | `place_tol_xy` (2 cm), `place_tol_z`, `place_max_tilt`, `place_max_speed`, `hold_steps` (10), `fail_tilt` |
| Carry | `carry_clearance` (0.04 m): carry height = max(goal, shelf, object rest) + this; shared by the expert's planner and `subgoal_rel` |
| Randomisation | `randomize_physics`, `friction_scale`, `mass_scale` |

### `RewardConfig` — weights of the reward terms (see [Reward](#reward)), plus `pay_holding_when_placed` (True).

---

## `env.py` — `SysmicBotEnv(cfg=None, render_mode=None)`

### Spaces
* **Action** `Box(−1, 1, (13,))` = `[lift, left×6, right×6]` (6th = gripper); inactive arms are masked to 0. Each entry moves a joint
  position target (EMA-smoothed); the robot is position-controlled.
* **Observation** `Box(−inf, inf, (114,))` with 4 utensils; slices in `env.obs_layout`:

| Name | Size | Contents |
|---|---|---|
| `q_norm`, `qvel` | 13, 13 | joint positions scaled to [−1, 1], velocities ÷ 5 |
| `grasp_pos`, `grasp_quat` | 6, 8 | grasp point and finger orientation, both arms |
| `prev_action` | 13 | smoothed previous action |
| `obj_pos`, `obj_quat`, `obj_linvel`, `obj_angvel` | 3, 4, 3, 3 | active object state |
| `obj_type` | 4 | one-hot object |
| `obj_rel_ee`, `plan_rel` | 6, 6 | object − each grasp point; planned − current grasp point (zeros for an inactive arm) |
| `goal_pos`, `goal_rel_obj` | 3, 3 | goal, goal − object |
| `active_arm`, `contacts` | 2, 4 | `[1, 1]` = bimanual; finger / jaw touching the object, per arm |
| `others_pos`, `others_present` | 9, 3 | the inactive utensils (obstacles) in `objects` order; zeros if parked |
| `subgoal_rel` | 3 | stage cue: next carry waypoint − object (up to the carry height, across to above the goal, down onto it); zeros until grasped |
| `stage_flags` | 5 | stage cues: `at_grasp_pose`, `grasped`, `at_carry_height`, `above_goal` (xy < 3 cm), `resting_at_goal` (placed and still) |

**Why the stage cues** (`_stage_cues()`): the expert decides by its phase and timers, which the rest of the observation does not
show. Without them a cloned policy hovered after lifting and never opened the gripper on the goal (0 % success); with them (and
gripper-weighted BC) it reached 20 %, 29 % with more demos. They are computed from the current state only, so a policy has them at run time.
`at_grasp_pose` (hands within 1 cm of the plan) rarely fires: contact usually happens before that.

### `grasp_plan(obj_pos=None, sides=None, obj_yaw=None) -> {side: (point, tool_axis, close_axis)}`
Used by the reward, observation, reach filter and expert. The 5-joint arms bend in a plane containing the 30°-tilted pan axis, so the
tool **heading is fixed by the arm** (`heading(side, p, pitch)`); a grasp prescribes only the pitch and the closing direction. The point
is shifted by `GRASP_ROD_R − grip_half` (or `face_dist − grip_half` when the face lies flat) so the fixed finger just touches the wall,
then by the object's `grasp_offset`.
* **rim, sloped** (plate): on the rim wall, pitch `rim_pitch`, jaw outside closing inwards. Two arms: `bimanual_rim_angle` either side
  of the robot-facing point (left hand +y).
* **rim, steep** (`wall_slope > rim_side_slope`: bowl, tumbler, ramekin): finger outside with its face flat on the wall, jaw inside
  closing outwards, pitch from `reach_pitch`. With the heading fixed this works at one rim point per side (`_side_radial()`), ~137° from
  the heading. One arm keeps its start pitch all episode (`env.ep_pitch`: it holds the object rigidly).
* **bar** (generator cutlery, not in the default set): `grasp_r` along the object's +x, jaws closing horizontally; `reset()` aims the
  bar along the arm's heading (`yaw_to_arm()`, `fits_shelf()`).

### Bimanual episodes
* **Always** for `bimanual_objects`, never for the others; asking for the wrong mode in `reset(options={"arm": ...})` raises `ValueError`.
* The object sits in a middle slot with `|y| ≤ bimanual_y_max`. "Grasped" = every active arm has finger **and** jaw contact.
* `info["arm"] == "both"` (`evaluate.py` reports `arm:both`).

### `reset(seed, options)`
1. Pick object and arm(s); home pose with a random lift and small joint noise.
2. **Shelf row:** the active utensil + `n_others` others, shuffled, random spacing and yaw; up to 100 tries until the active
   utensil's grasp is reachable (the arm on its side first, else the other).
3. **Table:** random yaw / centre y, nearest edge `table_gap` beyond the shelf; rejected if within `table_clearance` of the robot
   (`mj_geomDistance`: world-welded bodies never report contacts) or if no reachable goal lies on it. Goals come from a cached grid of
   reachable positions per (object, arms), jittered and re-checked (up to 60 tables).
4. Randomise friction / mass, write the poses, settle 30 steps, move the goal marker.
5. Nothing feasible → `info["reach_fallback"] = True` (+ a `RuntimeWarning` for the table).

Options: `object`, `arm`, `n_others`, `goal_pos=(x, y)`, `table_pos=(x, y[, z])`, `table_yaw`.

### <a name="reward"></a>Reward (`_reward_and_flags()`, terms in `info["reward_terms"]`)
| Term | Formula (simplified) |
|---|---|
| `reach` | `1 − tanh(8 · mean dist(hand, planned grasp point))` |
| `grasp` | 1 if every active arm touches with finger and jaw |
| `lift` | `2 · clip(height gain / 0.08, 0, 1)` while grasped |
| `goal` | `3 · (1 − tanh(6 · dist(object, goal)))` after the first grasp |
| `place`, `release` | 2 at the goal upright and still; 1 more once released |
| `success` | **1000** after `hold_steps` placed + released (ends the episode); see below why it is this large |
| `collision` | `−min(3, 0.5 · n + 20 · penetration)`; touching an **inactive** utensil counts |
| `action_rate`, `velocity` | small quadratic penalties |
| `fail` | −10: object below `min(table, shelf) − 0.25 m` or tilted > `fail_tilt` |

Not penalised: arm ↔ active utensil, fingertips ↔ table / shelf / base, pairs already touching at the home pose.

**Holding vs releasing.** Holding a placed object still pays reach + grasp + lift + goal + place ≈ 9 per step, worth ≈ 900
discounted (γ = 0.99). With the original bonus of 50, releasing was worth ≈ 110 (≈ 6.5 for `hold_steps`, then 50 and the episode
ends), so RL learned to keep holding. The bonus is therefore ≥ max step reward / (1 − γ) = 1000. The alternative,
`pay_holding_when_placed = False` (no reach / grasp / lift once placed), and the old bonus were both worse in SAC fine-tuning
(training README, Reward comparison).

### Helpers used by the expert
`grasp_plan()`, `grasp_axes()`, `close_signed()`, `reachable()`, `seed_config()`, `grasp_point()`, `tool_axis_world()`,
`close_axis_world()`, `object_pos()`, `object_yaw()`, `is_grasping()`, `joint_pos()`, `table_to_world()` / `world_to_table()`; attributes
`sides`, `target`, `act_scale`, `action_mask`, `sl`, `goal_pos`, `shelf`, `obj_spec` (the active `ObjectSpec`; `spec` is Gymnasium's `EnvSpec`).

### Reachability
At start-up `reach_samples` random (lift, 5 joints) configurations per arm are kept if collision-free (~65 %, ~10 s), storing grasp point
and tool axes. `reachable()` needs a sample near the plan point with a matching pitch and heading, then confirms with a short IK. It
ignores the utensils, the table and the path, so it is a necessary, not sufficient, test (the expert's planner does the rest).

---

## Testing strategy

All tests run on the real files (no stubs). `tests/conftest.py` builds one env per session (30 000-sample reach cloud) shared by
`test_env.py` and `test_imitation.py`.
```bash
PYTHONPATH= uv run pytest                          # all 71 tests, ~5 min (PYTHONPATH= keeps ROS pytest plugins out)
PYTHONPATH= uv run pytest tests/test_mjcf.py       # the MJCF checks alone, ~2 s
PYTHONPATH= uv run pytest tests/test_env.py        # the env package
uv run python tests/test_mjcf.py [-m file.xml]     # open the scene (or any MJCF) in the MuJoCo viewer
```

**1. MJCF** (`tests/test_mjcf.py`, raw compiled models, no env)

| Test | Guards against |
|---|---|
| `test_robot_mjcf_loads_and_matches_arm_specs` | `sysmic_v2.xml` no longer matching `ARMS` (joints, one position actuator each, `ctrlrange` = joint range, ±3 `actuatorfrcrange` / ±11 `forcerange`), timestep / integrator changes |
| `test_xml_well_formed_and_mesh_files_exist` | malformed XML (MuJoCo tolerates e.g. `--` in comments, other tools don't), missing mesh files |
| `test_scene_includes_robot_unchanged` | the scene altering the robot (bodies, joint ranges, torque limits) instead of only adding to it |
| `test_scene_elements_match_config` | `shelf` site ≠ riser top, riser outside the robot's base, `table_z` / table body mismatch, goal marker colliding, utensil bodies ≠ `SceneConfig.objects` / `OBJECT_SPECS` |
| `test_utensil_bodies_well_formed` | visual geoms colliding, mesh collision geoms (convex hulls), missing `base_link` exclude, implausible mass / inertia |
| `test_scene_matches_generator` | hand edits in the generated blocks, stale or unused utensil meshes (regenerates and compares byte for byte) |
| `test_utensils_rest_on_riser` | default poses that do not settle (moved > 5 mm, tilted > 3°, penetrating > 1 mm after 1 s) |
| `test_utensil_shapes` | collision shapes that are not hollow, a sloped bowl wall, a missing fillet, a bowl as large as the plate (ray casts) |

**2. Env** (`tests/test_env.py`)

| Area | Tests | Guards against |
|---|---|---|
| Gym API | `test_spaces_and_determinism`, `test_gym_make_and_env_checker`, `test_rgb_render` | wrong spaces or layout (stage cues last, zero at reset), non-determinism per seed, attribute clashes (`gym.make` + `check_env`), broken rendering |
| Robot model | `test_torque_limits_overridden_in_env_only`, `test_gripper_calibration_matches_config`, `test_gripper_close_q_is_closed` | torque overrides leaking into the MJCF; `ArmSpec` drifting from the gripper's collision shapes (re-derived by `calibrate_gripper()`) |
| Shelf & generator | `test_utensils_on_shelf_random_subset` (×5 seeds), `test_utensil_order_is_randomised`, `test_number_of_utensils_varies_and_can_be_forced`, `test_object_generator_matches_specs` | utensils off the shelf, tipped or overlapping; `OBJECT_SPECS` out of sync with the generator; a `CATALOG` utensil no longer building |
| Grasp geometry | `test_grasp_plans_target_rims`, `test_grasp_offset_moves_the_target_exactly`, `test_bimanual_plan_has_opposite_sides`, `test_seed_config` | finger on the wrong side of a wall, offsets applied wrongly, hands not on opposite sides |
| Table | `test_table_in_front_at_fixed_height`, `test_table_options_and_frames`, `test_table_collision_check_sees_the_base` | table out of range, frame conversions, table cutting into the base |
| Episode rules | `test_bimanual_for_plate_only`, `test_touching_inactive_utensil_is_bad_contact`, `test_inactive_arm_is_frozen` | wrong arm mode, missed collisions, the idle arm moving |
| **Workspace gate** | `test_default_workspace_is_reachable` | full reach cloud, 15 seeds per utensil: every reset finds a reachable shelf spot and goal (0 `reach_fallback`) with no spawn overlaps. Run after any change to the riser, table ranges, pitches or utensils |

**3. Behaviour** — a reachable layout is necessary, not sufficient. The acceptance test for the env is the scripted expert's success
rate (`test_expert_completes_episodes` and `evaluate --expert`, see the imitation README's testing strategy).

Not covered: the `human` viewer mode, vectorised envs.

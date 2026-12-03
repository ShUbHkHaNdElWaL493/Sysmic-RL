# Sysmic RL

Single-object pick-and-place for the simulated two-armed **Sysmic** robot (MuJoCo).

The object comes from a **PCD file**. Each task is one of two commands:
- `table_to_shelf`: pick the object up from the table in front of the robot and place it on the robot's shelf;
- `shelf_to_table`: the reverse.

One arm does the task, chosen per task.

**Approach.** Modular planning first: object model, grasp, placement, motion planning, execution. The planner was 85%
reliable in the first version, while learned policies reached 56%. Learning (BC, then RL, on top of the planner) is the
last milestone.

The first version (utensils, scripted expert → BC → SAC) is in git history at commit `41af6c6`. What it established about
the robot and the scene is in [docs/design_notes.md](docs/design_notes.md).

## Planned input
```bash
sysmic-rl run --pcd objects/mug.pcd --command table_to_shelf [--place x,y,yaw] [--mass 0.3] [--arm auto] [--seed 3] [--render]
```

**The PCD** is the full object model, in metres, in its own frame. A PCD carries no mass, so the default mass is
volume × density (`--density`); `--mass` overrides it.

| Pose | Default | Override |
|---|---|---|
| Start | a random stable resting pose at a free spot on the source surface | `--seed` |
| Target | an automatically chosen free, reachable spot on the destination surface | `--place x,y,yaw` (in that surface's frame) |

**Partial views (later stage):** `--perception camera`. The PCD then only builds the physics object; the planner sees a
partial cloud rendered from a simulated depth camera.

## Layout
```
mjcf/
├── sysmic_v2.xml          the robot (never edited)
├── sysmic_v2_scene.xml    robot + shelf riser (top at z = 0.725) + table (top at z = 0.85); no object
└── meshes/sysmic_v2/      robot meshes
src/sysmic_rl/             the package (built milestone by milestone, see the roadmap)
tests/test_mjcf.py         robot and scene checks
docs/design_notes.md       robot, scene and control facts carried over from the first version
```

## Roadmap
Every milestone ends with:
- its module README;
- its tests;
- the full test suite passing;
- a demo command.

| # | Milestone | Module | Status |
|---|---|---|---|
| M0 | Clean slate: scene without utensils, new dependencies, MJCF tests, design notes | — | ✅ done |
| M1 | Sim core: load the scene with `MjSpec`, torque overrides, add an object body at runtime, step / pose / render | `sim/` | next |
| M2 | Objects from PCD: clean → normals → surface mesh → convex decomposition (CoACD) → mass / inertia → cached assets | `objects/` | |
| M3 | Robot + planning: FK / IK (heading-frame targets), collision checker, RRT-Connect, min-jerk timing | `robot/`, `planning/` | |
| M4 | Grasping: antipodal candidates on the cloud for the finger + jaw gripper, scored and filtered by reach / collision | `grasping/` | |
| M5 | Placing: stable resting poses, free reachable spots on the shelf riser or the table | `placing/` | |
| M6 | Task executor + CLI + evaluation, both commands end to end (target ≥ 85%) | `tasks/`, `cli.py` | |
| M7 | Partial-view perception: simulated depth camera, plane removal, object cloud | `perception/` | |
| M8 | Learning: Gym env, demos from the executor, BC → RL | `rl/` | |

## Setup and tests
```bash
uv sync                                   # mujoco, numpy, gymnasium, open3d, trimesh, coacd, scipy (+ pytest in the dev group)
PYTHONPATH= uv run pytest                 # PYTHONPATH= keeps ROS pytest plugins out
uv run python tests/test_mjcf.py          # open the scene in the MuJoCo viewer
```

| Test | Checks |
|---|---|
| `test_robot_joints_actuators_and_limits` | 13 position-controlled joints (plus 2 unused wheel actuators), `ctrlrange` equals the joint range, the MJCF torque clamps the sim will override |
| `test_xml_well_formed_and_mesh_files_exist` | strict XML, every mesh file present |
| `test_scene_includes_robot_unchanged` | the scene adds to the robot without altering it |
| `test_scene_has_shelf_table_and_no_object` | riser top at 0.725 inside the robot's base, table top at 0.85, no free bodies or mocap objects |
| `test_robot_at_rest_does_not_touch_shelf_or_table` | both surfaces are free at the home pose |

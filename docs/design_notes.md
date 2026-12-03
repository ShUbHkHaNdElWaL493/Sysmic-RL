# Design notes carried over from the first version

The first version (commit `41af6c6`, branch `main-v2`) did utensil pick-and-place in three stages: scripted expert, then
behaviour cloning (BC), then SAC fine-tuning. These are the facts about the robot, the scene and control that it worked out.
The rebuild needs them; the old code is no longer in the tree.

## Robot model (`mjcf/sysmic_v2.xml`, never edited)
- **Joints:**
  - a shared **lift** (prismatic, `qpos[0]` of the 13 controlled joints);
  - per arm: `pan, shoulder, elbow, wrist_flex, wrist_roll, gripper`. That is 5 DOF, plus the gripper.
  - Joint names: `arm_<side>_{pan,shoulder,elbow,wrist_flex,wrist_roll,gripper}_joint`.
  - Every joint has one position actuator, with `ctrlrange` equal to the joint range.
  - There are also two wheel actuators (`wheel_left`, `wheel_right`; 15 actuators in all). The base is fixed and the
    wheels are not used.
- **Torque:**
  - The MJCF clamps every joint at ±3 N·m (`actuatorfrcrange`, `forcerange` ±11). That can't hold an outstretched arm
    carrying an object.
  - Override at load:
    - **arm joints 11 N·m;**
    - **grippers 6 N·m.** At 3 N·m a pinch slips.
- **Gripper:** a fixed finger on `arm_<side>_wrist_roll_link` and a moving jaw on `arm_<side>_jaw_link`. All meshes collide as
  convex hulls.
  - **Grasp point**, in the wrist-roll-link frame: left `(0.120, 0.0027, 0.0047)`, right `(0.120, -0.0027, 0.0047)`. That is where
    a 1 cm rod sits when clamped, about 1.7 cm behind the fingertip and about 6 mm from the wrist-roll axis.
  - **Tool axis** (along the fingers, the wrist-roll axis): `+x` of that link.
  - **Closing direction** of the jaw at the grasp point: left `(0, -0.5, -0.866)`, right `(0, 0.5, -0.866)`.
  - The fixed finger's inner face is tilted about 29° to the tool axis:
    - face normal: left `(-0.482, -0.438, -0.759)`, right `(-0.482, 0.438, -0.759)`;
    - 4.2 mm from the grasp point.
    - A flat part has to be aligned with this face, not with the tool axis.
  - **Gripper angles:**
    - closed `1.75`. The jaw reaches a 1 cm rod at `1.52`, so 1.75 squeezes.
    - pre-grasp `1.25`, with the jaw about 2.6 cm from the finger.
    - fully open `-0.1`. This swings the long jaw out about 90° into anything nearby, so only open as far as the grasp needs.
- **Kinematics:** 5-DOF arms cannot choose the tool heading freely. It follows the pan joint.
  - Express orientation targets in the **heading frame** `B(h) = [h, z × h, z]`, where `h` is the horizontal direction of the
    tool axis.
  - Keeping the target's coefficients fixed in that frame keeps the tool pitch and the jaw roll while the heading follows the arm.
  - Damped least-squares IK over the lift plus the active arm worked well:
    - damping 0.02;
    - 1 rad of orientation error weighted like 0.25 m of position error;
    - steps of at most 0.15.
- **Home pose:** arm joints `(0, 0, 0, 0, 0)`, gripper `-0.1`. The lift goes between 0.08 and 0.30 m; the hands clear a
  tumbler-height object on the shelf from 0.08 m.

## Scene (`mjcf/sysmic_v2_scene.xml`)
- **Shelf riser:**
  - site `shelf` and geom `shelf_top`, inside the robot's own shelf;
  - top at **z = 0.725**, area 13.5 × 45.5 cm, centred at `x = 0.175`.
  - It is the lowest height at which the arms could still handle a plate, a bowl and a tumbler. At 0.65 m most grasps
    were unreachable.
- **`base_link`** collides as its convex hull, which fills the shelf recess. Exclude `base_link` against any object that
  rests on the riser; the object rests on `shelf_top` instead.
- **Table:**
  - body `table`, with its origin at the centre of the top face;
  - top at a fixed **z = 0.85**, in front of the robot;
  - the first version re-posed it every episode: y in ±0.15, any yaw, 0–5 cm beyond the front limit (the front edge of the shelf
    plus 5 mm).
  - Workspace checks must use `mj_geomDistance`, because bodies welded to the world never report contacts.
- **Ignore contacts that already exist at the home pose.** They are mesh-overlap artefacts.
- **Ignore these contacts too** (they are not failures):
  - fingertips against the table or the shelf;
  - the arm against the object it is grasping.
- The `multiccd` flag helped flat resting contacts.
- The robot's self-collision `<exclude>`s are listed in the scene XML. They are needed because the convex hulls of adjacent
  links overlap.

## Control
- **Rates:**
  - physics timestep 2 ms;
  - `frame_skip` 10, so control runs at **50 Hz**.
- **Position targets:** each step moves a joint's position target by `action × scale`, smoothed by an EMA (α = 0.25). Scales per
  step:
  - arm 0.05 rad;
  - gripper 0.08;
  - lift 0.005 m.
- **Anti-windup:** clamp each target to `qpos ± max_lag`:
  - arm 0.15;
  - gripper 0.30;
  - lift 0.03.
- **Motion:** move with a **minimum-jerk** timing law, `s = 10τ³ − 15τ⁴ + 6τ⁵`, along straight joint-space segments.
  - Size the duration from the peak speed and acceleration.
  - Read the start of each move when it begins, not when it is queued. A queued "across" move that read its start early
    dropped the object back down before carrying it across.
  - The gripper ramps at half its maximum speed.
- **Carrying:**
  - Lift straight up to the carry height (the highest of the goal, the shelf and the object at rest, plus 4 cm).
  - Move across in 1 cm Cartesian IK steps.
  - Above the goal, **re-plan the descent from the measured object pose**; the object slips in the grip.
  - Release 4 mm above the surface, hold still for 5 steps first, then open over 15 steps.
- **Grasping:**
  - Approach a pre-grasp 6 cm back from the grasp point (along the tool, diagonally, or from above), then move slowly into the grasp.
  - Close for 30 steps, then check contact on both the finger and the jaw.
  - Allow up to 2 attempts, re-planning from the current state.
  - If the grip is lost for 8 consecutive steps during the carry, re-plan.

## What the first version learned about learning (relevant when RL is added)
- A scripted expert (planner plus tracking) succeeded **85%** of the time. Its failures were mostly grasps or carries the
  planner could not find.
- **BC** worked only with:
  - noisy demonstrations (noise 0.5–0.7 on the executed actions, clean labels);
  - stage cues in the observation (sub-goal, phase flags);
  - extra loss weight on the gripper at close and release.
- **SAC fine-tuning** needed:
  - a fixed temperature;
  - a LayerNorm critic that masks the idle arm;
  - a clipped target;
  - a **constant** BC term;
  - a large success bonus.
- **Two reward traps:**
  - **Holding a placed object** paid more than finishing once the bonus came late. Fixed by not paying reach, grasp or lift
    once the object was placed.
  - **Hovering above the goal** still earned that pay, because the condition was "placed". Fix: stop it whenever the object is
    held near the goal.
- **Drift:** continuation runs peaked around 120k steps and then lost grasping in states the demos did not cover. A lower
  learning rate (1e-4) delayed this but did not stop it. RL kept trading one object or arm against another. The best policy
  reached **56%**.
- **Keep demonstrations balanced** per arm and per object: the side with more data improved and the other one drifted.
- **Evaluation:** use at least 50 episodes and verify any "best" model over 200. Twenty-episode rates are ±11%.

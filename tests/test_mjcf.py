"""MJCF tests: the robot (mjcf/sysmic_v2.xml, never edited) and the scene (mjcf/sysmic_v2_scene.xml), on the raw compiled
models. The scene has no object: a task's object is added at runtime from a PCD file.

  PYTHONPATH= uv run pytest tests/test_mjcf.py             # the checks (about a second)
  uv run python tests/test_mjcf.py [-m path/to/file.xml]   # open a model in the MuJoCo viewer (default: the scene)
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "mjcf" / "sysmic_v2.xml"
SCENE_XML = ROOT / "mjcf" / "sysmic_v2_scene.xml"
ARM_JOINTS = ("pan", "shoulder", "elbow", "wrist_flex", "wrist_roll", "gripper")
JOINTS = ["lift_joint"] + [f"arm_{s}_{j}_joint" for s in ("left", "right") for j in ARM_JOINTS]
TABLE_Z = 0.85          # top of the table (docs/design_notes.md)
SHELF_Z = 0.725         # top of the shelf riser


def _robot():
    return mujoco.MjModel.from_xml_path(str(ROBOT_XML))


def _scene():
    return mujoco.MjModel.from_xml_path(str(SCENE_XML))


# ------------------------------------------------------------------ robot
def test_robot_joints_actuators_and_limits():
    """13 position-controlled joints (lift + 2 x 6), ctrlrange = joint range, and the MJCF torque clamps the sim
    overrides at load (docs/design_notes.md: +-3 N*m is too weak to hold an outstretched arm with an object)."""
    m = _robot()
    assert m.opt.timestep == 0.002 and m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    j2a = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
    assert m.nu == len(JOINTS) + 2 and {m.actuator(a).name for a in range(m.nu)} >= {"wheel_left", "wheel_right"}   # + 2 wheels (unused)
    for name in JOINTS:
        j = m.joint(name).id                                      # raises if the joint is missing
        a = j2a[j]
        assert m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
        assert np.allclose(m.actuator_ctrlrange[a], m.jnt_range[j], atol=1e-5), name
        if name != "lift_joint":
            assert np.allclose(m.jnt_actfrcrange[j], (-3, 3)), name
    assert np.allclose(m.jnt_range[m.joint("lift_joint").id], (0, 0.447677), atol=1e-6)
    for s in ("left", "right"):                                   # the gripper bodies the grasp model refers to
        assert m.body(f"arm_{s}_wrist_roll_link").id > 0 and m.body(f"arm_{s}_jaw_link").id > 0


def test_xml_well_formed_and_mesh_files_exist():
    """Both files parse as strict XML (MuJoCo's parser tolerates e.g. "--" inside comments) and every mesh exists."""
    for xml in (ROBOT_XML, SCENE_XML):
        for mesh in ET.parse(xml).getroot().iter("mesh"):
            f = mesh.get("file")
            if f:
                assert (xml.parent / f).is_file(), f"{xml.name}: {f}"


def test_scene_includes_robot_unchanged():
    r, s = _robot(), _scene()
    for b in range(r.nbody):
        assert s.body(r.body(b).name).id >= 0
    for j in range(r.njnt):
        name = r.joint(j).name
        js = s.joint(name).id
        assert np.allclose(s.jnt_range[js], r.jnt_range[j]) and np.allclose(s.jnt_actfrcrange[js], r.jnt_actfrcrange[j]), name
    assert s.nu == r.nu and s.opt.timestep == r.opt.timestep


# ------------------------------------------------------------------ scene
def test_scene_has_shelf_table_and_no_object():
    m = _scene()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    site, riser = m.site("shelf").id, m.geom("shelf_top").id
    riser_top = m.geom_pos[riser][2] + m.geom_size[riser][2]
    assert abs(riser_top - SHELF_Z) < 1e-6 and abs(m.site_pos[site][2] - riser_top) < 1e-6
    assert np.allclose(m.site_pos[site][:2], m.geom_pos[riser][:2]) and np.allclose(m.site_size[site][:2], m.geom_size[riser][:2])
    # the riser stands inside the robot's base (whose convex hull fills the shelf recess)
    base = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("base_link").id and m.geom_contype[g])
    mid = m.geom_dataid[base]
    verts = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    world = d.geom_xpos[base] + verts @ d.geom_xmat[base].reshape(3, 3).T
    r_lo, r_hi = m.geom_pos[riser] - m.geom_size[riser], m.geom_pos[riser] + m.geom_size[riser]
    assert np.all(r_lo[:2] >= world.min(axis=0)[:2] - 1e-6) and np.all(r_hi[:2] <= world.max(axis=0)[:2] + 1e-6)
    table = m.body("table").id
    top = m.geom("table_top").id
    assert abs(m.body_pos[table][2] - TABLE_Z) < 1e-9
    assert abs(m.geom_pos[top][2] + m.geom_size[top][2]) < 1e-9          # body origin = centre of the top face
    assert riser_top < TABLE_Z - 0.05
    assert not any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(m.njnt))   # no object in the scene
    assert m.nmocap == 0 and not any(m.body(b).name.startswith("obj") for b in range(m.nbody))


def test_robot_at_rest_does_not_touch_shelf_or_table():
    """At the default (home) configuration nothing of the robot touches the riser or the table: they are free surfaces."""
    m = _scene()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    surfaces = {m.geom("shelf_top").id, m.geom("table_top").id}
    for c in d.contact[:d.ncon]:
        assert not ({c.geom1, c.geom2} & surfaces and c.dist < 0), (m.geom(c.geom1).name, m.geom(c.geom2).name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="open an MJCF model in the MuJoCo viewer")
    p.add_argument("-m", "--model", default=str(SCENE_XML))
    import mujoco.viewer
    mujoco.viewer.launch(mujoco.MjModel.from_xml_path(p.parse_args().model))

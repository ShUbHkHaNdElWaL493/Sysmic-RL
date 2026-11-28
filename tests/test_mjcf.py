"""MJCF tests: the robot (mjcf/sysmic_v2.xml) and the scene (mjcf/sysmic_v2_scene.xml), on the raw compiled models.

  PYTHONPATH= uv run pytest tests/test_mjcf.py             # the checks (a few seconds, no env / reach cloud)
  uv run python tests/test_mjcf.py [-m path/to/file.xml]   # open a model in the MuJoCo viewer (default: the scene)
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from sysmic_rl.env import object_generator as og  # noqa: E402
from sysmic_rl.env.config import ARMS, OBJECT_SPECS, SCENE_XML, WS_ROOT, SceneConfig  # noqa: E402

ROBOT_XML = WS_ROOT / "mjcf" / "sysmic_v2.xml"
SCENE = Path(SCENE_XML)


def _robot():
    return mujoco.MjModel.from_xml_path(str(ROBOT_XML))


def _scene():
    return mujoco.MjModel.from_xml_path(str(SCENE))


def _range(m, joint):
    return m.jnt_range[m.joint(joint).id]


# ------------------------------------------------------------------ robot
def test_robot_mjcf_loads_and_matches_arm_specs():
    m = _robot()
    assert m.opt.timestep == 0.002 and m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    j2a = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
    for name in ["lift_joint"] + [j for s in ("left", "right") for j in ARMS[s].joints]:
        j = m.joint(name).id                                      # raises if the joint is missing
        assert j in j2a, f"{name}: no actuator"
        a = j2a[j]
        assert m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE, name
        assert np.allclose(m.actuator_ctrlrange[a], m.jnt_range[j], atol=1e-5), name   # position targets = joint range
    for s in ("left", "right"):
        for name in ARMS[s].joints:                               # what SceneConfig.*_torque_limit overrides
            j = m.joint(name).id
            assert np.allclose(m.jnt_actfrcrange[j], (-3, 3)), name
            assert np.allclose(m.actuator_forcerange[j2a[j]], (-11, 11)), name
        assert m.body(ARMS[s].finger_body).id > 0 and m.body(ARMS[s].jaw_body).id > 0
    assert np.allclose(_range(m, "lift_joint"), (0, 0.447677), atol=1e-6)


def test_xml_well_formed_and_mesh_files_exist():
    """Both files parse as strict XML (MuJoCo's own parser tolerates e.g. "--" inside comments) and every mesh exists."""
    for xml in (ROBOT_XML, SCENE):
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
def test_scene_elements_match_config():
    m, sc = _scene(), SceneConfig()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    site, riser = m.site(sc.shelf_site).id, m.geom("shelf_top").id
    riser_top = m.geom_pos[riser][2] + m.geom_size[riser][2]
    assert abs(m.site_pos[site][2] - riser_top) < 1e-6
    assert np.allclose(m.site_pos[site][:2], m.geom_pos[riser][:2]) and np.allclose(m.site_size[site][:2], m.geom_size[riser][:2])
    base = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("base_link").id and m.geom_contype[g])
    mid = m.geom_dataid[base]
    verts = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    world = d.geom_xpos[base] + verts @ d.geom_xmat[base].reshape(3, 3).T             # base mesh in the world frame
    lo, hi = world.min(axis=0), world.max(axis=0)
    r_lo, r_hi = m.geom_pos[riser] - m.geom_size[riser], m.geom_pos[riser] + m.geom_size[riser]
    assert np.all(r_lo[:2] >= lo[:2] - 1e-6) and np.all(r_hi[:2] <= hi[:2] + 1e-6)   # the riser stands in the robot's base
    table = m.body("table").id
    assert abs(m.body_pos[table][2] - sc.table_z) < 1e-9 and riser_top < sc.table_z - 0.05
    goal = m.body("goal")
    assert m.body_mocapid[goal.id] >= 0
    assert all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in range(m.ngeom) if m.geom_bodyid[g] == goal.id)
    utensils = {m.body(b).name[4:] for b in range(m.nbody) if m.body(b).name.startswith("obj_")}
    assert utensils == set(sc.objects) == set(OBJECT_SPECS)
    for n in sc.objects:
        b = m.body(f"obj_{n}").id
        j = m.body_jntadr[b]
        assert m.body_jntnum[b] == 1 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.joint(j).name == f"obj_{n}_joint"


def test_utensil_bodies_well_formed():
    m = _scene()
    base = m.body("base_link").id
    excl = {(int(e >> 16), int(e & 0xFFFF)) for e in m.exclude_signature}
    for n in SceneConfig().objects:
        b = m.body(f"obj_{n}").id
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        vis = [g for g in geoms if m.geom_group[g] == 2]
        col = [g for g in geoms if m.geom_group[g] == 3]
        assert vis and col and len(vis) + len(col) == len(geoms), n
        assert all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in vis), n
        assert all(m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] for g in col), n
        assert (base, b) in excl or (b, base) in excl, f"{n}: no base_link exclude"
        inertia = m.body_inertia[b]
        assert 0.05 < m.body_mass[b] < 0.5 and np.all(inertia > 0) and inertia.max() / inertia.min() < 10, n


def test_scene_matches_generator(tmp_path):
    """The generated blocks of the scene XML and the committed meshes are exactly what object_generator writes
    (no hand edits, no stale meshes)."""
    names = SceneConfig().objects
    text = SCENE.read_text()
    shelf_z = float(ET.fromstring(text).find(".//site[@name='shelf']").get("pos").split()[2])
    bodies, _, meshes = og.build(names, shelf_z=shelf_z, mesh_dir=tmp_path)
    assert og.scene_text(text, bodies, meshes, names, shelf_z) == text
    for mesh in meshes:
        assert (tmp_path / f"{mesh}.obj").read_text() == (og.MESH_DIR / f"{mesh}.obj").read_text(), mesh
    committed = {p.stem for p in og.MESH_DIR.glob("*.obj")}
    assert committed == set(meshes), f"unused / missing utensil meshes: {committed ^ set(meshes)}"


def test_utensils_rest_on_riser():
    """At the default poses every utensil settles on the riser within 1 s: barely moves, stays upright, no overlaps."""
    m = _scene()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    riser = m.geom("shelf_top").id
    top = m.geom_pos[riser][2] + m.geom_size[riser][2]
    on_shelf = [n for n in SceneConfig().objects if og.STYLE[n] == "rim"]
    p0 = {n: d.xpos[m.body(f"obj_{n}").id].copy() for n in on_shelf}
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    for n in on_shelf:
        b = m.body(f"obj_{n}").id
        assert np.linalg.norm(d.xpos[b] - p0[n]) < 0.005, n
        assert d.xmat[b][8] > np.cos(np.radians(3)), n
        assert abs(d.xpos[b][2] - top) < 0.002, n
    deep = [(m.geom(d.contact.geom[i, 0]).name, m.geom(d.contact.geom[i, 1]).name) for i in range(d.ncon)
            if d.contact.dist[i] < -0.001]
    assert not deep, deep


def _ray(m, d, obj, origin_local, dir_local):
    """Distance along a ray (object frame) to the first collision geom (group 3) of that utensil, or None."""
    b = m.body(f"obj_{obj}").id
    R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
    geomid = np.zeros(1, dtype=np.int32)
    groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    dist = mujoco.mj_ray(m, d, p + R @ np.array(origin_local), R @ np.array(dir_local, dtype=float), groups, 1, -1, geomid)
    return None if geomid[0] < 0 or m.geom_bodyid[geomid[0]] != b else dist


def test_utensil_shapes():
    m = _scene()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    down = (0, 0, -1)
    # plate / bowl / tumbler / ramekin are hollow: a ray from above the centre reaches only the floor
    assert _ray(m, d, "tumbler", (0, 0, 0.3), down) > 0.3 - 0.007
    assert _ray(m, d, "bowl", (0, 0, 0.2), down) > 0.2 - 0.004
    assert _ray(m, d, "plate", (0, 0, 0.2), down) > 0.2 - 0.004
    assert _ray(m, d, "ramekin", (0, 0, 0.2), down) > 0.2 - 0.005
    # bowl: straight vertical wall (same radius low and high), rounded where it meets the floor
    bowl = OBJECT_SPECS["bowl"]
    r_hi, r_lo = _ray(m, d, "bowl", (0, 0, 0.035), (1, 0, 0)), _ray(m, d, "bowl", (0, 0, 0.015), (1, 0, 0))
    assert abs(r_hi - r_lo) < 1e-3 and abs(r_hi - (bowl.radius - 2 * bowl.grip_half)) < 2e-3
    assert _ray(m, d, "bowl", (0, 0, 0.004), (1, 0, 0)) < r_lo - 0.003                  # the fillet
    assert OBJECT_SPECS["plate"].radius - bowl.radius > 0.01                            # clearly smaller than the plate
    # ramekin: wall slightly tapered (wider at the rim)
    assert _ray(m, d, "ramekin", (0, 0, 0.035), (1, 0, 0)) > _ray(m, d, "ramekin", (0, 0, 0.012), (1, 0, 0)) + 1e-3


# ------------------------------------------------------------------ viewer
def main() -> None:
    parser = argparse.ArgumentParser(description="Open an MJCF model in the MuJoCo viewer.")
    parser.add_argument("-m", "--mjcf", default=str(SCENE), help="path to the MJCF file (.xml)")
    args = parser.parse_args()
    if not Path(args.mjcf).exists():
        raise FileNotFoundError(f"MJCF file not found: {args.mjcf}")
    import mujoco.viewer as mj_viewer
    mj_viewer.launch_from_path(str(args.mjcf))


if __name__ == "__main__":
    main()

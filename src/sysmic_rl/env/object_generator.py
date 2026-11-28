"""Utensil generator: smooth visual meshes (OBJ) + primitive collision geoms (MJCF) + OBJECT_SPECS for the utensils.

  uv run python -m sysmic_rl.env.object_generator            # write the meshes, print the XML bodies and specs
  uv run python -m sysmic_rl.env.object_generator --write    # ... and splice them into the scene XML and config.py
  uv run python -m sysmic_rl.env.object_generator --write --shelf-z 0.75 --names plate,bowl,tumbler,fork

Object frame: +z up, metres; origin = centre of the base bottom (cutlery: centre of its footprint, +x towards the handle
end). MuJoCo collides a mesh as its convex hull (which would fill the hollow dishes / the tumbler), so each utensil
collides through primitives (group 3) and the mesh is visual only (group 2). Masses come from the collision geoms.
`--write` rewrites everything between the `generated utensils` markers in the scene XML (mesh assets, the shelf riser +
`shelf` site at --shelf-z, bodies, contact excludes), the OBJECT_SPECS block and the default SceneConfig.objects in
config.py. Afterwards: `uv run pytest`, and re-collect demos.

Default set (NAMES), chosen by scripted-expert pass rate:
  plate   : flat floor + straight conical rim (`plate_alpha` from horizontal)     grasp: rim pinch, both arms
  bowl    : straight vertical wall, rounded (filleted) edge to the floor, 9 cm    grasp: rim pinch, one arm
  tumbler : slightly tapered straight wall, thick base, rounded bottom edge       grasp: rim pinch, one arm
  ramekin : small terracotta pot, tapered straight wall                          grasp: rim pinch, one arm
Also in CATALOG (built on request, not in the default scene: low expert pass rates, see the env README):
  saucer  : 9 cm sloped dish
  fork / spoon / spatula : 12 cm, arched round 1 cm handle (middle raised off the surface)   grasp: across the handle
"""
from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np

from .config import WS_ROOT

MESH_DIR = WS_ROOT / "mjcf" / "meshes" / "utensils"
SCENE = WS_ROOT / "mjcf" / "sysmic_v2_scene.xml"
CONFIG = WS_ROOT / "src" / "sysmic_rl" / "env" / "config.py"
SHELF_Z = 0.725                                           # default riser top (--shelf-z)
SHELF_FLOOR = 0.488                                       # bottom of the riser block (inside the robot's shelf recess)
SHELF_X, SHELF_HX, SHELF_HY = 0.175, 0.0675, 0.2275       # usable shelf top: centre x, half-depth, half-width
TABLE_Z = 0.85                                            # table top in the scene XML
SEG = 64                                                  # visual revolution segments
FRIC = 'friction="1 0.005 0.0001" condim="4"'
CER, COL, GLASS, STEEL = "0.93 0.93 0.95 1", "0.6 0.6 0.6 0.4", "0.75 0.85 1 0.45", "0.78 0.79 0.82 1"
CLAY, WOOD = "0.78 0.42 0.28 1", "0.55 0.38 0.22 1"
CATALOG = ("plate", "bowl", "tumbler", "fork", "spoon", "spatula", "ramekin", "saucer")   # everything build() can make
NAMES = ("plate", "bowl", "tumbler", "ramekin")           # default set written by --write (--names to change)
STYLE = {"plate": "rim", "bowl": "rim", "tumbler": "rim", "ramekin": "rim", "saucer": "rim",
         "fork": "bar", "spoon": "bar", "spatula": "bar"}
# per-object grasp-offset correction (tool frame): (along the tool axis = depth in the jaw, along the closing axis), m
GRASP_OFFSET = {"plate": (-0.006, 0.0), "tumbler": (0.003, 0.0)}   # from the expert sweeps
MARK = "<!-- generated utensils: {} -->"                 # begin/end markers in the scene XML (assets/bodies/excludes/riser)


def start_poses(names, shelf_z, radii):
    """Default poses (what the viewer shows; reset() re-poses everything): rims in a row along the shelf, packed by
    their radii with equal gaps; bars on the table."""
    rims = [n for n in names if STYLE[n] == "rim"]
    bars = [n for n in names if STYLE[n] == "bar"]
    gap = (2 * SHELF_HY - sum(2 * radii[n] for n in rims)) / (len(rims) + 1)
    assert gap > 0, f"{rims} do not fit side by side on the shelf"
    out, y = {}, -SHELF_HY
    for n in rims:
        y += gap + radii[n]
        out[n] = (SHELF_X, round(y, 4), shelf_z)
        y += radii[n]
    yb = np.linspace(-0.12, 0.12, len(bars)) if len(bars) > 1 else [0.0]
    out.update({n: (0.50, round(float(y), 3), TABLE_Z) for n, y in zip(bars, yb)})
    return out


# ------------------------------------------------------------------ meshes
_OUT = [MESH_DIR]                                         # where write_obj() puts the meshes (see build())


def _volume(V, F):
    return np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6


def merge(*pieces):
    """Concatenate closed meshes [(V, F), ...], each oriented outward on its own."""
    Vs, Fs, n = [], [], 0
    for V, F in pieces:
        V, F = np.asarray(V, float), np.asarray(F, int)
        if _volume(V, F) < 0:
            F = F[:, ::-1]
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def write_obj(name, V, F):
    V, F = merge((V, F))
    _OUT[0].mkdir(parents=True, exist_ok=True)
    with open(_OUT[0] / f"{name}.obj", "w") as f:
        f.write(f"# {name}: generated by sysmic_rl.env.object_generator (object frame, metres). "
                f"volume={_volume(V, F):.3e} m^3\n")
        for v in V:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def revolve(profile, seg=SEG):
    """Closed profile [(r, z), ...] that starts and ends on the axis (r = 0) -> watertight triangle mesh."""
    prof = [(float(r), float(z)) for r, z in profile]
    assert prof[0][0] == 0 and prof[-1][0] == 0
    V, idx = [], []
    for r, z in prof:
        if r == 0:
            idx.append([len(V)] * seg)
            V.append((0, 0, z))
        else:
            idx.append(list(range(len(V), len(V) + seg)))
            V += [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), z) for k in range(seg)]
    return V, _grid_faces(idx, closed=True)


def _grid_faces(rows, closed):
    """Quads between consecutive rows of vertex indices (degenerate triangles dropped)."""
    F = []
    for A, B in zip(rows, rows[1:]):
        n = len(A)
        for k in range(n if closed else n - 1):
            k2 = (k + 1) % n
            a, b, c, d = A[k], A[k2], B[k], B[k2]
            F += [(a, b, d), (a, d, c)]
    return [f for f in F if len(set(f)) == 3]


def box_mesh(center, half):
    c, h = np.asarray(center, float), np.asarray(half, float)
    V = [c + h * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return V, F


def tube(path, half_w, half_h, n=72, seg=20):
    """Closed tube along a smooth curve through `path` [(x, z), ...] (in the xz-plane) with an elliptic cross-section:
    half-width half_w(x) along y, half-height half_h(x) in the plane."""
    P = np.array(path, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, t[-1], n)
    C = np.column_stack([np.interp(s, t, P[:, 0]), np.interp(s, t, P[:, 1])])
    for _ in range(6):                                            # round off the polyline's corners
        C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    V, rows = [], []
    for (x, z), (tx, tz) in zip(C, T):
        nx, nz = -tz, tx                                          # in-plane normal
        w, h = half_w(x), half_h(x)
        rows.append(list(range(len(V), len(V) + seg)))
        for k in range(seg):
            a = 2 * math.pi * k / seg
            V.append((x + h * math.sin(a) * nx, w * math.cos(a), z + h * math.sin(a) * nz))
    caps = []
    for end, row in ((C[0], rows[0]), (C[-1], rows[-1])):
        caps.append([len(V)] * seg)
        V.append((end[0], 0.0, end[1]))
    return V, _grid_faces([caps[0]] + rows + [caps[1]], closed=True)


def shell(xc, A, B, D, t, n=14, seg=48):
    """Spoon bowl: half-ellipsoid shell (semi-axes A, B, depth D, wall t), concave side up, bottom at z = 0."""
    V, rows_o, rows_i = [], [], []
    for rows, (a, b, dz, z0) in ((rows_o, (A, B, D, 0.0)), (rows_i, (A - t, B - t, D - t, t))):
        rows.append([len(V)] * seg)
        V.append((xc, 0.0, z0))
        for psi in np.linspace(0, math.pi / 2, n)[1:]:
            u, z = math.sin(psi), D - dz * math.cos(psi)
            rows.append(list(range(len(V), len(V) + seg)))
            V += [(xc + a * u * math.cos(2 * math.pi * k / seg), b * u * math.sin(2 * math.pi * k / seg), z)
                  for k in range(seg)]
    return V, _grid_faces(rows_o + rows_i[::-1], closed=True)


# ------------------------------------------------------------------ collision primitives
def f5(*v):
    return " ".join(f"{x:.5f}" for x in v)


def mat2quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


class Geoms:
    def __init__(self, obj):
        self.obj, self.lines = obj, []

    def add(self, typ, size, pos, mass, quat=(1, 0, 0, 0)):
        self.lines.append(f'      <geom name="obj_{self.obj}_g{len(self.lines)}" type="{typ}" size="{f5(*size)}" '
                          f'pos="{f5(*pos)}" quat="{f5(*quat)}" mass="{mass:.5f}" group="3" rgba="{COL}" {FRIC}/>')

    def capsule(self, a, b, r, mass):
        """Capsule between the xz-plane points a and b."""
        a, b = np.array([a[0], 0, a[1]]), np.array([b[0], 0, b[1]])
        L = np.linalg.norm(b - a)
        ez = (b - a) / L
        ex = np.cross([0, 1, 0], ez)
        R = np.column_stack([ex, np.cross(ez, ex), ez])
        self.add("capsule", (r, L / 2, 0), (a + b) / 2, mass, mat2quat(R))

    def ring(self, r1, z1, r2, z2, t, n, mass):
        """n overlapping boxes forming a wall band whose mid-line goes (r1, z1) -> (r2, z2), thickness t."""
        rm, zm, L = (r1 + r2) / 2, (z1 + z2) / 2, math.hypot(r2 - r1, z2 - z1)
        dr, dz = (r2 - r1) / L, (z2 - z1) / L
        w = max(r1, r2) * math.tan(math.pi / n) * 1.15
        for k in range(n):
            a = 2 * math.pi * k / n
            et = np.array([-math.sin(a), math.cos(a), 0])
            es = np.array([dr * math.cos(a), dr * math.sin(a), dz])
            R = np.column_stack([np.cross(et, es), et, es])
            self.add("box", (t / 2, w, L / 2), (rm * math.cos(a), rm * math.sin(a), zm), mass / n, mat2quat(R))

    def polyline(self, pts, t, n, mass):
        L = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
        for (a, b), l in zip(zip(pts, pts[1:]), L):
            self.ring(a[0], a[1], b[0], b[1], t, n, mass * l / sum(L))


# ------------------------------------------------------------------ utensils
def dish(name, R, H, t, alpha_deg, mass, floor_frac, grasp_drop):
    """Flat floor + straight (conical) wall rising at alpha from horizontal; outer rim radius R at height H."""
    a = math.radians(alpha_deg)
    rb = R - H / math.tan(a)                                     # outer radius of the flat bottom
    r_in = lambda z: rb + (z * math.cos(a) - t) / math.sin(a)    # inner wall surface
    r_mid = lambda z: rb + (z * math.cos(a) - t / 2) / math.sin(a)
    write_obj(name, *revolve([(0, 0), (rb, 0), (R, H), (R - t / math.sin(a), H), (r_in(t), t), (0, t)]))
    G = Geoms(name)
    G.add("cylinder", (rb, t / 2, 0), (0, 0, t / 2), mass * floor_frac)
    G.ring(r_mid(t), t, r_mid(H - t / 2), H - t / 2, t, 24, mass * (1 - floor_frac))
    zg = H - grasp_drop
    spec = dict(height=H, radius=R, extent=R, grasp_r=r_mid(zg), grasp_z=zg, wall_slope=a, footprint_y=R, grip_half=t / 2)
    return G, [name], CER, spec


def cup(name, rb, R, H, t, fillet, base_t, mass, floor_frac, grasp_drop, n_ring, rgba):
    """Straight wall from bottom radius rb up to rim radius R at height H (vertical if rb == R), joined to the flat
    floor by a fillet of radius `fillet` (outer surface); wall thickness t, floor thickness base_t."""
    a = math.atan2(H, R - rb)                                    # wall angle from horizontal
    w, n_in = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])   # wall dir, inward normal
    k = 1 / math.tan((math.pi - a) / 2)                          # corner -> tangent point distance per unit radius

    def arc(corner, f, n=8):
        """Fillet of radius f in the corner between the floor line and the wall line through `corner`."""
        c = np.array([corner[0] - f * k, corner[1] + f])
        return [c + f * np.array([math.cos(th), math.sin(th)]) for th in np.linspace(-math.pi / 2, a - math.pi / 2, n)]

    out_arc = arc((rb, 0.0), fillet)
    corner_in = np.array([rb, 0.0]) + t * n_in + (base_t - t * math.cos(a)) / math.sin(a) * w
    in_arc = arc(corner_in, max(fillet - t, 0.002))
    x_in_top = corner_in[0] + (H - base_t) / math.tan(a)
    prof = [(0, 0)] + [tuple(p) for p in out_arc] + [(R, H), (x_in_top, H)] + [tuple(p) for p in in_arc[::-1]] + [(0, base_t)]
    write_obj(name, *revolve(prof))
    G = Geoms(name)
    r0 = out_arc[0][0]
    G.add("cylinder", (r0, base_t / 2, 0), (0, 0, base_t / 2), mass * floor_frac)
    # collision wall: boxes along the wall's mid-line (fillet arc, then straight up)
    mid_arc = arc(np.array([rb, 0.0]) + t / 2 * n_in + (t / 2) * (1 - math.cos(a)) / math.sin(a) * w, fillet - t / 2, 3)
    r_mid = lambda z: rb + z / math.tan(a) - (t / 2) / math.sin(a)                         # wall mid-line radius at z
    pts = [tuple(p) for p in mid_arc if p[1] >= base_t / 2] + [(r_mid(H - t / 2), H - t / 2)]
    G.polyline(pts, t, n_ring, mass * (1 - floor_frac))
    zg = H - grasp_drop
    spec = dict(height=H, radius=R, extent=R, grasp_r=r_mid(zg), grasp_z=zg, wall_slope=a, footprint_y=R, grip_half=t / 2)
    return G, [name], rgba, spec


HANDLE_R = 0.005          # cutlery handle: a round 1 cm bar (what the gripper is calibrated for, GRASP_ROD_R)
HANDLE_MASS, NECK_MASS, PADDLE_MASS = 0.030, 0.002, 0.010     # NECK_MASS: per neck capsule
PADDLE = (0.0505, 0.0105, 0.011, 0.002)   # flat handle end lying on the surface: centre x, half-length, half-width, half-height


def handle_path(hz):
    """Handle centre-line (x, z) from the flat end paddle (+x) over the level middle (centre at height hz) to the neck."""
    return [(0.048, 0.0065), (0.040, 0.5 * (hz + 0.0065)), (0.028, hz), (0.0, hz), (-0.010, hz - 0.0025)]


def cutlery(kind, handle_z=0.016):
    """Fork / spoon, 12 cm (teaspoon size: fits the 13.5 cm deep shelf at any yaw): head lying flat at -x, neck rising
    to an arched round handle ending in a flat paddle at +x. It rests on the flat head and the flat paddle (both 2+ cm
    wide, so the closing jaw cannot roll it over). The level middle of the handle is ~1.1 cm off the surface, so the
    jaws can close across it (horizontally); the grasp point is above the centre of mass (a round bar pinched off its
    centre of mass would swing about the closing axis)."""
    G = Geoms(kind)
    HANDLE = handle_path(handle_z)
    if kind == "fork":
        neck = HANDLE[-1:] + [(-0.019, 0.0065), (-0.025, 0.0025)]
        bw = 0.011                                                    # head half-width
        head = [box_mesh((-0.031, 0, 0.001), (0.009, bw, 0.001)), box_mesh((-0.023, 0, 0.0015), (0.003, 0.0045, 0.0012))]
        head += [box_mesh((-0.050, y, 0.001), (0.010, 0.0017, 0.001)) for y in (-0.0093, -0.0031, 0.0031, 0.0093)]
        write_obj("fork_head", *merge(*head))
        head_geoms = [("box", (0.019, bw, 0.001), (-0.041, 0, 0.001), 0.012)]
        desc = "fork: 12 cm, 4 flat tines (2.2 cm wide), arched round 1 cm handle"
    elif kind == "spatula":
        neck = HANDLE[-1:] + [(-0.016, 0.0055), (-0.020, 0.0020)]
        bw = 0.017                                                    # blade half-width
        write_obj("spatula_head", *merge(box_mesh((-0.040, 0, 0.00075), (0.021, bw, 0.00075)),
                                         box_mesh((-0.019, 0, 0.0012), (0.002, 0.006, 0.0012))))
        head_geoms = [("box", (0.021, bw, 0.00075), (-0.040, 0, 0.00075), 0.012)]
        desc = "spatula: 12 cm, flat 4.2 x 3.4 cm blade, arched round 1 cm handle"
    else:
        neck = HANDLE[-1:] + [(-0.018, 0.0080), (-0.022, 0.0058)]   # ends at the bowl's rim
        bw, xc, A, D = 0.013, -0.041, 0.019, 0.006                    # bowl half-width, centre, half-length, depth
        write_obj("spoon_head", *shell(xc, A, bw, D, 0.0012))
        head_geoms = [("ellipsoid", (A, bw, 0.6 * D), (xc, 0, 0.6 * D), 0.010),
                      ("box", (0.009, 0.009, 0.00075), (xc, 0, 0.00075), 0.002)]   # flat spot under the bowl: rests steady
        desc = "spoon: 12 cm, 3.8 x 2.6 cm bowl, arched round 1 cm handle"
    for g in head_geoms:
        G.add(*g)
    path = HANDLE + neck[1:]
    neck_x = HANDLE[-1][0]
    frac = lambda x: float(np.clip((neck_x - x) / (neck_x - neck[-1][0]), 0, 1))
    px, pl, pw, ph = PADDLE
    paddle = tube([(px - pl, ph), (px + pl, ph)], lambda x: 0.0005 + pw * math.sqrt(max(0.0, 1 - ((x - px) / pl) ** 2)),
                  lambda x: ph, n=24)
    write_obj(f"{kind}_handle", *merge(tube(path, lambda x: HANDLE_R - 0.0016 * frac(x),
                                            lambda x: HANDLE_R - 0.0035 * frac(x)), paddle))
    head_geoms.append(("box", (pl, pw * 0.9, ph), (px, 0, ph), PADDLE_MASS))
    G.add(*head_geoms[-1])
    seg = list(zip(HANDLE, HANDLE[1:]))
    L = [math.dist(a, b) for a, b in seg]
    mx = [(m, p[0]) for _, _, p, m in head_geoms]
    for (a, b), l in zip(seg, L):
        G.capsule(a, b, HANDLE_R, HANDLE_MASS * l / sum(L))
        mx.append((HANDLE_MASS * l / sum(L), (a[0] + b[0]) / 2))
    for a, b in zip(neck, neck[1:]):
        G.capsule(a, b, 0.0022, NECK_MASS)
        mx.append((NECK_MASS, (a[0] + b[0]) / 2))
    gx = sum(m * x for m, x in mx) / sum(m for m, _ in mx)          # centre of mass along the bar
    assert HANDLE[3][0] <= gx <= HANDLE[2][0], f"{kind}: centre of mass x={gx:.4f} is off the level part of the handle"
    ext = max(px + pl, 0.060)
    z_top = max(z for _, z in HANDLE) + HANDLE_R
    desc += f" raised {handle_z - HANDLE_R:.3f} m off the surface, flat end; {sum(m for m, _ in mx):.3f} kg"
    spec = dict(height=z_top, radius=bw, extent=ext, grasp_r=gx, grasp_z=float(np.interp(gx, *zip(*HANDLE[::-1]))),
                wall_slope=0.0, footprint_y=0.05, grip_half=HANDLE_R)
    return G, [f"{kind}_head", f"{kind}_handle"], STEEL, spec, desc


def build(names=NAMES, plate_alpha=55.0, bowl_r=0.045, bowl_fillet=0.010, handle_z=0.016, shelf_z=SHELF_Z,
          mesh_dir=MESH_DIR):
    """Write the meshes of `names` to mesh_dir; returns ({name: body XML}, {name: spec dict}, [mesh names])."""
    from pathlib import Path
    _OUT[0] = Path(mesh_dir)
    make = {
        "plate": lambda: (*dish("plate", R=0.056, H=0.022, t=0.0027, alpha_deg=plate_alpha, mass=0.146, floor_frac=0.55,
                                grasp_drop=0.004),
                          f"plate: flat floor + conical rim at {plate_alpha:.0f} deg, 11.2 cm, 2.2 cm high, 2.7 mm wall, "
                          f"0.146 kg"),
        "bowl": lambda: (*cup("bowl", rb=bowl_r, R=bowl_r, H=0.045, t=0.0027, fillet=bowl_fillet, base_t=0.0027,
                              mass=0.182 * (bowl_r / 0.0575) ** 2, floor_frac=0.35, grasp_drop=0.006, n_ring=24, rgba=CER),
                         f"bowl: straight vertical wall, {bowl_fillet * 100:.1f} cm rounded edge at the floor, "
                         f"{bowl_r * 200:.1f} cm x 4.5 cm, 2.7 mm wall, {0.182 * (bowl_r / 0.0575) ** 2:.3f} kg"),
        "tumbler": lambda: (*cup("tumbler", rb=0.029, R=0.033, H=0.095, t=0.0025, fillet=0.006, base_t=0.006, mass=0.13,
                                 floor_frac=0.4, grasp_drop=0.006, n_ring=20, rgba=GLASS),
                            "tumbler: straight wall tapering 5.8 -> 6.6 cm, 9.5 cm tall, 2.5 mm wall, 6 mm base, 0.13 kg"),
        "ramekin": lambda: (*cup("ramekin", rb=0.031, R=0.034, H=0.040, t=0.0035, fillet=0.005, base_t=0.004, mass=0.11,
                                 floor_frac=0.4, grasp_drop=0.006, n_ring=20, rgba=CLAY),
                            "ramekin: terracotta, straight wall 6.2 -> 6.8 cm, 4 cm tall, 3.5 mm wall, 0.11 kg"),
        "saucer": lambda: (*dish("saucer", R=0.045, H=0.016, t=0.0025, alpha_deg=40, mass=0.08, floor_frac=0.55,
                                 grasp_drop=0.003),
                           "saucer: flat floor + conical rim at 40 deg, 9 cm, 1.6 cm high, 2.5 mm wall, 0.08 kg"),
        "fork": lambda: cutlery("fork", handle_z),
        "spoon": lambda: cutlery("spoon", handle_z),
        "spatula": lambda: cutlery("spatula", handle_z),
    }
    built = {name: make[name]() for name in names}
    start = start_poses(names, shelf_z, {n: b[3]["footprint_y"] for n, b in built.items()})
    bodies, specs, meshes = {}, {}, []
    for name in names:
        G, mesh, rgba, spec, desc = built[name]
        if name == "saucer":
            rgba = "0.55 0.75 0.85 1"
        x, y, z = start[name]
        lines = [f"    <!-- {desc} -->", f'    <body name="obj_{name}" pos="{x} {y} {z + 0.002:.3f}" quat="1 0 0 0">',
                 f'      <freejoint name="obj_{name}_joint"/>']
        lines += [f'      <geom name="obj_{name}_vis_{m}" type="mesh" mesh="utensil_{m}" contype="0" conaffinity="0" '
                  f'group="2" density="0" rgba="{rgba}"/>' for m in mesh]
        bodies[name] = "\n".join(lines + G.lines + ["    </body>"])
        specs[name] = spec
        meshes += mesh
    return bodies, specs, meshes


def riser_xml(shelf_z):
    half = (shelf_z - SHELF_FLOOR) / 2
    return (f'    <!-- Usable top of the shelf riser (static, does not move with the lift). Utensils spawn inside it. -->\n'
            f'    <site name="shelf" type="box" pos="{SHELF_X} 0 {shelf_z}" size="{SHELF_HX} {SHELF_HY} 0.001" '
            f'rgba="0 1 0 0.3" group="4"/>\n'
            f"    <!-- Shelf riser: a block standing in the robot's shelf (z = 0.496) up to z = {shelf_z} (generator option shelf-z), so the "
            f"utensils sit inside the arms'\n"
            f"         reach. It also is the utensils' collision surface: MuJoCo collides the base_link mesh as its convex "
            f"hull,\n         which fills the shelf recess, so utensil<->base_link contacts are excluded below. -->\n"
            f'    <geom name="shelf_top" type="box" size="{SHELF_HX} {SHELF_HY} {half:.4f}" '
            f'pos="{SHELF_X} 0 {SHELF_FLOOR + half:.4f}" rgba="0.35 0.35 0.4 1" friction="1 0.005 0.0001"/>')


def scene_text(text, bodies, meshes, names, shelf_z, mesh_root="meshes/utensils"):
    """The scene XML `text` with its generated blocks replaced (mesh files referenced under mesh_root)."""
    text = _splice(text, "assets", "\n".join(f'    <mesh name="utensil_{m}" file="{mesh_root}/{m}.obj"/>' for m in meshes),
                   "    ")
    text = _splice(text, "riser", riser_xml(shelf_z), "    ")
    text = _splice(text, "bodies", "\n".join(bodies[n] for n in names), "    ")
    return _splice(text, "excludes", "\n".join(f'    <exclude body1="base_link" body2="obj_{n}"/>' for n in names), "    ")


def spec_line(name, v):
    go = GRASP_OFFSET.get(name, (0.0, 0.0))
    return (f'    "{name}": ObjectSpec("{name}", {v["height"]:.4f}, {v["radius"]:.4f}, {v["extent"]:.4f}, "{STYLE[name]}", '
            f'{v["grasp_r"]:.4f}, {v["grasp_z"]:.4f}, {v["wall_slope"]:.3f}, {v["footprint_y"]:.4f}, {v["grip_half"]:.5f}'
            + (f', ({go[0]:.4f}, {go[1]:.4f})' if any(go) else '') + '),')


def _splice(text, block, new, indent):
    a, b = MARK.format(f"{block} begin"), MARK.format(f"{block} end")
    i, j = text.index(a) + len(a), text.index(b)
    return text[:i] + "\n" + new + "\n" + indent + text[j:]


def install(bodies, specs, meshes, names=NAMES, shelf_z=SHELF_Z):
    """Rewrite the generated blocks of the scene XML (mesh assets, riser, utensil bodies, base_link contact excludes),
    and the OBJECT_SPECS block and the default SceneConfig.objects of config.py."""
    SCENE.write_text(scene_text(SCENE.read_text(), bodies, meshes, names, shelf_z))
    c = CONFIG.read_text()
    c, k = re.subn(r"(OBJECT_SPECS = \{\n(?:    #[^\n]*\n)?)(?:    \"[^\n]*\n)+",
                   lambda mt: mt.group(1) + "\n".join(spec_line(n, specs[n]) for n in names) + "\n", c)
    c, k2 = re.subn(r"(    objects: tuple = )\([^)]*\)", lambda mt: mt.group(1) + repr(tuple(names)).replace("'", '"'), c)
    if k != 1 or k2 != 1:
        raise RuntimeError(f"OBJECT_SPECS block / SceneConfig.objects not found in {CONFIG}")
    CONFIG.write_text(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", default=",".join(NAMES), help=f"comma-separated utensils, from {','.join(CATALOG)}")
    ap.add_argument("--shelf-z", type=float, default=SHELF_Z, help="height of the riser top = where the utensils start (m)")
    ap.add_argument("--plate-alpha", type=float, default=55.0, help="plate rim angle from horizontal (deg)")
    ap.add_argument("--bowl-r", type=float, default=0.045, help="bowl radius (m)")
    ap.add_argument("--bowl-fillet", type=float, default=0.010, help="radius of the bowl's rounded floor edge (m)")
    ap.add_argument("--handle-z", type=float, default=0.016, help="height of the cutlery handle's centre at the grasp (m)")
    ap.add_argument("--write", action="store_true", help="splice the bodies into the scene XML and the specs into config.py")
    a = ap.parse_args()
    names = tuple(a.names.split(","))
    if unknown := set(names) - set(CATALOG):
        ap.error(f"unknown utensils {sorted(unknown)}")
    bodies, specs, meshes = build(names, a.plate_alpha, a.bowl_r, a.bowl_fillet, a.handle_z, a.shelf_z)
    print(f"meshes written to {MESH_DIR}")
    if a.write:
        install(bodies, specs, meshes, names, a.shelf_z)
        print(f"updated {SCENE.relative_to(WS_ROOT)} and OBJECT_SPECS in {CONFIG.relative_to(WS_ROOT)}")
    else:
        print("\n".join(bodies.values()))
        print("\n".join(spec_line(n, v) for n, v in specs.items()))
        print(json.dumps({n: {k: round(x, 5) for k, x in v.items()} for n, v in specs.items()}, indent=1))





if __name__ == "__main__":
    main()

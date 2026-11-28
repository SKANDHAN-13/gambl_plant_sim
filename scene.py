"""USD scene of the GAMBL tritium-extraction loop (pxr only).

Loop layout of the design study:

    GAMBL blanket (torus) --hot leg 1030 C--> [HOT-LEG PERMEATOR SLOT] --> heat exchanger
          ^                                                                     |
          +---------------- cold leg 740 C <-- [COLD-LEG PERMEATOR SLOT] <------+

One permeator is installed (placement = design variable); the other slot shows a ghost outline.
Permeator: tube LENGTH to scale (L = 5 m); RADIAL size exaggerated so the bundle is readable.
"""
from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from plant_model import Plant

# ------------------------------------------------------------------ layout
Z0, R0, A_FW, A_OUT, A_PLASMA = 3.2, 6.0, 1.45, 2.2, 0.8
CUT = (-140.0, -40.0)          # toroidal sector removed (faces the camera)
PIPE_R = 0.25                  # 0.5 m pipe, to scale
Z_HOT, Z_COLD = 7.2, 1.6
PERM_X = (12.5, 17.5)          # 5 m tubes (to scale)
VESSEL_R = 1.35                # exaggerated
TUBE_R = 0.075                 # exaggerated (real d = 4.7 mm)
N_VIS_TUBES = 61
HX_X, HX_R, HX_Z = 22.0, 1.2, (2.4, 6.4)
VAC_X = 15.0
VAC_UNIT_Z = 4.4

STEEL = (0.56, 0.58, 0.62)
DARK = (0.15, 0.16, 0.18)
# GAMBL material colours, following the GA "GAMBL - GA Modular Blanket" figure [1]
SIC_CASING = (0.55, 0.22, 0.06)     # SiC blanket modules / breeding containers (orange-brown)
SIC_W_FW = (0.93, 0.86, 0.40)       # graded SiC/W first wall tiles (yellow)
SIC_SUPPORT = (0.93, 0.94, 0.97)    # SiC structural supports (white truss)
INBOARD = (0.45, 0.18, 0.05)        # inboard column
VAC_IN = (0.05, 0.07, 0.14)    # vessel interior (vacuum) - dark so tubes / tritium pop
T_BLUE = (0.2, 0.85, 1.0)


def _torus_point(phi, theta, r):
    rr = R0 + r * np.cos(theta)
    return np.stack([rr * np.cos(phi), rr * np.sin(phi), Z0 + r * np.sin(theta)], -1)


def _nozzle(theta_deg):
    th = math.radians(theta_deg)
    return (R0 + A_OUT * math.cos(th), 0.0, Z0 + A_OUT * math.sin(th))


PATHS = {
    "hot_pipe_a": [_nozzle(48), (8.6, 0, 5.8), (9.6, 0, Z_HOT), (PERM_X[0] - 0.6, 0, Z_HOT)],
    "hot_perm": [(PERM_X[0], 0, Z_HOT), (PERM_X[1], 0, Z_HOT)],
    "hot_pipe_b": [(PERM_X[1] + 0.6, 0, Z_HOT), (HX_X, 0, Z_HOT), (HX_X, 0, HX_Z[1])],
    "hx": [(HX_X, 0, HX_Z[1]), (HX_X, 0, HX_Z[0])],
    "cold_pipe_a": [(HX_X, 0, HX_Z[0]), (HX_X, 0, Z_COLD), (PERM_X[1] + 0.6, 0, Z_COLD)],
    "cold_perm": [(PERM_X[1], 0, Z_COLD), (PERM_X[0], 0, Z_COLD)],
    "cold_pipe_b": [(PERM_X[0] - 0.6, 0, Z_COLD), (9.4, 0, Z_COLD), (8.4, 0, 1.55), _nozzle(-48)],
}
SLOTS = {"hot": ("hot_perm", Z_HOT), "cold": ("cold_perm", Z_COLD)}


def _len(p):
    p = np.asarray(p, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def path_lengths():
    """pipe lengths of the drawn layout -> PlantAssumptions"""
    return {k: _len(PATHS[s]) for k, s in (("L_hot_a", "hot_pipe_a"), ("L_hot_b", "hot_pipe_b"),
                                           ("L_cold_a", "cold_pipe_a"), ("L_cold_b", "cold_pipe_b"))}


# ------------------------------------------------------------------ geometry helpers
def resample(poly, step=0.12, fillet=0.6):
    P = np.asarray(poly, float)
    pts = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u, w = b - a, c - b
        r = min(fillet, 0.45 * np.linalg.norm(u), 0.45 * np.linalg.norm(w))
        p0, p1 = b - u / np.linalg.norm(u) * r, b + w / np.linalg.norm(w) * r
        pts.append(p0)
        for t in np.linspace(0, 1, 8)[1:-1]:
            pts.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t ** 2 * p1)
        pts.append(p1)
    pts.append(P[-1])
    pts = np.asarray(pts)
    out = [pts[0]]
    for i, s in enumerate(np.linalg.norm(np.diff(pts, axis=0), axis=1)):
        n = max(1, int(math.ceil(s / step)))
        out += [pts[i] + (pts[i + 1] - pts[i]) * k / n for k in range(1, n + 1)]
    out = np.asarray(out)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    return out, s / max(s[-1], 1e-9)


def sweep(center, radius, circ=14):
    n = len(center)
    T = np.gradient(center, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([0, 1.0, 0])
    N = np.cross(T[0], ref); N /= np.linalg.norm(N)
    th = np.linspace(0, 2 * np.pi, circ, endpoint=False)
    pts = []
    for i in range(n):
        if i:
            N = N - np.dot(N, T[i]) * T[i]; N /= np.linalg.norm(N)
        B = np.cross(T[i], N)
        pts += [center[i] + radius * (math.cos(t) * N + math.sin(t) * B) for t in th]
    idx = []
    for i in range(n - 1):
        for j in range(circ):
            a, b = i * circ + j, i * circ + (j + 1) % circ
            idx += [a, a + circ, b + circ, b]
    return np.asarray(pts), idx, circ


def hex_centers(n, pitch):
    pts = [(0.0, 0.0)]
    ring = 1
    while len(pts) < n:
        for side in range(6):
            a0, a1 = math.radians(60 * side), math.radians(60 * (side + 1))
            p0 = ring * pitch * np.array([math.cos(a0), math.sin(a0)])
            p1 = ring * pitch * np.array([math.cos(a1), math.sin(a1)])
            pts += [tuple(p0 + (p1 - p0) * k / ring) for k in range(ring)]
        ring += 1
    return np.array(pts[:n])


def _lut(name):
    try:
        import matplotlib
        return np.asarray(matplotlib.colormaps[name](np.linspace(0, 1, 256)))[:, :3]
    except Exception:
        t = np.linspace(0, 1, 256)[:, None]
        return (1 - t) * np.array([0.15, 0.02, 0.45]) + t * np.array([1.0, 0.9, 0.15])


LUT_C, LUT_T = _lut("plasma"), _lut("inferno")


def cmap(lut, x):
    return lut[(np.clip(x, 0, 1) * 255).astype(int)]


# ------------------------------------------------------------------ tritium particles
class TritiumParticles:
    """Visual: T atoms leave the tube walls (where local C is high), cross the vacuum shell,
    exit through the vacuum port and travel along the vacuum line to the pump.
    Emission rate is proportional to the model's extraction rate."""

    MAX = 3000

    def __init__(self, stage, path):
        self.pts = UsdGeom.Points.Define(stage, path)
        self.pts.CreateDisplayColorAttr([Gf.Vec3f(*T_BLUE)])
        self.pts.CreateWidthsAttr([0.12])
        self.pts.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.reset()

    def reset(self):
        self.p = np.zeros((0, 3)); self.wp = np.zeros((0, 3, 3)); self.k = np.zeros(0, int)

    def step(self, dt, plant: Plant, z, centers, rate_nom):
        slot = "hot_perm" if plant.knobs.placement == "hot" else "cold_perm"
        st = plant.perm.get(slot)
        if st and st["on"]:
            rate = plant.rate.get(slot, 0.0)
            n = np.random.poisson(min(rate / rate_nom, 3.0) * 420 * dt)
            if n:
                lam = max(-math.log(max(1 - st["eta"], 1e-6)), 1e-3)
                u = -np.log(1 - np.random.rand(n) * (1 - math.exp(-lam))) / lam   # pdf ~ C(x)
                x0, x1 = PERM_X if slot == "hot_perm" else PERM_X[::-1]
                x = x0 + (x1 - x0) * u
                c = centers[np.random.randint(len(centers), size=n)]
                a = np.random.rand(n) * 2 * np.pi
                start = np.stack([x, c[:, 0] + TUBE_R * np.cos(a), z + c[:, 1] + TUBE_R * np.sin(a)], 1)
                rad = np.stack([np.zeros(n), np.cos(a) + 0.4 * np.sign(c[:, 0] + 1e-9),
                                np.sin(a) + 0.4 * np.sign(c[:, 1] + 1e-9)], 1)
                rad[:, 1:] /= np.linalg.norm(rad[:, 1:], axis=1, keepdims=True)
                wall = start + rad * (VESSEL_R * 0.85 - np.linalg.norm(start[:, 1:] - [0, z], axis=1))[:, None]
                down = -1.0 if slot == "hot_perm" else 1.0
                port = np.tile([VAC_X, 0.0, z + down * (VESSEL_R - 0.1)], (n, 1))
                port[:, 0] += np.random.randn(n) * 0.05
                unit = np.tile([VAC_X, 0.0, VAC_UNIT_Z], (n, 1))
                self.p = np.concatenate([self.p, start])
                self.wp = np.concatenate([self.wp, np.stack([wall, port, unit], 1)])
                self.k = np.concatenate([self.k, np.zeros(n, int)])
        if len(self.p):
            tgt = self.wp[np.arange(len(self.p)), self.k]
            d = tgt - self.p
            dist = np.linalg.norm(d, axis=1)
            stepl = np.where(self.k == 0, 0.9, 2.2) * dt
            arrive = dist <= stepl
            self.p = np.where(arrive[:, None], tgt, self.p + d / np.maximum(dist, 1e-9)[:, None] * stepl[:, None])
            self.k = self.k + arrive
            keep = self.k < 3
            self.p, self.wp, self.k = self.p[keep][-self.MAX:], self.wp[keep][-self.MAX:], self.k[keep][-self.MAX:]
        pts = self.p if len(self.p) else np.array([[VAC_X, 0, -50.0]])
        self.pts.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))


# ------------------------------------------------------------------ scene
class PlantScene:
    def __init__(self, stage, plant: Plant):
        self.stage, self.plant = stage, plant
        self.meshes = []                  # (segment, colour primvar, u along segment, slot or None)
        self.color_mode = "tritium"
        self.C_scale = 1.0
        self.slot_prims = {"hot": [], "cold": []}     # shown when the permeator is in that slot
        self.ghost_prims = {"hot": [], "cold": []}    # shown when the slot is empty
        self.centers = hex_centers(N_VIS_TUBES, TUBE_R * 3.4)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        self._lights(); self._floor(); self._torus(); self._pipes()
        for slot in ("hot", "cold"):
            self._permeator(slot)
        self._hx(); self._vacuum()
        self.tritium = TritiumParticles(stage, "/World/Tritium")
        self._placement = None
        self.apply_placement()

    # ------------------------------------------------ primitives
    def _xf(self, prim, pos=(0, 0, 0), scale=None):
        x = UsdGeom.Xformable(prim); x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if scale is not None:
            x.AddScaleOp().Set(Gf.Vec3f(*scale))

    def cyl(self, path, r, h, axis, pos, color):
        c = UsdGeom.Cylinder.Define(self.stage, path)
        c.CreateRadiusAttr(r); c.CreateHeightAttr(h); c.CreateAxisAttr(axis)
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)]); self._xf(c, pos)
        return c

    def box(self, path, size, pos, color):
        c = UsdGeom.Cube.Define(self.stage, path)
        c.CreateSizeAttr(1.0); c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        self._xf(c, pos, scale=size)
        return c

    def mesh(self, path, pts, idx, color=None, vertex_colors=False):
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(map(int, idx))))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([4] * (len(idx) // 4)))
        if vertex_colors:
            pv = m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
            pv.Set(Vt.Vec3fArray.FromNumpy(np.full((len(pts), 3), 0.5, np.float32)))
            return m, pv
        m.CreateDisplayColorAttr([Gf.Vec3f(*(color or STEEL))])
        return m, None

    def tube_along(self, path, poly, r, color, circ=12):
        c, _ = resample(poly)
        p, i_, _ = sweep(c, r, circ)
        return self.mesh(path, p, i_, color=color)[0]

    def material(self, path, color, emissive=0.0):
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, path + "/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        if emissive:
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * emissive for c in color]))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    # ------------------------------------------------ parts
    def _lights(self):
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Dome")
        dome.CreateIntensityAttr(260.0); dome.CreateColorAttr(Gf.Vec3f(0.85, 0.9, 1.0))
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        sun.CreateIntensityAttr(1300.0); sun.CreateAngleAttr(1.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(55, 0, -25))

    def _floor(self):
        self.box("/World/Floor", (60, 30, 0.1), (9, 4, -0.05), (0.10, 0.11, 0.13))
        self.cyl("/World/Plinth", R0 * 0.9, 1.0, "Z", (0, 0, 0.5), DARK)

    def multi_tube(self, path, polys, r, color, circ=6):
        """many thin tubes merged into one mesh (keeps the prim count low)"""
        P, I, off = [], [], 0
        for poly in polys:
            c, _ = resample(poly, step=0.08, fillet=0.05)
            p, i_, _ = sweep(c, r, circ)
            P.append(p); I += [k + off for k in i_]; off += len(p)
        return self.mesh(path, np.concatenate(P), I, color=color)[0]

    def _support_frame(self, phi, r_in, r_out, n_struts):
        """SiC truss at toroidal angle phi: inner + outer poloidal ring and radial struts"""
        t = np.linspace(0, 2 * np.pi, 61)
        polys = [_torus_point(np.full_like(t, phi), t, r_in), _torus_point(np.full_like(t, phi), t, r_out)]
        for k in range(n_struts):
            th = 2 * np.pi * (k + 0.5) / n_struts
            polys.append([_torus_point(phi, th, r_in), _torus_point(phi, th, r_out)])
        return polys

    def _torus(self):
        """GAMBL: plasma | graded SiC/W first wall | PbLi in SiC breeding containers | SiC casing,
        with SiC structural supports (GAMBL's replacement for RAFM steel)"""
        lo, hi = map(math.radians, CUT)
        phis = np.linspace(hi, lo + 2 * np.pi, 120)
        ths = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        P, Th = np.meshgrid(phis, ths, indexing="ij")
        nt = len(ths)
        idx = []
        for i in range(len(phis) - 1):
            for j in range(nt):
                a, b = i * nt + j, i * nt + (j + 1) % nt
                idx += [a, b, b + nt, a + nt]
        # SiC blanket casing (outer surface of the modules)
        self.mesh("/World/Torus/SiCCasing", _torus_point(P, Th, A_OUT).reshape(-1, 3), idx, color=SIC_CASING)
        # graded SiC/W first wall: yellow tiles with darker joints (per-vertex pattern)
        _, pv = self.mesh("/World/Torus/FirstWall_SiCW", _torus_point(P, Th, A_FW).reshape(-1, 3), idx, vertex_colors=True)
        I, J = np.meshgrid(np.arange(len(phis)), np.arange(nt), indexing="ij")
        joint = ((I % 6) == 0) | ((J % 4) == 0)
        col = np.where(joint.reshape(-1, 1), np.array(SIC_W_FW) * 0.55, np.array(SIC_W_FW))
        pv.Set(Vt.Vec3fArray.FromNumpy(col.astype(np.float32)))
        # cut faces: FW | PbLi (coloured by tritium) | SiC casing, with SiC container walls + struts
        r1, r2 = A_FW + 0.24, A_OUT - 0.1
        supports = []
        for name, ph in (("CutA", phis[0]), ("CutB", phis[-1])):
            rs, cols = [A_FW, r1, r2, A_OUT], [SIC_W_FW, None, SIC_CASING]
            th = np.linspace(0, 2 * np.pi, 41)
            for k in range(3):
                pts = np.concatenate([_torus_point(np.full_like(th, ph), th, rs[k]),
                                      _torus_point(np.full_like(th, ph), th, rs[k + 1])])
                n = len(th)
                ii = sum(([j, j + 1, n + j + 1, n + j] for j in range(n - 1)), [])
                if cols[k] is None:
                    _, pvc = self.mesh(f"/World/Torus/{name}_PbLi", pts, ii, vertex_colors=True)
                    self.meshes.append(("blanket", pvc, np.full(len(pts), (ph % (2 * np.pi)) / (2 * np.pi)), None))
                else:
                    self.mesh(f"/World/Torus/{name}_{k}", pts, ii, color=cols[k])
            # supports drawn just in front of the face (towards the open sector)
            off = -0.012 if name == "CutA" else 0.012
            supports += self._support_frame(ph - off, r1, r2, 10)
        # free-standing SiC support frames in the open sector (they hold the modules)
        for deg in np.linspace(CUT[0] + 22, CUT[1] - 22, 3):
            supports += self._support_frame(math.radians(deg), r1, r2, 12)
        self.multi_tube("/World/Torus/SiCSupports", supports, 0.045, SIC_SUPPORT)
        # plasma
        ph = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        PP, TT = np.meshgrid(ph, th, indexing="ij")
        ii = []
        for i in range(96):
            for j in range(24):
                ii += [i * 24 + j, i * 24 + (j + 1) % 24, ((i + 1) % 96) * 24 + (j + 1) % 24, ((i + 1) % 96) * 24 + j]
        pm, _ = self.mesh("/World/Torus/Plasma", _torus_point(PP, TT, A_PLASMA).reshape(-1, 3), ii, color=(0.85, 0.75, 1.0))
        UsdShade.MaterialBindingAPI.Apply(pm.GetPrim()).Bind(
            self.material("/World/Looks/Plasma", (0.8, 0.7, 1.0), emissive=40.0))
        self.cyl("/World/Torus/Inboard", 1.1, 5.5, "Z", (0, 0, Z0), INBOARD)
        for name, th_ in (("Outlet", 48), ("Inlet", -48)):
            s = UsdGeom.Sphere.Define(self.stage, f"/World/Torus/{name}Manifold")
            s.CreateRadiusAttr(0.45); s.CreateDisplayColorAttr([Gf.Vec3f(*STEEL)]); self._xf(s, _nozzle(th_))

    def _flow_mesh(self, seg, poly, r, path, circ=14, slot=None):
        c, frac = resample(poly)
        pts, idx, circ = sweep(c, r, circ)
        m, pv = self.mesh(path, pts, idx, vertex_colors=True)
        self.meshes.append((seg, pv, np.repeat(frac, circ), slot))
        return m

    def _pipes(self):
        for seg in ("hot_pipe_a", "hot_pipe_b", "cold_pipe_a", "cold_pipe_b"):
            self._flow_mesh(seg, PATHS[seg], PIPE_R, f"/World/Loop/{seg}")

    def _permeator(self, slot):
        seg, z = SLOTS[slot]
        base = f"/World/Permeator_{slot}"
        x0, x1 = PERM_X if slot == "hot" else PERM_X[::-1]
        show = self.slot_prims[slot]
        # tubes (PbLi inside, coloured by local tritium concentration)
        allp, alli, allu, off = [], [], [], 0
        for cy, cz in self.centers:
            c, frac = resample([(x0, cy, z + cz), (x1, cy, z + cz)], step=0.12)
            p, i_, circ = sweep(c, TUBE_R, 8)
            allp.append(p); alli += [k + off for k in i_]; allu.append(np.repeat(frac, circ)); off += len(p)
        m, pv = self.mesh(base + "/Tubes", np.concatenate(allp), alli, vertex_colors=True)
        self.meshes.append((seg, pv, np.concatenate(allu), slot)); show.append(m)
        # vacuum shell: dark back half (inside = vacuum), steel outside skin
        xs = np.linspace(PERM_X[0] - 0.1, PERM_X[1] + 0.1, 30)
        for nm, rr, col in (("ShellIn", VESSEL_R - 0.03, VAC_IN), ("ShellOut", VESSEL_R, (0.62, 0.66, 0.72))):
            th = np.linspace(-np.pi / 2 - 0.25, np.pi / 2 + 0.25, 26)
            X, TH = np.meshgrid(xs, th, indexing="ij")
            pts = np.stack([X, rr * np.cos(TH), z + rr * np.sin(TH)], -1).reshape(-1, 3)
            nt = len(th)
            ii = sum(([i * nt + j, i * nt + j + 1, (i + 1) * nt + j + 1, (i + 1) * nt + j]
                      for i in range(len(xs) - 1) for j in range(nt - 1)), [])
            show.append(self.mesh(f"{base}/{nm}", pts, ii, color=col)[0])
        # rib rings so the cut-away reads as a full cylinder
        for k, x in enumerate(np.linspace(PERM_X[0] - 0.1, PERM_X[1] + 0.1, 6)):
            t = np.linspace(0, 2 * np.pi, 49)
            ring = np.stack([np.full_like(t, x), VESSEL_R * np.cos(t), z + VESSEL_R * np.sin(t)], 1)
            show.append(self.tube_along(f"{base}/Rib{k}", ring, 0.035, STEEL, 6))
        # tube sheets + conical headers (PbLi plena)
        for k, x in enumerate((PERM_X[0] - 0.15, PERM_X[1] + 0.15)):
            show.append(self.cyl(f"{base}/Sheet{k}", VESSEL_R + 0.06, 0.1, "X", (x, 0, z), STEEL))
            cone = UsdGeom.Cone.Define(self.stage, f"{base}/Header{k}")
            cone.CreateRadiusAttr(VESSEL_R * 0.85); cone.CreateHeightAttr(0.55); cone.CreateAxisAttr("X")
            cone.CreateDisplayColorAttr([Gf.Vec3f(*STEEL)])
            self._xf(cone, (x + (-0.33 if k == 0 else 0.33), 0, z), scale=(-1 if k == 0 else 1, 1, 1))
            show.append(cone)
        pz = z - VESSEL_R - 0.15 if slot == "hot" else z + VESSEL_R + 0.15
        show.append(self.cyl(f"{base}/VacPort", 0.22, 0.35, "Z", (VAC_X, 0, pz), STEEL))
        # empty slot = straight pipe + faint outline of where the permeator would go
        ghost = self.ghost_prims[slot]
        ghost.append(self._flow_mesh(seg, PATHS[seg], PIPE_R, f"{base}_empty/Pipe", slot="ghost_" + slot))
        for k, x in enumerate(np.linspace(PERM_X[0], PERM_X[1], 4)):
            t = np.linspace(0, 2 * np.pi, 49)
            ring = np.stack([np.full_like(t, x), VESSEL_R * np.cos(t), z + VESSEL_R * np.sin(t)], 1)
            ghost.append(self.tube_along(f"{base}_empty/Ghost{k}", ring, 0.02, (0.45, 0.47, 0.5), 5))

    def _hx(self):
        self._flow_mesh("hx", PATHS["hx"], HX_R * 0.92, "/World/HX/Core", circ=24)
        h = HX_Z[1] - HX_Z[0]
        for nm, zz in (("CapTop", HX_Z[1]), ("CapBot", HX_Z[0])):
            self.cyl(f"/World/HX/{nm}", HX_R, 0.2, "Z", (HX_X, 0, zz), STEEL)
        for k in range(6):
            self.cyl(f"/World/HX/Band{k}", HX_R * 1.02, 0.12, "Z", (HX_X, 0, HX_Z[0] + 0.4 + k * (h - 0.8) / 5), STEEL)
        for nm, zz, col in (("SecIn", HX_Z[0] + 0.6, (0.3, 0.6, 1.0)), ("SecOut", HX_Z[1] - 0.6, (0.9, 0.5, 0.3))):
            self.tube_along(f"/World/HX/{nm}", [(HX_X + HX_R, 0, zz), (HX_X + 4.0, 0, zz)], 0.18, col, 10)
        self.box("/World/HX/PowerCycle", (1.4, 1.6, h), (HX_X + 4.7, 0, 0.5 * sum(HX_Z)), (0.35, 0.42, 0.5))

    def _vacuum(self):
        self.vac_lines = {}
        for slot, za, zb in (("hot", Z_HOT - VESSEL_R - 0.3, VAC_UNIT_Z + 0.55),
                             ("cold", Z_COLD + VESSEL_R + 0.3, VAC_UNIT_Z - 0.55)):
            self.vac_lines[slot] = self.tube_along(f"/World/Vacuum/Line_{slot}", [(VAC_X, 0, za), (VAC_X, 0, zb)],
                                                   0.12, (0.75, 0.8, 0.9), 10)
        self.box("/World/Vacuum/Pump", (1.6, 1.2, 1.1), (VAC_X, 0, VAC_UNIT_Z), (0.3, 0.3, 0.38))
        self.tube_along("/World/Vacuum/ToStore", [(VAC_X + 0.8, 0, VAC_UNIT_Z), (VAC_X + 2.6, 0, VAC_UNIT_Z)],
                        0.1, (0.75, 0.8, 0.9), 10)
        self.cyl("/World/Vacuum/Store", 0.5, 1.4, "Z", (VAC_X + 3.1, 0, VAC_UNIT_Z), (0.25, 0.45, 0.85))

    # ------------------------------------------------ placement / labels
    def apply_placement(self):
        pl = self.plant.knobs.placement
        if pl == self._placement:
            return
        self._placement = pl
        for slot in ("hot", "cold"):
            here = slot == pl
            for p in self.slot_prims[slot]:
                (UsdGeom.Imageable(p).MakeVisible if here else UsdGeom.Imageable(p).MakeInvisible)()
            for p in self.ghost_prims[slot]:
                (UsdGeom.Imageable(p).MakeInvisible if here else UsdGeom.Imageable(p).MakeVisible)()
            line = UsdGeom.Imageable(self.vac_lines[slot])
            (line.MakeVisible if here else line.MakeInvisible)()
        self.tritium.reset()

    def labels(self, view="overview"):
        pl = self.plant.knobs.placement
        z, zo = (Z_HOT, Z_COLD) if pl == "hot" else (Z_COLD, Z_HOT)
        other = "cold leg, 740 C" if pl == "hot" else "hot leg, 1030 C"
        here = "HOT LEG" if pl == "hot" else "COLD LEG"
        up = 1.0 if pl == "hot" else -1.0
        xin, xout = (PERM_X[0], PERM_X[1]) if pl == "hot" else (PERM_X[1], PERM_X[0])
        if view == "permeator":
            return [
                (f"VACUUM PERMEATOR on {here} (Nb tubes)", (15.0, 0, z + VESSEL_R + 0.55)),
                ("PbLi in: T-rich", (xin, -1.6, z + 1.0)),
                ("PbLi out: T-depleted", (xout, -1.6, z + 1.0)),
                ("PbLi inside N tubes (d, L)", (15.0, -1.4, z + 0.15)),
                ("vacuum outside tubes", (13.4, 0.2, z - up * 1.0)),
                ("T permeates wall -> vacuum", (16.6, -1.4, z - up * 0.75)),
                ("vacuum pump -> T2 (extr.)", (VAC_X + 1.5, 0, VAC_UNIT_Z)),
            ]
        return [
            ("GAMBL: SiC blanket modules (PbLi, Li-6 + n -> T)", (-3.0, 3.0, 8.0)),
            ("SiC structural supports", (1.2, -R0, Z0 + A_OUT + 0.15)),
            ("graded SiC/W first wall", tuple(_torus_point(math.radians(CUT[0]), math.radians(115), A_FW + 0.1) + [-0.4, -1.2, 1.3])),
            ("plasma", (-3.0, -5.2, 2.6)),
            ("HOT LEG 1030 C ->", (10.0, 0, Z_HOT + 0.75)),
            (f"VACUUM PERMEATOR ({here})", (15.0, 0, z + up * (VESSEL_R + 0.7))),
            (f"alternative placement ({other})", (15.0, 0, zo - up * (VESSEL_R + 0.45))),
            ("Heat exchanger", (HX_X, 0, HX_Z[1] + 1.9)),
            ("to power cycle", (HX_X + 4.7, 0, HX_Z[1] + 0.6)),
            ("vacuum pump", (VAC_X - 1.9, 0, VAC_UNIT_Z)),
            ("T2 (extr.)", (VAC_X + 3.1, 0, VAC_UNIT_Z + 1.15)),
            ("<- COLD LEG 740 C", (20.0, 0, Z_COLD - 0.75)),
        ]

    # ------------------------------------------------ per-frame update
    def update_colors(self, flow_phase=0.0):
        p = self.plant
        o = np.argsort(p.theta)
        th, C, T = p.theta[o], p.C[o], p.T[o]
        for seg, pv, u, slot in self.meshes:
            tv = p.seg_lo[seg] + u * p.seg_vol[seg]
            if seg == "blanket":
                # flow inside the blanket is not modelled in this study -> one uniform colour
                # (blanket-average concentration / temperature) on both cut faces
                x = ((p.mean_T("blanket") - 973.0) / 500.0 if self.color_mode == "temperature"
                     else p.mean_C("blanket") / self.C_scale)
                lut = LUT_T if self.color_mode == "temperature" else LUT_C
                col = np.tile(cmap(lut, 0.1 + 0.9 * x if self.color_mode == "temperature" else 0.05 + 0.95 * x),
                              (len(u), 1))
                pv.Set(Vt.Vec3fArray.FromNumpy(col.astype(np.float32)))
                continue
            if self.color_mode == "temperature":
                col = cmap(LUT_T, 0.1 + 0.9 * (np.interp(tv, th, T, period=p.V_loop) - 973.0) / 500.0)
            else:
                col = cmap(LUT_C, 0.05 + 0.95 * np.interp(tv, th, C, period=p.V_loop) / self.C_scale)
            if seg != "blanket":
                col = col * (0.82 + 0.18 * np.cos(2 * np.pi * (tv - flow_phase) / 2.0))[:, None]
            pv.Set(Vt.Vec3fArray.FromNumpy(col.astype(np.float32)))

    def step_tritium(self, dt, rate_nom):
        z = Z_HOT if self.plant.knobs.placement == "hot" else Z_COLD
        self.tritium.step(dt, self.plant, z, self.centers, rate_nom)

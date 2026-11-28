"""GAMBL PbLi loop + vacuum permeator model (pure numpy, no Isaac Sim).

Part 1  -  steady-state permeator equations A.1 - A.11, as used in the
           permeator design study (Humrickhouse & Merrill model + Fuerst et al. property data).
Part 2  -  a dynamic (time-dependent) loop built on top of those equations:
           blanket -> hot leg -> [hot-leg permeator slot] -> HX -> cold leg
           -> [cold-leg permeator slot] -> blanket.
           ONE permeator is installed; `Knobs.placement` selects the slot (design variable 4).
           PbLi is tracked as Lagrangian parcels (each carries tritium
           concentration C and temperature T), so there is no numerical diffusion
           and the parcels double as the moving flow markers in the 3D scene.

The operator (manual) knobs of the dynamic loop are in `Knobs`.
Every number that is NOT from the design study is in `PlantAssumptions`
and is labelled as an assumption.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

# =============================================================================
# Part 1 - A.1 ... A.11 (permeator design-study equations)
# =============================================================================
R_GAS = 8.3145e-3      # kJ/(mol K)
T_WALL = 0.4e-3        # tube wall thickness t [m]            [4]
EPS = 2e-6             # surface roughness epsilon [m]        [3]
Q_NOM = 0.83           # PbLi volumetric flow [m^3/s]          [2]
M_PBLI = 0.176         # molar mass PbLi [kg/mol]
DP_MAX = 1e6           # pressure-drop constraint [Pa]         [3]
ETA_TARGET = 0.80      # [7]
ETA_SOTA = 0.39        # [6]
T_HOT, T_COLD = 1303.15, 1013.15   # GAMBL hot / cold leg [K]  [2]


def eta_fn(tau, zeta):                                   # A.1
    return 1 - np.exp(-tau * zeta / (1 + zeta))


def tau_fn(L, v, d, K_T):                                # A.2
    return 4 * K_T * L / (v * d)


def zeta_fn(K_s, K_L, D_s, d, K_T, t=T_WALL):            # A.3
    return (2 * D_s * K_s) / (K_T * K_L * d * np.log((d + 2 * t) / d))


def K_T_fn(v, D_L, d, nu):                               # A.4  Linton-Sherwood
    return 0.023 * (D_L / d) * ((v * d / nu) ** 0.83) * (nu / D_L) ** (1 / 3)


def rho_fn(T):                                           # A.8
    return 10520 * (1 - 1.13e-4 * T)


def nu_fn(T, rho):                                       # A.7
    return 1.87e-4 * np.exp(11.640 / (R_GAS * T)) / rho


def props_fn(T, bound="Base"):                           # A.5  [5]; Nb upper bound
    R = R_GAS
    D_L = {"UB": 5.73e-8 * np.exp(-13.6 / (R * T)),
           "Base": 8.30e-9 * np.exp(-7.37 / (R * T)),
           "LB": 2.30e-9 * np.exp(-6.60 / (R * T))}[bound]
    K_L_frac = {"UB": 1.08e-6 + 0 * T,
                "Base": 4.29e-6 * np.exp(-12.8 / (R * T)),
                "LB": 2.32e-8 * np.exp(-1.35 / (R * T))}[bound]
    K_L = K_L_frac * rho_fn(T) / M_PBLI
    D_s = 2.03e-7 * np.exp(-13.6 / (R * T))
    K_s = 0.126 * np.exp(35.3 / (R * T))
    return {"D_L": D_L, "K_L": K_L, "D_s": D_s, "K_s": K_s}


def v_fn(N, d, Q=Q_NOM):                                 # A.6
    return 4 * Q / (N * math.pi * d ** 2)


def f_fn(v, d, nu, eps=EPS):                             # A.9  Haaland
    return (-1.8 * np.log10(6.9 * nu / (v * d) + ((eps / d) / 3.7) ** 1.11)) ** -2


def dp_fn(f, L, d, rho, v):                              # A.10 Darcy-Weisbach
    return f * (L / d) * (rho * v ** 2 / 2)


def evaluate(N, d, L, T, bound="Base", Q=Q_NOM):
    """A.1-A.11 chain, vectorised. Returns eta, dp and intermediate quantities, plus the local removal rate k."""
    rho = rho_fn(T)
    nu = nu_fn(T, rho)
    p = props_fn(T, bound)
    vel = v_fn(N, d, Q)
    KT = K_T_fn(vel, p["D_L"], d, nu)
    z = zeta_fn(p["K_s"], p["K_L"], p["D_s"], d, KT)
    ta = tau_fn(L, vel, d, KT)
    et = eta_fn(ta, z)
    fr = f_fn(vel, d, nu)
    dp = dp_fn(fr, L, d, rho, vel)
    return {"eta": et, "dp": dp, "valid": dp <= DP_MAX,                    # A.11
            "Re": vel * d / nu, "Sc": nu / p["D_L"], "v": vel, "zeta": z, "tau": ta,
            "KT": KT, "K_L": p["K_L"],
            # local first-order removal rate inside a tube [1/s]:
            # dC/dt = -k C  with residence L/v gives exactly eta = 1-exp(-tau*zeta/(1+zeta))
            "k": 4 * KT / d * z / (1 + z)}


# =============================================================================
# Part 2 - dynamic loop
# =============================================================================
E_FUS_J = 17.6e6 * 1.602176634e-19     # J per D-T fusion
N_A = 6.02214076e23
M_T = 3.016e-3                          # kg/mol tritium atoms


def cp_fn(T):
    """PbLi specific heat [J/kg/K] (Mas de les Valls et al. 2008 correlation).  ASSUMPTION"""
    return 195.0 - 9.116e-3 * T


@dataclass
class PlantAssumptions:
    """Numbers not in the design study - chosen to be plausible, all adjustable."""
    P_fus_nom: float = 1000e6      # fusion power at 100 % [W]                ASSUMPTION
    TBR: float = 1.10              # tritium breeding ratio                    ASSUMPTION
    V_blanket: float = 120.0       # PbLi volume in the blanket [m^3]          ASSUMPTION
    D_pipe: float = 0.50           # loop pipe inner diameter [m]              ASSUMPTION
    # pipe lengths [m] (schematic plant layout)                               ASSUMPTION
    L_hot_a: float = 30.0          # blanket -> hot permeator
    L_hot_b: float = 15.0          # hot permeator -> HX
    L_cold_a: float = 15.0         # HX -> cold permeator
    L_cold_b: float = 30.0         # cold permeator -> blanket
    V_hx: float = 12.0             # PbLi in heat exchanger [m^3]              ASSUMPTION
    hx_ntu: float = 6.0            # HX relaxation: T_out-T_set = e^-ntu (..)  ASSUMPTION
    n_parcels: int = 1500


@dataclass
class Design:
    """Permeator geometry (design variables). Both slots share one geometry."""
    N: float = 14000
    d: float = 4.7e-3
    L: float = 5.0
    bound: str = "Base"            # PbLi property bound for D_L, K_L


@dataclass
class Knobs:
    """Manual operator controls of the running plant."""
    flow_frac: float = 1.0         # Q / 0.83 m^3/s   (PbLi flow rate)
    fusion_frac: float = 1.0       # P_fus / P_fus_nom  (scales tritium AND heat source)
    placement: str = "hot"         # "hot" (1030 C) or "cold" (740 C) leg
    modules: float = 1.0           # fraction of permeator tubes in service (N_eff = modules*N)
    T_cold_set: float = T_COLD     # HX outlet setpoint [K]


SEGMENTS = ["blanket", "hot_pipe_a", "hot_perm", "hot_pipe_b", "hx",
            "cold_pipe_a", "cold_perm", "cold_pipe_b"]


class Plant:
    def __init__(self, design: Design | None = None, knobs: Knobs | None = None,
                 asm: PlantAssumptions | None = None):
        self.design = design or Design()
        self.knobs = knobs or Knobs()
        self.asm = asm or PlantAssumptions()
        a = self.asm
        Tm = 0.5 * (T_HOT + T_COLD)
        # calibrate PbLi heat load so that nominal flow gives exactly 740 -> 1030 C
        self.P_th_nom = rho_fn(Tm) * cp_fn(Tm) * Q_NOM * (T_HOT - T_COLD)
        self.G_nom = a.TBR * a.P_fus_nom / E_FUS_J / N_A          # mol T / s
        self.time = 0.0
        self.extracted = {"hot_perm": 0.0, "cold_perm": 0.0}      # mol, cumulative
        self.rate = {"hot_perm": 0.0, "cold_perm": 0.0}           # mol/s, last step
        self.build_segments()
        n = a.n_parcels
        self.theta = (np.arange(n) + 0.5) * self.V_loop / n       # volume coordinate [m^3]
        self.C = np.zeros(n)                                       # mol T / m^3
        self.T = np.full(n, T_COLD)
        self._init_temperature()
        self.perm = {}
        self.history = {k: [] for k in ("t", "C_out", "C_in", "inv_g", "gen_gpd",
                                        "ext_gpd", "T_hot", "eta_hot", "eta_cold")}

    # ---------------------------------------------------------------- layout
    def build_segments(self):
        a, dsn = self.asm, self.design
        A_pipe = math.pi * a.D_pipe ** 2 / 4
        V_perm = dsn.N * math.pi * dsn.d ** 2 / 4 * dsn.L
        vols = {"blanket": a.V_blanket, "hot_pipe_a": A_pipe * a.L_hot_a, "hot_perm": V_perm,
                "hot_pipe_b": A_pipe * a.L_hot_b, "hx": a.V_hx, "cold_pipe_a": A_pipe * a.L_cold_a,
                "cold_perm": V_perm, "cold_pipe_b": A_pipe * a.L_cold_b}
        old = getattr(self, "V_loop", None)
        self.seg_vol = vols
        edges = np.cumsum([0.0] + [vols[s] for s in SEGMENTS])
        self.seg_lo = dict(zip(SEGMENTS, edges[:-1]))
        self.seg_hi = dict(zip(SEGMENTS, edges[1:]))
        self.V_loop = edges[-1]
        if old is not None and hasattr(self, "theta"):           # geometry changed
            self.theta *= self.V_loop / old

    def set_design(self, design: Design):
        self.design = design
        self.build_segments()

    def segment_of(self, theta):
        """index into SEGMENTS and fraction along that segment, vectorised"""
        edges = np.array([self.seg_lo[s] for s in SEGMENTS] + [self.V_loop])
        i = np.clip(np.searchsorted(edges, theta, side="right") - 1, 0, len(SEGMENTS) - 1)
        frac = (theta - edges[i]) / (edges[i + 1] - edges[i])
        return i, frac

    def _init_temperature(self):
        i, frac = self.segment_of(self.theta)
        s = np.array(SEGMENTS)[i]
        T = np.full_like(self.theta, T_COLD)
        T[s == "blanket"] = T_COLD + frac[s == "blanket"] * (T_HOT - T_COLD)
        hot = np.isin(s, ["hot_pipe_a", "hot_perm", "hot_pipe_b"])
        T[hot] = T_HOT
        hx = s == "hx"
        T[hx] = T_HOT - frac[hx] * (T_HOT - T_COLD)
        self.T = T

    # ---------------------------------------------------------------- derived
    @property
    def Q(self):
        return Q_NOM * max(self.knobs.flow_frac, 1e-3)

    @property
    def G(self):
        return self.G_nom * self.knobs.fusion_frac

    @property
    def P_th(self):
        return self.P_th_nom * self.knobs.fusion_frac

    def mean_T(self, seg):
        m = (self.theta >= self.seg_lo[seg]) & (self.theta < self.seg_hi[seg])
        return float(self.T[m].mean()) if m.any() else float(self.T.mean())

    def mean_C(self, seg):
        m = (self.theta >= self.seg_lo[seg]) & (self.theta < self.seg_hi[seg])
        return float(self.C[m].mean()) if m.any() else 0.0

    def permeator_state(self, seg):
        """A.1-A.11 at the current operating condition of one permeator slot."""
        kn, dsn = self.knobs, self.design
        on = kn.placement == ("hot" if seg == "hot_perm" else "cold")
        mods = kn.modules
        T = self.mean_T(seg)
        N_eff = max(dsn.N * mods, 1.0)
        r = evaluate(N_eff, dsn.d, dsn.L, T, dsn.bound, self.Q)
        r = {k: float(v) for k, v in r.items()}
        r.update(T=T, on=bool(on and mods > 0), N_eff=N_eff,
                 pump_W=r["dp"] * self.Q if on else 0.0)
        if not r["on"]:
            r["k"] = 0.0
        return r

    # ---------------------------------------------------------------- dynamics
    def _exposure(self, a0, a1, seg):
        """time each parcel spends in `seg` while it moves from a0 to a1 (volume coords)"""
        lo, hi, V = self.seg_lo[seg], self.seg_hi[seg], self.V_loop
        ov = np.zeros_like(a0)
        for shift in (0.0, V, -V):
            ov += np.clip(np.minimum(a1, hi + shift) - np.maximum(a0, lo + shift), 0, None)
        return ov / self.Q

    def step(self, dt):
        """advance the plant by dt seconds of plant time"""
        a = self.asm
        Q = self.Q
        self.perm = {s: self.permeator_state(s) for s in ("hot_perm", "cold_perm")}
        a0 = self.theta
        a1 = a0 + Q * dt
        Tm = self.T
        heat = self.P_th / a.V_blanket / (rho_fn(Tm) * cp_fn(Tm))          # K/s in blanket
        g = self.G / a.V_blanket                                             # mol/m^3/s
        for seg in SEGMENTS:
            te = self._exposure(a0, a1, seg)
            if not te.any():
                continue
            if seg == "blanket":
                self.C += g * te
                self.T += heat * te
            elif seg in ("hot_perm", "cold_perm"):
                k = self.perm[seg]["k"]
                if k > 0:
                    removed = self.C * (1 - np.exp(-k * te))
                    self.C -= removed
                    mol = removed.sum() * self.V_loop / len(self.C)
                    self.extracted[seg] += mol
                    self.rate[seg] = mol / dt
                else:
                    self.rate[seg] = 0.0
            elif seg == "hx":
                k_hx = a.hx_ntu * Q / a.V_hx
                self.T = np.where(te > 0, self.knobs.T_cold_set +
                                  (self.T - self.knobs.T_cold_set) * np.exp(-k_hx * te), self.T)
        self.theta = np.mod(a1, self.V_loop)
        self.time += dt
        self._log()

    # ---------------------------------------------------------------- outputs
    def inventory_g(self):
        return float(self.C.sum() * self.V_loop / len(self.C) * M_T * 1e3)

    def summary(self):
        hp, cp = self.perm.get("hot_perm"), self.perm.get("cold_perm")
        if hp is None:
            self.perm = {s: self.permeator_state(s) for s in ("hot_perm", "cold_perm")}
            hp, cp = self.perm["hot_perm"], self.perm["cold_perm"]
        eta_h = hp["eta"] if hp["on"] else 0.0
        eta_c = cp["eta"] if cp["on"] else 0.0
        eta_tot = 1 - (1 - eta_h) * (1 - eta_c)
        C_out = self.mean_C("hot_pipe_a")
        K_L = props_fn(self.mean_T("hot_pipe_a"), self.design.bound)["K_L"]
        day = 86400 * M_T * 1e3
        return {
            "t": self.time, "Q": self.Q, "P_th_MW": self.P_th / 1e6,
            "T_hot": self.mean_T("hot_pipe_a"), "T_cold": self.mean_T("cold_pipe_a"),
            "eta_hot": eta_h, "eta_cold": eta_c, "eta_tot": eta_tot,
            "dp_hot": hp["dp"] if hp["on"] else 0.0, "dp_cold": cp["dp"] if cp["on"] else 0.0,
            "pump_MW": (hp["pump_W"] + cp["pump_W"]) / 1e6,
            "C_out": C_out, "C_in": self.mean_C("cold_pipe_b"),
            "pT2_Pa": (C_out / K_L) ** 2,                      # Sieverts' law
            "inv_g": self.inventory_g(),
            "gen_gpd": self.G * day,
            "ext_gpd": (self.rate["hot_perm"] + self.rate["cold_perm"]) * day,
            "ext_hot_gpd": self.rate["hot_perm"] * day, "ext_cold_gpd": self.rate["cold_perm"] * day,
            "stored_g": (self.extracted["hot_perm"] + self.extracted["cold_perm"]) * M_T * 1e3,
            "hot": hp, "cold": cp,
            # analytic steady state for the current knobs
            "C_out_ss": self.G / (self.Q * eta_tot) if eta_tot > 0 else float("inf"),
            "loop_time_s": self.V_loop / self.Q,
        }

    def _log(self, every=1.0):
        h = self.history
        if h["t"] and self.time - h["t"][-1] < every:
            return
        s = self.summary()
        for k in h:
            h[k].append(s[k] if k != "t" else self.time)
        if len(h["t"]) > 4000:
            for k in h:
                del h[k][0]

    def reset_tritium(self):
        self.C[:] = 0.0
        self.extracted = {"hot_perm": 0.0, "cold_perm": 0.0}
        self.time = 0.0
        for k in self.history:
            self.history[k].clear()

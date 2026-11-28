"""Model checks: permeator equations vs reference design-study numbers, and dynamic loop vs analytic steady state."""
import sys, time
import numpy as np
from plant_model import *

ok = True
def check(name, val, ref, tol):
    global ok
    good = abs(val - ref) <= tol
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] {name}: {val:.4f} (ref {ref}, tol {tol})")

r = evaluate(1e4, 5.4e-3, 5.0, T_HOT)
check("reference hand calc eta (N=1e4,d=5.4mm,L=5,hot)", float(r["eta"]), 0.7448, 5e-4)
op = evaluate(14000, 4.7e-3, 5.0, T_HOT)
print(f"operating point: eta={float(op['eta']):.4f} dp={float(op['dp'])/1e6:.3f} MPa "
      f"Re={float(op['Re']):.3g} zeta={float(op['zeta']):.2f} pump={float(op['dp'])*Q_NOM/1e6:.3f} MW")
check("design point meets eta>=0.80", float(op["eta"]) >= 0.80, True, 0)
check("design point meets dp<=1 MPa", float(op["dp"]) <= 1e6, True, 0)
check("design point pumping power ~0.82 MW", float(op["dp"]) * Q_NOM / 1e6, 0.82, 0.03)

# dynamic loop
p = Plant()
s = p.summary()
print(f"loop volume {p.V_loop:.1f} m3, loop time {s['loop_time_s']:.0f} s, P_th {p.P_th_nom/1e6:.0f} MW, "
      f"G = {p.G_nom*86400*M_T*1e3:.1f} g/day")
t0 = time.time()
dt = 0.5
for _ in range(int(3000 / dt)):
    p.step(dt)
s = p.summary()
print(f"sim 3000 s in {time.time()-t0:.2f} s wall")
check("hot-leg T at nominal flow [K]", s["T_hot"], T_HOT, 1.0)
check("cold-leg T [K]", s["T_cold"], T_COLD, 1.0)
check("dynamic eta_hot vs steady model", s["eta_hot"], float(op["eta"]), 2e-3)
check("C_out dynamic / analytic G/(Q eta)", s["C_out"] / s["C_out_ss"], 1.0, 0.02)
check("extraction rate / generation", s["ext_gpd"] / s["gen_gpd"], 1.0, 0.02)
print(f"steady: C_out={s['C_out']:.3e} mol/m3  pT2={s['pT2_Pa']:.3g} Pa  inventory={s['inv_g']:.1f} g")

# pump turned down to 70 %: hot leg should heat up by ~1/0.7
p.knobs.flow_frac = 0.7
for _ in range(int(3000 / dt)):
    p.step(dt)
s2 = p.summary()
pred = T_COLD + (T_HOT - T_COLD) / 0.7
print(f"flow 70%: T_hot={s2['T_hot']-273.15:.0f} C (pred ~{pred-273.15:.0f} C), eta_hot={s2['eta_hot']:.3f}, "
      f"dp={s2['dp_hot']/1e6:.2f} MPa, C_out={s2['C_out']:.3e}, inventory={s2['inv_g']:.1f} g")
check("flow 70%: C_out dynamic / analytic", s2["C_out"] / s2["C_out_ss"], 1.0, 0.02)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)

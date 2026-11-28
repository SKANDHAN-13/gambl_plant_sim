"""GAMBL tritium-extraction loop - Isaac Sim visualisation.

    ./run.sh                                          # interactive GUI
    ./run.sh --headless --screenshot out/a.png --view permeator --placement hot
    ./run.sh --headless --gif out/plant.gif --gif-seconds 12
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--screenshot", default=None)
ap.add_argument("--view", choices=["overview", "permeator", "blanket"], default="overview")
ap.add_argument("--placement", choices=["hot", "cold"], default="hot")
ap.add_argument("--gif", default=None, help="record a scripted GIF (overview -> fly-in -> permeator) and exit")
ap.add_argument("--gif-seconds", type=float, default=12.0)
ap.add_argument("--warm", type=float, default=2500.0, help="plant seconds pre-run before showing")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

import omni.usd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay  # noqa: E402
from plant_model import Knobs, Plant, PlantAssumptions  # noqa: E402
from scene import LUT_C, PERM_X, Z_COLD, Z_HOT, PlantScene, path_lengths  # noqa: E402

CAM = "/OmniverseKit_Persp"


def camera_pose(view, placement):
    if view == "permeator":
        z = Z_HOT if placement == "hot" else Z_COLD
        cx = 0.5 * sum(PERM_X)
        return (cx - 3.5, -11.5, z + 1.6), (cx + 0.4, 0.0, z - 0.5)
    if view == "blanket":
        return (3.0, -17.0, 8.5), (0.5, -2.0, 3.0)
    return (9.0, -36.0, 17.0), (9.0, 0.0, 3.0)


plant = Plant(knobs=Knobs(placement=args.placement), asm=PlantAssumptions(**path_lengths()))
for _ in range(int(args.warm / 0.5)):
    plant.step(0.5)
s0 = plant.summary()
rate_nom = plant.G_nom / 1.0          # extraction rate at steady state = generation

stage = omni.usd.get_context().get_stage()
scene = PlantScene(stage, plant)
scene.C_scale = 1.1 * s0["C_out_ss"]
scene.update_colors()

from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
eye, tgt = camera_pose(args.view, args.placement)
set_camera_view(eye=list(eye), target=list(tgt), camera_prim_path=CAM)



def hud_for(s, t_show=None):
    st = s["hot"] if plant.knobs.placement == "hot" else s["cold"]
    ok = st["eta"] >= 0.8 and st["dp"] <= 1e6
    return [(f"placement: {plant.knobs.placement} leg  T = {st['T']-273.15:.0f} C   N = {plant.design.N:,.0f}  "
             f"d = {plant.design.d*1e3:.1f} mm  L = {plant.design.L:.1f} m   Q = {s['Q']:.2f} m3/s", (255, 255, 255, 255)),
            (f"eta = {st['eta']*100:.1f} %   dp = {st['dp']/1e6:.2f} MPa   pump {s['pump_MW']:.2f} MW   "
             f"{'meets eta>=80% & dp<=1 MPa' if ok else 'FAILS eta>=80% / dp<=1 MPa'}",
             (120, 255, 140, 255) if ok else (255, 110, 110, 255)),
            (f"t = {s['t'] if t_show is None else t_show:.1f} s", (190, 220, 255, 255))]


TITLE = "GAMBL PbLi loop - vacuum-permeator tritium extraction"
CBAR = (LUT_C, "0", f"{scene.C_scale*1e3:.2f} mmol/m3", "tritium in PbLi")


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def record_gif(path, seconds, fps=12):
    """0-33 %: overview, 33-58 %: camera flies in, 58-100 %: permeator close-up"""
    from recorder import GifRecorder
    import numpy as np
    rec = GifRecorder(fps=fps)
    rec.start()
    e0, t0 = map(np.array, camera_pose("overview", plant.knobs.placement))
    e1, t1 = map(np.array, camera_pose("permeator", plant.knobs.placement))
    n = int(seconds * fps)
    dt = 1.0 / fps
    for _ in range(30):                      # let particles fill the shell first
        plant.step(dt); scene.step_tritium(dt, rate_nom)
    t_start = plant.time                     # clock shown in the GIF starts at 0 s
    for i in range(n):
        f = i / max(n - 1, 1)
        a = smooth((f - 0.33) / 0.25)
        eye, tgt = e0 + (e1 - e0) * a, t0 + (t1 - t0) * a
        set_camera_view(eye=eye.tolist(), target=tgt.tolist(), camera_prim_path=CAM)
        plant.step(dt)                        # real-time plant (flow speed is true)
        scene.update_colors(flow_phase=plant.Q * plant.time)
        scene.step_tritium(dt, rate_nom)
        app.update(); app.update()
        view = "overview" if a < 0.02 else ("permeator" if a > 0.98 else None)
        labels_px = overlay.project_labels(stage, CAM, scene.labels(view), 1600, 900) if view else []
        rec.capture(labels_px, (1600, 900), hud_lines=hud_for(plant.summary(), plant.time - t_start), title=TITLE, colorbar=CBAR)
        app.update()
    for _ in range(20):
        app.update()
    k = rec.stop(path, keep_raw=os.environ.get('GAMBL_KEEP_RAW'))
    print(f"[app] gif saved {path}: {k} frames, {k/fps:.1f} s, {os.path.getsize(path)/1e6:.1f} MB", flush=True)


if args.gif:
    record_gif(os.path.abspath(args.gif), args.gif_seconds)
    app.close()
    sys.exit(0)

frames = 0
while app.is_running():
    dt = 1 / 60
    plant.step(dt * 4)
    scene.update_colors(flow_phase=plant.Q * plant.time)
    scene.step_tritium(dt, rate_nom)
    app.update()
    frames += 1
    if args.screenshot and frames == 240:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        raw = os.path.abspath(args.screenshot).replace(".png", "_raw.png")
        capture_viewport_to_file(get_active_viewport(), raw)
    if args.screenshot and frames == 300:
        from PIL import Image
        img = Image.open(raw).convert("RGB")
        s = plant.summary()
        st = s["hot"] if args.placement == "hot" else s["cold"]
        ok = st["eta"] >= 0.8 and st["dp"] <= 1e6
        hud = hud_for(s)
        overlay.annotate(img, stage, CAM, scene.labels('permeator' if args.view == 'permeator' else 'overview'), hud_lines=hud,
                         title="GAMBL PbLi loop - vacuum-permeator tritium extraction",
                         colorbar=(LUT_C, "0", f"{scene.C_scale*1e3:.2f} mmol/m3", "tritium in PbLi"))
        img.save(os.path.abspath(args.screenshot))
        print("[app] saved", args.screenshot, flush=True)
        break
app.close()

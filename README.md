# GAMBL PbLi loop – vacuum-permeator tritium extraction (Isaac Sim)

Interactive 3D visualisation of tritium extraction from the lead-lithium (PbLi) breeder loop of
the GAMBL fusion blanket using a niobium **vacuum permeator**, built on NVIDIA Isaac Sim.

![plant animation](out/gambl_plant.gif)

The scene shows the whole loop:

```
GAMBL blanket (torus) --hot leg 1030 C--> [hot-leg permeator slot] --> heat exchanger --> power cycle
      ^                                                                      |
      +---------------- cold leg 740 C <-- [cold-leg permeator slot] <-------+
                         vacuum pump --> T2 (extr.)
```

* PbLi (pipes, permeator tubes, blanket cut faces) is coloured by **tritium concentration**
  (yellow = tritium-rich, purple = depleted); colour bands move at the true PbLi velocity.
* Inside the permeator, tritium (blue) permeates the tube walls into the vacuum shell and is pumped
  to the extracted-T2 tank. Emission rate follows the model's extraction rate.
* One permeator is installed; its placement (hot or cold leg) is a design variable, the empty slot
  is shown as a ghost outline.
* Blanket materials follow the GAMBL concept [1]: SiC blanket modules (orange-brown), graded SiC/W
  first wall (yellow), SiC structural supports (white).

| Overview | Permeator close-up | Blanket |
|---|---|---|
| ![](out/step2_overview.png) | ![](out/step2_permeator.png) | ![](out/step2_blanket.png) |

## System prerequisites

| | Tested with | Notes |
|---|---|---|
| OS | Ubuntu 22.04 LTS (x86_64) | Isaac Sim 4.5 supports Ubuntu 22.04 / 20.04 and Windows 10/11 |
| GPU | NVIDIA GeForce RTX 4070 Laptop, 8 GB VRAM | RTX-class GPU required (ray-traced renderer); 8 GB is enough for this scene |
| NVIDIA driver | 580.x | Isaac Sim 4.5 needs ≥ 535.129 on Linux |
| Python | 3.10 | required by the Isaac Sim 4.5 pip wheels |
| Isaac Sim | 4.5.0 (pip install) | `isaacsim[all,extscache]==4.5.0` |
| Python packages | numpy 1.26, matplotlib 3.10, Pillow 11 | see `requirements.txt` |
| Disk / RAM | ~20 GB for Isaac Sim, 16 GB+ RAM recommended | first launch downloads/caches extensions |

The physics model (`plant_model.py`, `validate.py`) needs only Python 3 + numpy and runs without a GPU.

## Install

```bash
python3.10 -m venv ~/isaac_venv
source ~/isaac_venv/bin/activate
pip install --upgrade pip
pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com
pip install -r requirements.txt
```

`run.sh` uses `~/marl_isaac_venv/bin/python` by default; point it to your environment with
`ISAAC_PYTHON`:

```bash
export ISAAC_PYTHON=~/isaac_venv/bin/python
```

The first start accepts the Omniverse EULA automatically (`OMNI_KIT_ACCEPT_EULA=YES` in `run.sh`)
and can take a few minutes while shaders are compiled.

## Usage

```bash
python3 validate.py                                               # check the physics model (no GPU)
./run.sh                                                          # open the Isaac Sim GUI
./run.sh --headless --screenshot out/x.png --view permeator       # one labelled image
                                                                  #   views: overview | permeator | blanket
./run.sh --headless --gif out/gambl_plant.gif --gif-seconds 12    # scripted GIF: overview -> fly-in -> close-up
# add --placement cold to put the permeator on the cold leg
```

## Files

| File | Role |
|---|---|
| `plant_model.py` | All physics (numpy only). Part 1: permeator equations A.1–A.11 (`evaluate()` → η, Δp, τ, ζ, Re, K_T). Part 2: time-dependent loop `Plant` with Lagrangian PbLi parcels carrying tritium concentration and temperature; `Design` (N, d, L, property bound), `Knobs` (flow Q, fusion power, placement, tubes in service, HX outlet T), `PlantAssumptions` |
| `validate.py` | Checks the model against reference design numbers and the analytic steady state |
| `scene.py` | USD scene: torus/blanket, pipes, permeator slots, HX, vacuum system, tritium particles, per-frame colouring, labels |
| `overlay.py` | Projects 3D labels to the image and draws labels / info panel / colour bar on captured frames |
| `recorder.py` | Viewport → GIF recorder (single global palette, so the background does not flicker) |
| `app.py` | Isaac Sim entry point: camera presets, info panel, screenshot and GIF modes |
| `run.sh` | Launcher |

## Model

**Permeator (steady state, per pass)** – Humrickhouse & Merrill analytical model [2] with
hydrogen-isotope transport properties from Fuerst et al. [3] (Nb tubes, upper bound for the metal,
selectable bound for PbLi):

| | |
|---|---|
| A.1 extraction efficiency | η = 1 − exp(−τζ/(1+ζ)) |
| A.2 time-constant ratio | τ = 4 K_T L / (v d) |
| A.3 transport regime | ζ = 2 D_s K_s / (K_T K_L d ln((d+2t)/d)) |
| A.4 Linton–Sherwood | K_T = 0.023 (D_L/d) Re^0.83 Sc^1/3 |
| A.5 property database | D_L, K_L (PbLi), D_s, K_s (Nb) vs T |
| A.6 tube velocity | v = 4Q / (N π d²) |
| A.7 / A.8 PbLi viscosity, density | ν(T), ρ(T) |
| A.9 Haaland friction factor | f |
| A.10 Darcy–Weisbach | Δp = f (L/d) ρ v²/2 |
| A.11 constraint | Δp ≤ 1 MPa |

Design point: N = 14,000 tubes, d = 4.7 mm, L = 5 m, hot leg (1030 °C) →
η = 80.5 %, Δp = 0.99 MPa, pumping power 0.82 MW at Q = 0.83 m³/s.

**Loop dynamics** – inside a tube, the local removal rate k = (4K_T/d)·ζ/(1+ζ) reproduces the
per-pass η exactly. The blanket adds tritium (G = TBR · P_fus / 17.6 MeV) and heat; the heat load is
calibrated so that nominal flow gives 740 → 1030 °C, so lowering Q heats the hot leg. The HX returns
PbLi to its outlet setpoint. The flow inside the blanket is not modelled; the blanket cut faces
show the blanket-average concentration.

**Assumptions** (not part of the permeator model; all in `PlantAssumptions`): fusion power 1 GW,
TBR 1.1, 120 m³ PbLi in the blanket, 0.5 m loop pipes, HX volume 12 m³, PbLi c_p correlation.
Surface recombination is not modelled (η is an upper bound); PbLi property fits are extrapolated to
GAMBL temperatures. The permeator's radial size is exaggerated in the 3D view; tube length is to scale.

## References

1. Tillack MS, Bringuier SA, Holmes I, Holland L, Santos-Novais F, Maldonado GI. GAMBL – A dual-cooled
   fusion blanket using SiC-based structures. *Fusion Eng. Des.* 180 (2022) 113155.
   doi:10.1016/j.fusengdes.2022.113155
2. Humrickhouse PW, Merrill BJ. Vacuum permeator analysis for extraction of tritium from DCLL
   blankets. *Fusion Sci. Technol.* 68 (2015) 295–302. doi:10.13182/FST14-941
3. Fuerst TF, Eklund MD, Leland JA, Riet AA, Taylor CN. Parametric study of the vacuum permeator for
   the Tritium Extraction eXperiment. *Fusion Sci. Technol.* 79 (2023) 1224–1234.
   doi:10.1080/15361055.2023.2196237

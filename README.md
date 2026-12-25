# Vibration fatigue design of an engine-mounted L-bracket (CalculiX FEA)

Static, modal, random-vibration and fatigue analysis of a parametric steel L-bracket that carries a
2 kg component, followed by a 400-design study to find the lightest bracket that meets stiffness and
fatigue requirements. Everything is scripted in Python and runs with open-source tools:
[gmsh](https://gmsh.info) (OpenCASCADE geometry and quadratic tet meshing) and
[CalculiX](http://www.calculix.de) 2.23 (an Abaqus-style solver; the input decks use `*STATIC`,
`*FREQUENCY`, `*STEADY STATE DYNAMICS`, `*RIGID BODY`, `*MASS`).

The selected design is then released as a parametric CAD model with an assembly, ASME Y14.5
drawings, a CAD -> FEA round trip, a tolerance study and bolted-joint checks (FreeCAD, scripted in
Python; see [CAD design package](#cad-design-package-freecad)).

A probabilistic check of the released design (input scatter -> failure probability, Sobol
sensitivity) is in [Fatigue reliability](#fatigue-reliability-of-the-released-design).

The dataset produced by the design study is also used to train a graph neural network surrogate
in the companion repository [`gnn-fea-surrogate`](https://github.com/RonHooo/gnn-fea-surrogate).

![baseline](results/designs/baseline/static_von_mises.png)

## Problem

| | |
|---|---|
| Geometry | L-bracket, 100 x 70 mm base, 100 mm upright, two M8 bolt holes, M10 mounting hole |
| Design variables | base thickness `t_b` 4-12 mm, upright thickness `t_w` 4-10 mm, inner fillet `r_f` 2-10 mm, two optional gussets (leg `L_g` 20-45 mm, thickness `t_g` 3-8 mm), optional lightening hole `d_h` 8-20 mm |
| Material | AISI 1020 hot-rolled steel, E = 207 GPa, S_y = 210 MPa, S_ut = 380 MPa |
| Component | 2 kg point mass, 30 mm in front of the upright, rigidly tied to the mounting hole |
| Supports | bolt hole surfaces fixed |
| Static load | 5 g fore-aft + 5 g lateral + 10 g vertical on bracket and component |
| Random vibration | base excitation, flat 0.02 g²/Hz from 20 to 1000 Hz (4.4 g RMS), each axis separately, 2 % modal damping |
| Requirements | peak von Mises <= S_y / 1.5 = 140 MPa; f1 >= 100 Hz; fatigue life >= 1000 h (worst axis) |

These loads and requirements are assumptions for a representative engine-mounted bracket, not a
real product specification. Fatigue life scales with the input PSD level to the power -m/2 = -3.8,
so the absolute hours matter less than the comparison between designs.

## Method

1. **Geometry and mesh** (`bracketfea/geometry.py`): parametric solid built with OpenCASCADE booleans;
   the gusset attachment edges get 2 mm fillets so there are no re-entrant sharp edges. Quadratic
   tetrahedra (C3D10), refined at fillets and holes, about two elements through the thinnest plate.
2. **CalculiX deck** (`bracketfea/ccx.py`): static step, then 10 modes (`*FREQUENCY`). The component is a
   `*MASS` element tied to the mounting hole with `*RIGID BODY`.
3. **Random vibration** (`bracketfea/vibration.py`): base-excitation response by modal superposition
   with the participation factors and modal stresses from CalculiX. The stress PSD at every surface
   node is the equivalent von Mises PSD of Preumont and Piéfort (1994).
4. **Fatigue** (`bracketfea/fatigue.py`): S-N curve from the Shigley method (surface and size factors,
   extended below the endurance limit for random loading), Dirlik's rainflow-range distribution and
   Miner's rule. Narrow-band and Steinberg three-band estimates are reported for comparison.
5. **Stress evaluation region**: stresses within 2 bolt diameters of the bolt axes and 1.5 hole
   diameters of the mounting hole are not used. The fixed supports and the rigid coupling are
   idealisations; the peak stress there grows without bound as the mesh is refined (see below).
   The bolted joint itself would be checked separately.

## Verification

| Check | Reference | Result |
|---|---|---|
| Cantilever tip deflection (V1) | Timoshenko beam | -0.6 % |
| Cantilever mid-span bending stress (V1) | beam theory | +0.01 % |
| Cantilever bending frequencies f1, f2, lateral f1 (V1) | Euler-Bernoulli | +0.2 %, -0.9 %, -0.5 % |
| Cantilever + tip mass on a rigid end face (V1) | exact frequency equation | +0.2 % |
| Plate with hole, d/W = 0.2 (V2) | Heywood formula, Kt = 2.519 | Kt = 2.530 (+0.4 %) |
| Modal superposition code vs CalculiX `*STEADY STATE DYNAMICS` (V3) | CalculiX | < 0.001 % of peak |
| 10-mode quasi-static sum vs direct static 1 g (V3) | CalculiX static | 0.2-0.4 % at hot spot |
| Dirlik vs rainflow counting of synthesized signals (V3) | time domain | -3 % (narrow band), +22 % (bimodal), -5 % (bracket hot spot) |
| Base plate bending stress of the bracket (hand calc) | beam theory at x = 40, 50 mm | -0.8 % |

![v2](results/figures/v2_kt_convergence.png)

**Mesh convergence** (`studies/mesh_convergence.py`). On the design-study mesh the static peak stress
and f1 are within 0.5 % and 0.1 % of the finest mesh. The RMS stress at the hot spot is 3-4 % low,
which makes the fatigue life 20-35 % too long because life ~ stress^-7.65. The design study therefore
uses a life margin of 1.5, and the selected design is re-checked on a finer mesh. The peak stress at the
fixed bolt hole does not converge (95 -> 139 MPa), which is the expected support singularity.

![mesh](results/figures/mesh_convergence.png)

## Results

### Design study (400 designs, Latin hypercube)

About 8.5 CPU-hours of CalculiX runs (25k-183k nodes per design). Every design passed the static
check (largest peak 122 MPa vs 140 MPa allowed), so the design is driven by vibration:

| Requirement | Designs that pass |
|---|---|
| static, von Mises <= 140 MPa | 400 / 400 |
| f1 >= 100 Hz | 145 / 400 |
| fatigue life >= 1000 h | 26 / 400 |
| all three | 17 / 400 (16 with the 1.5 life margin) |

![tradeoffs](results/optimization/tradeoffs.png)

* **Base plate thickness controls both stiffness and fatigue.** Spearman correlation with f1 is 0.93
  and with log life 0.66; the upright thickness follows (0.36 and 0.32).
* **Gussets raised f1 but lowered fatigue life.** None of the 272 designs with gussets met the
  fatigue requirement (correlation of gusset size with log life: -0.43). In 154 of them the peak
  static stress sits at the gusset toe on the base plate, which is a stress raiser on a plate that bends.

### Selected design

| | baseline | thinnest plain bracket that passes | lightest feasible DOE design |
|---|---|---|---|
| t_b / t_w / r_f (mm) | 6 / 6 / 5 | 9 / 9 / 5 | 9.9 / 7.1 / 8.6, 9.7 mm lightening hole |
| mass (kg) | 0.632 | 0.932 | **0.884** |
| f1 (Hz) | 57 | 104 | 108 |
| fatigue life, worst axis (h) | 163 | 1,659 | 3,262 (2,894 on a finer mesh with 2.5x the nodes) |
| feasible | no | yes | yes |

The selected design is 5 % lighter than simply thickening both plates. Its fatigue hot spot is at the
ends of the inner fillet under lateral (y) excitation:

![optimum](results/designs/optimum/rms_von_mises_y.png)

### Two follow-up checks

**Gusset detail.** With the rest of the geometry fixed, increasing the fillet radius on the gusset
edges from 2 to 6 mm raised the fatigue life 14x (21.7 -> 312 h) and 20x (2.9 -> 59.5 h) for two
gusseted designs, for +2 % mass. Both stay below 1000 h, because the toe still ends on the bending base
plate. A gusset that is meant to help fatigue would need to run closer to the bolts.

![gusset](results/gusset_detail/gusset_detail.png)

**Size of the excluded bolt zone.** Changing the excluded radius from 1.5 to 3 bolt diameters changes
the static peak of the plain t = 9 bracket from 21.2 to 16.5 MPa, but does not change the fatigue life
of either the selected or the plain design: the fatigue hot spot is at the fillet, away from the bolts.

## CAD design package (FreeCAD)

The lightest feasible design is released as part BRK-001 with an assembly and drawings. Everything in
`cad/` is generated by Python scripts that drive [FreeCAD](https://www.freecad.org) 1.1 (PartDesign,
Assembly, TechDraw) and the FE code above.

![assembly](cad/results/figures/assembly_render.png)

| Step | What it does | Result |
|---|---|---|
| Release dimensions (`cad/released_design.json`) | round the optimizer values to dimensions that are easy to make: t_b 9.902 -> 10, t_w 7.071 -> 7, R 8.598 -> 8 (16 mm end mill), lightening hole 9.738 -> 10 (standard drill) | fine-mesh life 2,894 -> 2,312 h (-20 %), f1 107.6 -> 107.8 Hz; still meets all requirements |
| Parametric part (`cad/build_part.py`) | PartDesign feature tree: fully constrained sketch -> Pad -> ISO 273 clearance Hole features -> Pocket; every dimension driven by a spreadsheet | `cad/out/bracket.FCStd`, `.step`; mass 0.884 kg |
| Same solid as the FE model (`cad/check_geometry.py`) | build 4 designs in FreeCAD and in gmsh, compare volume and bounding box, re-import the STEP | volume difference 2e-15 (relative), i.e. identical |
| CAD -> FEA round trip (`cad/fea_from_step.py`) | mesh the FreeCAD STEP file, find holes and fillet by surface type, run static/modal/random/fatigue | vs. native geometry: f1 +0.001 %, peak static stress -0.4 %, worst-axis life +2.6 % |
| Assembly (`cad/build_assembly.py`) | mounting plate, bracket, 2 kg component envelope, ISO 4017 screws and ISO 7089 washers in separate part files linked into one assembly; pairwise interference check; BOM | no interference except the expected thread engagement; 0.5 mm radial clearance in all clearance holes |
| Drawings (`cad/make_drawings.py`) | TechDraw sheets (ANSI C): part drawing with datums A/B/C, position tolerances at MMC, flatness, perpendicularity, basic dimensions, notes; assembly drawing with balloons and BOM | [`BRK-001_part_drawing.pdf`](cad/out/drawings/BRK-001_part_drawing.pdf), [`ASM-001_assembly_drawing.pdf`](cad/out/drawings/ASM-001_assembly_drawing.pdf) |
| Tolerance study (`cad/tolerance_study.py`) | FEA central differences for t_b, t_w, r_f, d_h; worst case and Monte Carlo (tolerance = 3 sigma); FEA check of the worst-case corners | worst-case f1 103.9 Hz (linear model 103.9); worst-case life 1,583 h (linear 1,617) |
| Bolted joints (`cad/joint_check.py`) | preload from torque (T = K F d), tipping about the contact edges, slip, thread engagement in the aluminium housing | M10: safety factor 40 on separation, 12 on slip; 2 x M8: 12 and 5.1 |

![drawing](cad/results/figures/drawing_BRK-001.png)

**Fine-mesh check of the CAD geometry** (75,799 nodes): f1 = 107.8 Hz (>= 100), peak static
von Mises 16.9 MPa (<= 140), fatigue life 2,312 h in the worst axis (>= 1000).

**Tolerances.** The upright thickness and the fillet radius control the fatigue life; the base and
upright thickness control f1. The fillet radius gets its own tolerance on the drawing (R8 +/-0.5)
because the general radius tolerance (+/-1) would cost up to 25 % of the life. With every dimension at
its worst limit the bracket still meets the requirements, and the linear model is within 0.03 Hz and
about 2 % of life of the FEA at those corners.

![tolerance](cad/results/figures/tolerance_tornado.png)

**Mesh noise in fatigue life.** Two meshes of the same solid (native vs. STEP) give the same f1 to
0.001 % but a 13 % different life for the non-governing x axis, because life ~ stress^-7.65 turns a 2 %
stress difference into 13 %. For t_w and r_f the finite-difference steps change the life by 24-61 %,
well above this noise. For t_b and d_h the change is under 5 %, inside the noise, so those two life
sensitivities are only known to be small.

![exploded](cad/results/figures/assembly_exploded.png)

Limits of the CAD package: threads are cosmetic, parts are placed with placements rather than
assembly constraints, the GD&T frames are drawn as SVG symbols (TechDraw has no feature control frame
object), and the joints are hand calculations, not FE contact models. The fatigue S-N curve uses the
hot-rolled surface factor (k_a = 0.81); the machined part would have k_a = 0.93, so this is conservative.

## Fatigue reliability of the released design

The checks above use one number for every input. Life scales with the PSD level to the power -3.8 and
with stress to the power -7.65, so I asked how likely the released bracket is to miss the 1000 h
requirement when the inputs scatter. The questions and my predictions were committed before any run
([`docs/reliability_predictions.md`](docs/reliability_predictions.md)).

**Input scatter.** All distributions were fixed before running.

| Input | Distribution | Source |
|---|---|---|
| Modal damping | lognormal, median 0.02, COV 0.30 | assumption (no test data) |
| PSD level | lognormal factor, sigma 1.5 dB | assumption: the +/-3 dB control tolerance of MIL-STD-810H Method 514 (below 500 Hz) taken as +/-2 sigma |
| Fatigue strength (S-N curve shifted in stress, same slope) | lognormal factor, COV 0.177 | Shigley stochastic method: fatigue ratio COV 0.138, hot-rolled surface factor COV 0.110 (Table 6-10) |
| Miner sum at failure | lognormal, median 1, COV 0.30 | Wirsching (1984), J. Struct. Eng. 110(10), as quoted in later papers |
| Model error on life (mesh) | lognormal factor, median 0.85, sigma_ln 0.15 | fine-mesh vs design-mesh life in this repo: +0.6 %, -11 %, -20 %, -26 % |
| t_b, t_w, d_h, r_f | normal, drawing tolerance = 3 sigma | same as `cad/tolerance_study.py` |
| Component mass | normal, 2 kg, sigma 0.05 kg | assumption |

The 0.110 and 0.138 values were checked against Shigley's text (the 0.138 comes from the endurance
limit fit S'e = 0.506 S_ut LN(1, 0.138), from Mischke 1987). For the Miner sum I could not read
Wirsching's 1984 paper itself; later papers that cite it give the same lognormal with median 1.0 and
COV 0.30. Most of this scatter is lack of knowledge
(nobody measured the damping), not part-to-part variation, so the result is a probability under these
assumptions and not a predicted failure rate of a batch.

**Method** (`bracketfea/reliability.py`, `studies/reliability_fe.py`, `studies/reliability.py`).

1. Geometry and component mass need a new FE solve: 48 Latin hypercube runs inside nominal +/- 4 sigma,
   plus 12 random held-out runs and the nominal run.
2. Damping needs only a new modal superposition, so every FE run is post-processed at 9 damping
   ratios from 0.005 to 0.08 (and 2 more off the grid for testing).
3. Each run stores the spectral moments m0, m1, m2, m4 of the von Mises PSD at the hot spot for each
   axis. A response surface maps (geometry, mass, ln damping) to the log moments. Dirlik's damage is
   then a closed-form function of the moments and the S-N curve, so PSD level, strength, Miner sum
   and model error cost nothing.
4. Monte Carlo with 10^6 samples, Sobol indices of ln(life) (Saltelli/Jansen estimators), Wilson
   interval for the failure probability.

125 FE runs for five designs took 51 min of wall time, one solve at a time (median 17 s per run; some
runs were slower because the machine was busy). The 12 runs of the direct check took 2.6 min. The
Monte Carlo part takes 35 s.

**Response surface vs FE it has not seen** (`results/reliability/surface_validation.csv`). On the 12
held-out runs (132 life values with the damping grid) the RMS error in life is 4.1 % with a linear
surface, 4.5 % with the two quadratic ones, and the largest error is 9.6 %. I used the linear one. This is
the size of the mesh noise found in the tolerance study, so more terms only fit noise. The failure
probability is 37.9 %, 38.1 % and 38.1 % with the three surfaces.

![surface](results/reliability/surface_validation.png)

### Result for the released design (BRK-001)

| | |
|---|---|
| Deterministic life (design mesh) | 2,298 h, passes |
| Median life with scatter | 1,989 h |
| 5 % to 95 % of life | 51 h to 77,400 h |
| **P(life < 1000 h)** | **37.9 %** (95 % interval 37.8-38.0 %, 10^6 samples) |
| P(f1 < 100 Hz) | 0 of 10^6 samples |

So the deterministic "pass" is weak. The median is only 2 times the requirement, and the scatter of
ln(life) is 2.23, which is a factor of 9 for one standard deviation.

![life](results/reliability/life_distribution.png)

**What drives it** (Sobol total index of ln(life), `results/reliability/sobol.csv`):

| Input | Share of variance |
|---|---|
| fatigue strength (S-N) | 36.4 % |
| PSD level | 35.2 % |
| damping | 25.7 % |
| Miner sum | 1.7 % |
| model error (mesh) | 0.5 % |
| component mass | 0.3 % |
| t_w, r_f, t_b, d_h together | 0.15 % |

First-order and total indices agree to three digits and the first-order indices sum to 1.000, so
there is no interaction to speak of. The machining tolerances do not matter here: with only
tolerances and mass varied, 0 of 200,000 samples fail, which agrees with the tolerance study. The
risk is in the damping, the vibration level and the S-N curve. A damping measurement and fatigue tests
of the material would reduce it; tighter tolerances would not.

![sobol](results/reliability/sensitivity_convergence.png)

**How much the answer depends on my assumptions** (`results/reliability/what_if.csv`, 200,000 samples):

| Case | P(life < 1000 h) |
|---|---|
| base case | 37.9 % |
| S-N scatter only in the endurance limit (curve pivots at 10^3 cycles) | 40.6 % |
| damping COV 0.15 / 0.50 | 36.6 % / 39.7 % |
| PSD sigma 0.75 dB / 3 dB | 36.1 % / 41.6 % |
| strength COV 0.10 | 36.2 % |
| no mesh bias (model median 1.0) | 35.2 % |
| damping median 0.03 instead of 0.02 | 15.7 % |

The width of the distributions hardly matters, because the median is so close to the requirement.
The median matters: 3 % damping instead of 2 % cuts the failure probability by more than half.

**Margin needed** (base case). For P(life < 1000 h) = 10 % the life has to go up 8.7 times (stress
down to 0.75). For 1 % it is 88 times (stress down to 0.56, or a median life of about 175,000 h). In
terms of the environment, the present bracket reaches 1 % at 0.0062 g²/Hz instead of 0.02 g²/Hz.

### Released design vs the next-lightest feasible DOE designs

Same random numbers for all designs. The four DOE designs have 12 training and 3 held-out FE runs
each (linear surface, held-out RMS error 3.9-9.2 % in life).

| Design | Mass (kg) | Deterministic life (h) | f1 (Hz) | P(life < 1000 h) | P(f1 < 100 Hz) | P(either) |
|---|---|---|---|---|---|---|
| BRK-001 (released) | 0.884 | 2,298 | 107.9 | 37.9 % | 0 | 37.9 % |
| DOE-385 | 0.894 | 3,855 | 108.8 | 29.3 % | 0 | 29.3 % |
| DOE-4 | 0.909 | 5,104 | 102.8 | 25.4 % | 2.9 % | 27.4 % |
| DOE-288 | 0.925 | 2,954 | 100.7 | 32.9 % | 30.8 % | 52.8 % |
| DOE-43 | 0.927 | 1,873 | 106.4 | 40.1 % | 0.001 % | 40.1 % |

The ranking changes. The lightest design is fourth of five on fatigue reliability. DOE-385 costs
10 g (1.1 %) more and has 8.5 points less failure probability. DOE-288 passes the deterministic f1
check by 0.7 Hz and misses it in 31 % of the samples, mostly because of the assumed scatter of the
component mass. The differences between designs are much larger than the sampling error (under
0.04 points with paired samples) and than the response-surface error (4 % in life moves the
probability by about 0.7 points). None of the designs is reliable in absolute terms: the best one
still misses 1000 h in one case out of four.

### Checks

| Check | Reference | Result |
|---|---|---|
| Life vs damping exponent, FE at 9 damping ratios | single mode on a flat PSD: m/2 = 3.83 | 3.85 (local slope 3.83-3.88) |
| Fresh FE runs at 12 Monte Carlo samples of all inputs, original code path (numerical Dirlik) | response surface + closed form | RMS 4.5 %, largest 8.3 % in life, over lives from 336 h to 170,000 h; same side of 1000 h in 12 of 12 |
| First-order (lognormal) estimate from the gradient at the median point | Monte Carlo 37.9 % | 37.8 % |
| Closed-form Dirlik from the stored moments | numerical integral in `fatigue.py`, 4,125 FE rows | within 1.8 % |
| Spread of the estimate over 20 seeds at 10^4 samples | binomial standard error 0.49 points | 0.48 points |
| Bootstrap of the 49 training FE runs (200 resamples) | | standard deviation of the probability 0.08 points |

**Predictions vs results.** The failure probability (predicted 35-40 %), the order of the inputs and
the order of the designs by fatigue came out as predicted. Two things did not. I expected the damping
exponent slightly below 3.83 and it is slightly above. And I did not expect the frequency requirement
to matter for the ranking, but it does once the component mass scatters. Details are at the end of
[`docs/reliability_predictions.md`](docs/reliability_predictions.md).

**Limits of this study.** The input distributions are mostly assumptions and the result follows from
them. Life below the endurance limit comes from extending the S-N line, which is conservative and
is also where the hot spot operates (RMS stress about 25 MPa). Young's modulus, the PSD shape, bolt
preload and the support stiffness are not varied. All FE runs use the design-study mesh, and the mesh
error is only represented by the model-error factor.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy matplotlib gmsh pyvista pandas rainflow pytest
# CalculiX: FreeCAD ships ccx (brew install --cask freecad), or set CCX_PATH
PYTHONPATH=. .venv/bin/python -m pytest tests
PYTHONPATH=. .venv/bin/python verification/v1_cantilever.py
PYTHONPATH=. .venv/bin/python verification/v2_plate_hole.py
PYTHONPATH=. .venv/bin/python verification/v3_vibration_fatigue.py
PYTHONPATH=. .venv/bin/python studies/mesh_convergence.py
PYTHONPATH=.:studies .venv/bin/python studies/doe.py --workers 3
PYTHONPATH=. .venv/bin/python studies/hand_calcs.py
PYTHONPATH=. .venv/bin/python studies/plot_verification.py
PYTHONPATH=. .venv/bin/python studies/optimize.py              # DOE analysis, plain reference, fine-mesh check
PYTHONPATH=. .venv/bin/python studies/gusset_detail.py
PYTHONPATH=. .venv/bin/python studies/exclusion_sensitivity.py
PYTHONPATH=. .venv/bin/python studies/design_report.py --name baseline
PYTHONPATH=. .venv/bin/python studies/reliability_fe.py --threads 2   # 125 FE runs, one at a time
PYTHONPATH=. .venv/bin/python studies/reliability.py --direct-check 12
# CAD package (FreeCAD 1.1: cad/fc.sh runs its headless Python, cad/fc_gui.sh the GUI for TechDraw)
cad/fc.sh cad/build_part.py
.venv/bin/python cad/check_geometry.py
.venv/bin/python cad/fea_from_step.py --threads 4
.venv/bin/python cad/tolerance_study.py --threads 4
cad/fc.sh cad/build_assembly.py
.venv/bin/python cad/joint_check.py
cad/fc_gui.sh cad/make_drawings.py
.venv/bin/python cad/render.py
.venv/bin/python cad/plot_tolerance.py
```

The design study (plus 40 OOD designs) took under 3 hours with 4 parallel jobs on a 16 GB M3 MacBook;
more parallel jobs ran out of memory.

## Limitations

* Linear elastic, small deflections; bolted joint and contact are not modelled in the FE model (the
  joints are checked by hand in `cad/joint_check.py`).
* The component is a point mass (no rotary inertia) on a rigid hole.
* Fatigue: no mean-stress correction (the static 1 g stress is small), no weld or surface-finish
  details beyond the Shigley factors, damping assumed (2 %).
* The design study uses a mesh that over-predicts life by 20-35 %; see the margin above.

## License

MIT. See [LICENSE](LICENSE).

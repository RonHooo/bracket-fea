# Fatigue reliability study: questions and predictions

Written before any reliability run (the commit date of this file is the proof). The results and the
comparison with these predictions are added at the bottom after the study.

## Why this study

The README says fatigue life scales with the PSD level to the power -3.8. So the deterministic check
"life >= 1000 h" can flip with a small change in the inputs. The tolerance study in `cad/` only
varies the machined dimensions. Damping, the vibration level and the S-N curve are much less certain
than a +/-0.2 mm thickness, and nothing in the repo propagates them.

## Questions

1. What is the probability that the released bracket (BRK-001: t_b 10, t_w 7, r_f 8, d_h 10 mm)
   has a fatigue life below 1000 h once the input scatter is included?
2. Which inputs drive the scatter of the life?
3. Does life follow the single-mode scaling with damping (life ~ zeta^(m/2) = zeta^3.8)?
4. Can a response surface built on a few tens of FE runs predict life on FE runs it has not seen?
5. Does the order of the lightest feasible DOE designs change when I rank by failure probability
   instead of by mass?
6. How much margin on the median life would a 1 % failure probability need?

## Planned input distributions (fixed before running)

| Input | Distribution | Source |
|---|---|---|
| Modal damping zeta | lognormal, median 0.02, COV 0.30 | assumption (no test data for this joint) |
| PSD level | lognormal factor, median 1, sigma = 1.5 dB | assumption: the +/-3 dB control tolerance of MIL-STD-810H Method 514 below 500 Hz taken as +/-2 sigma |
| Fatigue strength (S-N curve shifted in stress, slope kept) | lognormal factor, median 1, COV 0.177 | Shigley stochastic method: fatigue ratio COV 0.138 and hot-rolled surface factor COV 0.110 (Table 6-10), combined |
| Miner damage sum at failure | lognormal, median 1, COV 0.30 | Wirsching (1984) |
| Model error on life (mesh) | lognormal factor, median 0.85, sigma_ln 0.15 | this repo: fine-mesh life vs design-mesh life is +0.6 %, -11 %, -20 %, -26 % in four checks |
| t_b, t_w, d_h | normal, sigma = 0.2 mm / 3 | drawing tolerance = 3 sigma, as in `cad/tolerance_study.py` |
| r_f | normal, sigma = 0.5 mm / 3 | drawing tolerance R8 +/-0.5 = 3 sigma |
| Component mass | normal, mean 2 kg, sigma 0.05 kg | assumption |

Geometry and mass need a new FE solve. Damping changes only the post-processing of the modal
results. PSD level, strength, Miner sum and model error enter the life in closed form.

## Predictions

Hand estimate with life = L0 * (PSD factor)^-3.83 * (strength factor)^7.65 * zeta^3.83 * ...:

| Input | sigma of ln(life) | share of variance |
|---|---|---|
| fatigue strength | 7.65 x 0.176 = 1.34 | 37 % |
| PSD level | 3.83 x 0.345 = 1.32 | 35 % |
| damping | 3.83 x 0.294 = 1.12 | 25 % |
| Miner sum | 0.29 | 2 % |
| model error | 0.15 | 0.5 % |
| geometry + mass | about 0.1 | < 1 % |
| total | 2.2 | |

1. Median life about 2300 x 0.85 = 1950 h, so beta = ln(1.95) / 2.2 = 0.30 and
   **P(life < 1000 h) is about 35-40 %**. I expect the deterministic "pass" to be much weaker than it looks.
2. Ranking: fatigue strength and PSD level first (about equal), damping third, everything else under 3 %.
   The machining tolerances should be negligible next to these.
3. The fitted exponent of life vs zeta should be a little below 3.83 (I guess 3.3-3.8), because the
   other modes and the change of the cycle rate do not scale with zeta in the same way.
4. Held-out error of the response surface in life: under 10 %. The known mesh noise is about 13 % in
   life, so I do not expect better than a few percent.
5. By mass the released design is the lightest. By failure probability I expect the order to follow
   the deterministic life: DOE design 4 (5104 h) best, then 385, 288, the released design, and 43
   worst. So the lightest design is not the most reliable one, and I expect none of them below 10 %.
6. For a 1 % failure probability, beta = 2.33, so the median life must be exp(2.33 x 2.2) = about
   170 times the requirement. That is about 2 times lower stress (170^(1/7.65)).

---

## Results vs predictions (added after the study)

Numbers are from `results/reliability/` (`summary.json`, `designs.csv`, `sobol.csv`,
`surface_validation.csv`, `direct_check.csv`).

| # | Prediction | Result | |
|---|---|---|---|
| 1 | P(life < 1000 h) about 35-40 %, median about 1950 h, sigma of ln(life) 2.2 | 37.9 % (95 % interval 37.8-38.0 %), median 1,989 h, sigma 2.23 | as predicted |
| 2 | strength 37 %, PSD 35 %, damping 25 %, the rest under 3 % | Sobol total index: 36.4 %, 35.2 %, 25.7 %, Miner 1.7 %, model 0.5 %, mass 0.3 %, dimensions 0.15 % | as predicted |
| 3 | damping exponent a little below 3.83 (3.3-3.8) | 3.85 fitted over 0.005-0.08, local slope 3.83-3.88 | wrong direction |
| 4 | held-out error of the response surface under 10 % in life | released design: RMS 4.1 %, largest 9.6 % (12 runs). DOE designs: RMS 3.9-9.2 %, largest 12.8 % (3 runs each) | holds for the released design; DOE-43 goes above 10 % |
| 5 | order by failure probability: DOE-4, 385, 288, released, 43; none below 10 % | same order for fatigue: 25.4 %, 29.3 %, 32.9 %, 37.9 %, 40.1 % | as predicted, but see below |
| 6 | 1 % needs a median life about 170 times the requirement, about 2 times lower stress | median needed 175,500 h (175 times the requirement). From the present design that is 88 times more life, stress down to 0.56 | as predicted |

What I got wrong or did not foresee:

* **Damping exponent.** I expected the other modes to pull the exponent below m/2. It is slightly
  above. The variance follows 1/zeta closely (fitted exponent of m0: -1.003), so the small extra
  comes from the cycle-counting part of Dirlik's formula changing with bandwidth. I did not check
  this further.
* **Frequency requirement.** I only predicted the fatigue ranking. With the component mass
  scattering (sigma 0.05 kg, an assumption), f1 has a standard deviation of about 1.5 Hz. DOE-288
  (f1 = 100.7 Hz) then misses 100 Hz in 30.8 % of the samples and DOE-4 (102.8 Hz) in 2.9 %. With
  both requirements the order is DOE-4, DOE-385, released, DOE-43, DOE-288.

Changes to the plan while running:

* The four DOE designs got 12 training + 3 held-out FE runs each instead of the 28 + 7 I first put
  in the script. The machine was short of memory because of other jobs, and the released design had
  already shown that geometry explains well under 1 % of the variance. With 13 runs the surface for
  these designs is linear.
* The surface kind for the released design (linear) was picked by the held-out error after seeing
  it. The failure probability with the three kinds is 37.9 %, 38.1 % and 38.1 %, so the choice does
  not change the result.
* The closed-form Dirlik expression got a guard for the narrow-band limit (D1 <= 0), which happened
  for 2 of 10^6 samples at damping near 0.005.
* Input distributions were not changed after the first run.

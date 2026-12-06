# Results: meta-learning for body-mass shift on HalfCheetah (2026-12-06 run)

All numbers come from this repository's code and are saved under `results/`. You don't need to rerun anything.
Old runs are kept for comparison: `results_v1_before_fix/` (first runs) and `results_v2_no_posture_term/` (improved training, original reward).

## Setup
- HalfCheetah-v5, 200-step episodes. Reward = forward speed - 0.1·|action|² - **posture term** 2.0·max(0, (1-cos θ) - (1-cos 0.5)), θ = torso pitch. The term is 0 within ~29° of level and stops the robot "winning" by flipping onto its back.
- Training masses ×[0.5, 2.0]. Test in range ×0.7, 1.3, 1.8. Test out of range (OOD) ×2.5, 3.5. Validation (tuning only) ×1.0, 1.5.
- Policy: MLP 17-64-64-6 (tanh), Gaussian with learned log-std. REINFORCE with the linear feature baseline of Finn et al. (2017), discount 0.99, normalised advantages.
- Every method gets 20,000 training trajectories and 5 seeds (0-4). Outer Adam lr 0.001 and 5 tasks per iteration.
- Test: K = 10 trajectories per adaptation step, SGD step 0.1, 0-3 steps, scored over 10 deterministic episodes. The test is the same for every method.

## Main table (`results/paper/main_table.tex`, `.csv`; per mass in `results/step5_compare/summary_table.txt`)
Return, mean ± std over 5 seeds (each seed averaged over the masses in the group).

| Method | In range, 0 steps | In range, 3 steps | OOD, 0 steps | OOD, 3 steps |
|---|---|---|---|---|
| Scratch | -52 ± 61 | -35 ± 71 | -5 ± 4 | 1 ± 7 |
| Joint training (domain randomization) | 417 ± 55 | 403 ± 59 | 203 ± 31 | 240 ± 26 |
| FOMAML | 418 ± 61 | 406 ± 34 | 218 ± 34 | 246 ± 38 |
| MAML (second order) | 418 ± 65 | 440 ± 45 | 240 ± 26 | 265 ± 38 |
| Reptile (default k=3) | 416 ± 27 | 374 ± 87 | 230 ± 36 | **285 ± 23** |
| Reptile (tuned k=1) | 375 ± 73 | 415 ± 93 | 237 ± 29 | 280 ± 25 |
| Oracle (trained on the test mass) | 569 | | 448 | |

Significance (`results/paper/significance_vs_joint.csv`, Welch t-test against joint training, 5 seeds):
- **In range:** no method differs from joint training (all p > 0.3).
- **OOD after 3 steps:** default Reptile is +46 (p = 0.031) and tuned Reptile is +41 (p = 0.056). MAML is +25 (p = 0.31) and FOMAML is +6 (p = 0.79). These p-values are not corrected for the 16 comparisons made.

## Reptile step-by-step search (`results/step6_reptile_sweep/tuning_table.txt`, `reptile_tuning.png`)
The search starts from α=0.1, k=3, ε=0.5, K=10 and changes one setting per step, keeping the best value each time. Each setting gets 2 seeds and the same budget. The best value is chosen on the validation masses ×1.0 and ×1.5.

| Step | Setting | Values tried (validation return after 3 steps) | Kept |
|---|---|---|---|
| 1 | inner step α | 0.03: 110, **0.1: 452**, 0.3: 405, 0.5: 295, 1.0: 24 | 0.1 |
| 2 | inner steps k | **1: 526**, 3: 452, 5: 463 | 1 |
| 3 | outer step ε | 0.25: 190, **0.5: 526**, 1.0: 323 | 0.5 |
| 4 | runs per inner step K | **10: 526**, 20: 209 | 10 |

Best settings: α=0.1, k=1, ε=0.5, K=10. Retrained on 5 seeds this is "Reptile (tuned)". On the test masses it does not beat default Reptile out of range.

## Implementation checks
- MAML meta-gradient (autograd, second order) vs central finite differences: they agree to 6 significant digits (`results/check_maml_gradient/`). The cosine between the FOMAML and MAML gradients is 0.999, a 5% relative difference.
- REINFORCE at mass ×1 reaches return 711 (`results/step2_reinforce/`). The same policy drops to 37 at ×3.5 (`results/step3_degradation/`).
- Upright check (`results/step9_gait_check/`): 11 of 125 (policy, seed, mass) tests tipped over, mostly at the light ×0.7 mass. Without the posture term it was 20 of 75 (27%). Mean speed is 1.9-2.4 m/s.

## Cost (`results/step8_cost/cost.csv`; whole-run times in `results/step4_training/cost_*.csv`)
Simulation dominates: about 18-20 s per 1000 trajectories for every method. Only the learning part differs, per 1000 trajectories: joint 0.42 s, FOMAML 0.57 s, Reptile 0.57 s, MAML 0.87 s (about 1.5× FOMAML). Peak memory is 0.6-0.8 GB for all methods, almost all of it libraries and simulator. Full training run: about 5.5 min for each method on one CPU core.

## Videos (`results/videos/`, tracking camera, mass ×3.5, seed 0)
| Video | Return |
|---|---|
| untrained | -2 |
| trained at mass 1 only | 31 |
| joint training, before → after 3 steps | 173 → 204 |
| Reptile | 181 → 257 |
| FOMAML | 190 → 242 |
| MAML | 148 → 223 |
| tuned Reptile | 194 → 258 |

Each video also has a `*_frames.png` strip for figures.

# Option B · Does NeuralSVD improve controlled motion prediction?

**Decision. Stop scaling state-pair NeuralSVD for this task. Continue learning the uncertain forces inside a mechanics model.** On five independent free-floating arm fits, validation-selected NeuralSVD reduced 0.4 s position RMSE by 0.33% against bilinear EDMD. It took more coordinates and longer to run. The direct network cut the error by about half. If the mechanics are known, fitting only two damping coefficients did much better still.

These are synthetic open-loop forecasts. No controller was deployed. The study answers how well a simulator state responds to a command change. It cannot establish capture success, flight readiness or a universal ranking of Koopman methods.

## Main measurements

Mean of five per-fit errors on the held-out 0.625 kg tool. H20 is relative palm position at 0.40 s. Action is the error in the effect of a torque intervention at that horizon. Extra uses a 1.25 kg load outside the training range. The last column averages the warm batch-one median for a 20-step CPU forecast.

| Method | H20 mm ↓ | Action mm ↓ | Yaw ° ↓ | Extra mm ↓ | 1 s mm ↓ | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear EDMDc | 50.13 | 9.95 | 0.359 | 45.07 | 150.06 | 0.197 |
| Bilinear EDMD | 44.01 | 6.12 | 0.234 | 39.12 | 116.11 | 0.199 |
| Frozen, same chosen architecture | 44.03 | 6.28 | 0.252 | 39.97 | 117.50 | 0.422 |
| NeuralSVD + bilinear head | 43.87 | 6.11 | 0.249 | 41.93 | 115.05 | 0.440 |
| Direct increment network | 22.54 | 3.76 | 0.242 | 27.80 | 73.32 | 0.813 |
| Mechanics without friction | 22.61 | 5.57 | 0.310 | 15.34 | 131.46 | 1.886 |
| Mechanics + fitted damping | 3.110 | 1.283 | 0.053 | 2.391 | 12.49 | 2.331 |
| Mechanics + learned friction table | 0.071 | 0.062 | 0.0005 | 0.013 | 0.546 | 2.907 |
| Matched force-law reference | 0.007 | 0.003 | 0.0001 | 0.005 | 0.028 | 1.885 |

Across 5,000 paired bootstrap resamples of fits and whole parent episodes, the mean NeuralSVD minus bilinear difference was **−0.146 mm** with a descriptive 95% interval **[−2.14, +2.70]**. Against matched frozen features it was −0.16 [−2.11, +2.36] mm. Against the direct network it was +21.33 [+16.93, +25.85] mm. Five training replicates give limited precision. These intervals summarize the selected models, without adjustment for exploratory comparisons.

**Neither research criterion passed.** The proposed 10% accuracy gain was missed even against the simple bilinear predictor. The efficiency alternative required accuracy within 5%, twice as few propagated coordinates and faster inference. NeuralSVD used 32–88 coordinates including physical anchors versus 25 for bilinear EDMD. Both direct action sensitivity and yaw need separate checks. The direct network improved position over EDMD but its yaw error was slightly higher.

## Capacity and convergence

| Training ID | Width × hidden layers per encoder | Rank | Two-network parameters | H20 mm, fixed architecture |
| --- | ---: | ---: | ---: | ---: |
| svd0 | 64 × 2 | 8 | 11,918 | 42.81 |
| svd1 | 64 × 2 | 32 | 15,038 | 43.96 |
| svd2 | 128 × 2 | 8 | 40,206 | 42.83 |
| svd3 | 128 × 2 | 32 | 46,398 | 42.03 |
| svd4 | 256 × 3 | 64 | 306,302 | 44.55 |
| svd5 | 512 × 4 | 128 | 1,727,742 | 46.73 |

Do not choose svd3 retrospectively on the test set. Validation chose svd0 three times, svd1 once and svd4 once. Extending the largest model from 2,000 to 8,000 updates on seeds 90 and 106 left both selected checkpoints at step 1,100. Validation loss worsened by the end even as training loss improved. The respective H20 scores stayed at 49.63 and 45.42 mm. This shows no benefit from the additional updates under this validation rule. It does not prove mathematical convergence.

## What changes with sensing and the task?

**Imperfect starting estimates.** In an exploratory test, independent zero-mean normal errors in angles (0.002 rad SD) and angular rates (0.01 rad/s SD) were shared by sibling branches. The third column of [stress data](stress.json) also includes 5% SD relative tool mass error. Training was still clean.

| H20 mm | Angle and rate noise | Mass error only | Both |
| --- | ---: | ---: | ---: |
| Bilinear EDMD | 44.15 | 44.04 | 44.17 |
| NeuralSVD | 43.97 | 43.88 | 43.98 |
| Fitted damping | 6.09 | 3.22 | 6.14 |
| Learned friction table | 5.30 | 0.82 | 5.35 |

The table's clean error varied from 0.006 to 0.312 mm across fits. The clean mean is dominated by one fit. Neither the clean score nor the privileged reference should be used as hardware accuracy. The noisy result motivates state estimation and calibration before more network capacity.

**Controlled pendulum.** In a separate deterministic check with five fits, all predictive models got the sign of the paired torque effect right. Mean 20-step cosine RMSE was 0.05570 for the fixed lift, 0.02591 for frozen features and 0.02948 for trained features. Speed RMSE was 0.00948, 0.00363 and 0.00261 respectively. The fitted correctly specified mechanics reference reached numerical precision. The neural gain depended on the observable. The test uses 120 training and 40 validation trajectories, 256 test starts per fit, three actions per start and 500 training updates. It is separate from the earlier stochastic schedule study.

**Next experiment.** Repeat identification with noisy velocities, varying friction, actuator lag and unknown inertia. Compare a filter plus fitted damping with the force table and a small learned force residual. Keep the direct network as a data-only comparator. Retain the bilinear model if its low evaluation cost matters. Reopen NeuralSVD for a question involving partial observation or action-conditioned training only with a fresh test set.

## Experimental protocol

The simulated arm has two uniform rods (0.50 m, 2 kg and 0.40 m, 1.5 kg), a wrist point load, and a 40 kg, 0.6 m square base with a 0.3 m mount offset. No external force, wheel or attitude actuator acts on it. The initial system is at rest. The free fixture drifts and rotates independently. The forecaster knows the physical channels and tool mass in the primary study. A 20 ms command is held for ten 2 ms RK4 steps. No contacts, obstacles, joint limits, goal tracking or feedback optimization are simulated. The paths are excitation data, not feasible capture plans.

**Independent check.** The simulator eliminates translation by conserving the center of mass, then solves a three-angle mass matrix. A separate five-coordinate Cartesian acceleration calculation agreed to 1.5e-14 rad/s². On twelve trajectories the maximum absolute angular momentum drift was 2.1e-10 kg m²/s and work–energy mismatch was 1.8e-10 J or less. Halving the time step changed angles by at most 5.5e-9 rad. See [checks](checks.json). This checks the equations and integration within one chosen physical model.

**Splits.** Development seed 90 precedes the five separate data and initialization seeds 101–105. Each fit uses 30 independent 256-step trajectories at each of 0.25, 0.50, 0.75 and 1.00 kg (30,720 transitions). Validation uses 20 new parents each at 0.375 and 0.875 kg. Interpolation uses 40 new parents at 0.625 kg, extrapolation 40 at 1.25 kg, and the in-distribution test 10 at each training mass. The faster-command test reuses interpolation parents. Each fit has its own independent test draws.

**Interventions.** At steps 0, 40, 80, 120, 160 and 200, reset to the true state and issue a new 50-step open-loop sequence. The nominal torque interpolates independent uniform knots every eight steps (two in the faster test). The other four branches perturb either shoulder by ±0.4 N m or elbow by ±0.2 N m for 100 ms. All other commands match. Action error is the RMS error in the perturbed minus nominal displacement, across the four changes. This isolates response from a shared bias. The primary metric uses nominal branches, equal parent weights, squared Euclidean error in the inertial palm minus fixture vector, and one square root per fit before averaging. No branch or parent was discarded.

**Models.** The 20 state channels encode planar base and target pose and twist plus joint angle pairs and rates. The lift adds the two relative position coordinates, load, reciprocal load and a constant. EDMDc fits a standardized state increment with affine action dependence. Its bilinear version adds torque times each nonconstant coordinate. Frozen and trained models append the calibrated left functions except the constant to the same bilinear head. Ridge is selected separately on validation from 1e-6, 1e-4 and 0.01. NeuralSVD optimizes a lag-one state-pair objective averaged over the behavior distribution. The action enters the fitted predictor. This does not test a joint state-action singular decomposition.

The six two-encoder configurations use tanh, Adam at 0.001, batches of 512, 2,000 updates and validation every 100 steps. Validation nested loss selects checkpoints and validation position RMSE selects among sizes and head penalties. The direct network uses two 128-wide tanh layers and predicts normalized state increments given state, tool mass and torque. It has the same optimizer settings and step budget, with checkpoints selected by validation forecast error. Frozen features use the same size, seed and initialization as the trained features. See [training histories](training.csv) and [all scores](scores.csv).

**Physical information.** Mechanics models use known geometry, inertias, rigid-body equations and a coarser one-step RK4 integrator. Nominal ignores friction. Viscous fits one damping coefficient per joint from midpoint inverse dynamics. The matched-law reference also knows the simulator's tanh slope and estimates its amplitude per joint. Its tiny error is a privileged check. The exploratory table estimates odd velocity-dependent joint losses with 200 median bins per joint and interpolation, without the tanh formula. It assumes uncoupled joint losses and exact velocity measurements during identification.

**Scope changes from the initial research design.** Use of an independent Cartesian formulation replaced the second simulator. Test starts come from random excitation rather than planned intercepts. Validation and test metrics use forks from separate parents. The fast-command, direct increment, friction-table, extended training and observation stress comparisons are exploratory. Timing ran alongside other workloads. It measures forecast cost only. No absolute calibration guarantee, flight safety, controller stability or broad convergence claim follows.

## Related work and interpretation

* [Ryu et al.](https://proceedings.mlr.press/v235/ryu24b.html) and [Jeong et al.](https://arxiv.org/abs/2507.07222) motivate nested low-rank training and stochastic Koopman singular features. Predictable directions need not encode actuator sensitivity. For deterministic transitions with all inputs known and matched marginals, composition preserves observable norms. Here a state-only pair averages over commands.
* [Bruder et al.](https://arxiv.org/abs/2010.09961) motivate bilinear control features. [Mao et al.](https://doi.org/10.1016/j.ast.2024.109515) study deep Koopman predictive control for a floating robot. Their feedback design and disturbance observer address a different question from the open-loop comparison here.
* [Wilde et al.](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2018.00041/full) motivate the coupled dynamics. [Rath et al.](https://proceedings.mlr.press/v164/rath22a.html) motivate learning uncertain forces inside known rigid-body dynamics. The simple table here is a separate implementation.

[Reproduction commands](../../experiments/space/README.md) · [Paired uncertainty](comparison.json) · [Pendulum](pendulum.json) · [Longer runs](extended.json) · [Sensor sensitivity](stress.json)

# Stage 4a LOSO results

Protocol: leave-one-subject-out over the 9 Ex6 subjects (Person 10 has no
squat reps). Split by subject, never by repetition. All thresholds and
hyperparameters fit on the 8 training subjects of each fold only. Metric
labels: binary `correctness` from Segmentation.csv. Positive class for
precision/recall/F1 = incorrect rep (fault detection). Person 2's fold
(21 correct / 1 incorrect) is flagged and excluded from pooled numbers.
Segmentation quality is reported separately (see tests/gates), not mixed
into these classification metrics.

## Model 1: min-knee-angle threshold rule

Reps evaluated: 155 (dropped 40 of 195 with quality_ok=False; frames_in_range drops: 0)

| fold (person) | n | acc | precision | recall | F1 | flagged |
|---|---|---|---|---|---|---|
| 1 | 24 | 0.792 | 0.600 | 0.500 | 0.545 |  |
| 2 | 14 | 0.643 | 0.000 | 0.000 | nan | TOO FEW NEGATIVES |
| 3 | 15 | 0.467 | 1.000 | 0.111 | 0.200 |  |
| 4 | 18 | 0.722 | 0.375 | 1.000 | 0.545 |  |
| 5 | 15 | 0.467 | 1.000 | 0.111 | 0.200 |  |
| 6 | 16 | 0.562 | 0.429 | 0.500 | 0.462 |  |
| 7 | 19 | 0.526 | 1.000 | 0.100 | 0.182 |  |
| 8 | 13 | 0.846 | nan | 0.000 | nan |  |
| 9 | 21 | 0.762 | nan | 0.000 | nan |  |

**Pooled over unflagged folds (n=141):** acc 0.652 vs majority baseline 0.645 | precision 0.522 recall 0.240 f1 0.329
Confusion (incorrect as positive): TP 12 FP 11 FN 38 TN 80

Per-fold fitted rule (threshold, direction, train acc):
- fold 1: predict incorrect when min_knee < 68 deg (train acc 0.740)
- fold 2: predict incorrect when min_knee < 71 deg (train acc 0.752)
- fold 3: predict incorrect when min_knee < 68 deg (train acc 0.779)
- fold 4: predict incorrect when min_knee < 73 deg (train acc 0.745)
- fold 5: predict incorrect when min_knee < 63 deg (train acc 0.743)
- fold 6: predict incorrect when min_knee < 78 deg (train acc 0.763)
- fold 7: predict incorrect when min_knee < 68 deg (train acc 0.779)
- fold 8: predict incorrect when min_knee < 68 deg (train acc 0.739)
- fold 9: predict incorrect when min_knee < 68 deg (train acc 0.746)

## Model 2: logistic regression (all features)

Reps evaluated: 155 (dropped 40 of 195 with quality_ok=False; frames_in_range drops: 0)

| fold (person) | n | acc | precision | recall | F1 | flagged |
|---|---|---|---|---|---|---|
| 1 | 24 | 0.750 | 0.500 | 0.833 | 0.625 |  |
| 2 | 14 | 0.643 | 0.167 | 1.000 | 0.286 | TOO FEW NEGATIVES |
| 3 | 15 | 0.600 | 1.000 | 0.333 | 0.500 |  |
| 4 | 18 | 0.778 | 0.400 | 0.667 | 0.500 |  |
| 5 | 15 | 0.733 | 1.000 | 0.556 | 0.714 |  |
| 6 | 16 | 0.562 | 0.462 | 1.000 | 0.632 |  |
| 7 | 19 | 0.737 | 1.000 | 0.500 | 0.667 |  |
| 8 | 13 | 0.538 | 0.250 | 1.000 | 0.400 |  |
| 9 | 21 | 0.810 | 0.556 | 1.000 | 0.714 |  |

**Pooled over unflagged folds (n=141):** acc 0.702 vs majority baseline 0.645 | precision 0.569 recall 0.660 f1 0.611
Confusion (incorrect as positive): TP 33 FP 25 FN 17 TN 66

Mean standardized coefficients across folds (positive pushes toward CORRECT):
- hip_at_bottom_deg: -1.578
- peak_trunk_deg: -1.313
- knee_rom_deg: -1.019
- min_knee_deg: +0.978
- trunk_at_bottom_deg: -0.635
- descent_frac: +0.619
- duration_s: +0.604
- descent_ascent_ratio: -0.467
- standing_knee_deg: -0.411
- knee_asym_max_deg: +0.384
- lockout_deficit_deg: -0.297
- final_knee_deg: -0.228
- bottom_len_s: -0.216
- descent_speed_deg_s: -0.073

Caveat: knee_asym_max_deg is view-confounded in sagittal sessions (far-knee occlusion) — do not read its coefficient as a symmetry finding.

## Model 3: gradient-boosted trees (all features)

Fixed hyperparameters (chosen a priori, not tuned on test folds): 150 estimators, learning_rate 0.05, max_depth 3, subsample 0.8; balanced sample weights.

Reps evaluated: 155 (dropped 40 of 195 with quality_ok=False; frames_in_range drops: 0)

| fold (person) | n | acc | precision | recall | F1 | flagged |
|---|---|---|---|---|---|---|
| 1 | 24 | 0.833 | 0.625 | 0.833 | 0.714 |  |
| 2 | 14 | 0.571 | 0.143 | 1.000 | 0.250 | TOO FEW NEGATIVES |
| 3 | 15 | 0.400 | nan | 0.000 | nan |  |
| 4 | 18 | 0.667 | 0.286 | 0.667 | 0.400 |  |
| 5 | 15 | 0.600 | 1.000 | 0.333 | 0.500 |  |
| 6 | 16 | 0.688 | 0.545 | 1.000 | 0.706 |  |
| 7 | 19 | 0.789 | 1.000 | 0.600 | 0.750 |  |
| 8 | 13 | 0.615 | 0.286 | 1.000 | 0.444 |  |
| 9 | 21 | 0.810 | 0.556 | 1.000 | 0.714 |  |

**Pooled over unflagged folds (n=141):** acc 0.695 vs majority baseline 0.645 | precision 0.569 recall 0.580 f1 0.574
Confusion (incorrect as positive): TP 29 FP 22 FN 21 TN 69

Mean feature importances across folds (unsigned; larger = trees split on it more):
- descent_speed_deg_s: 0.185
- peak_trunk_deg: 0.167
- knee_rom_deg: 0.110
- standing_knee_deg: 0.074
- knee_asym_max_deg: 0.069
- trunk_at_bottom_deg: 0.068
- min_knee_deg: 0.058
- hip_at_bottom_deg: 0.053
- final_knee_deg: 0.050
- descent_ascent_ratio: 0.040
- lockout_deficit_deg: 0.040
- descent_frac: 0.034
- duration_s: 0.031
- bottom_len_s: 0.022

Caveat: knee_asym_max_deg is view-confounded in sagittal sessions (far-knee occlusion) — do not read its importance as a symmetry finding.

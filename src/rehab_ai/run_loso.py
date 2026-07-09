"""Run the LOSO evaluation and write reports/stage4_loso_results.md.

Run from the repo root:
    PYTHONPATH=src .venv/Scripts/python -m rehab_ai.run_loso
"""
import os

from rehab_ai.evaluation import load_eval_table, loso_folds, summarize
from rehab_ai.models_linear import coefficients, fit_logreg, predict_logreg
from rehab_ai.models_rules import fit_threshold_rule, predict_threshold_rule
from rehab_ai.models_trees import fit_gbt, importances, predict_gbt

OUT_MD = "reports/stage4_loso_results.md"

HEADER = """# Stage 4a LOSO results

Protocol: leave-one-subject-out over the 9 Ex6 subjects (Person 10 has no
squat reps). Split by subject, never by repetition. All thresholds and
hyperparameters fit on the 8 training subjects of each fold only. Metric
labels: binary `correctness` from Segmentation.csv. Positive class for
precision/recall/F1 = incorrect rep (fault detection). Person 2's fold
(21 correct / 1 incorrect) is flagged and excluded from pooled numbers.
Segmentation quality is reported separately (see tests/gates), not mixed
into these classification metrics.
"""


def eval_threshold_rule(df, folds):
    results, rules = [], []
    for f in folds:
        rule = fit_threshold_rule(f["train"]["min_knee_deg"],
                                  f["train"]["correctness"])
        pred = predict_threshold_rule(rule, f["test"]["min_knee_deg"])
        results.append(dict(person_id=f["person_id"],
                            too_few_flag=f["too_few_flag"],
                            y_true=f["test"]["correctness"].to_numpy(),
                            y_pred=pred))
        rules.append((f["person_id"], rule))
    return results, rules


def eval_logreg(df, folds):
    results, coef_rows = [], []
    for f in folds:
        model = fit_logreg(f["train"])
        pred = predict_logreg(model, f["test"])
        results.append(dict(person_id=f["person_id"],
                            too_few_flag=f["too_few_flag"],
                            y_true=f["test"]["correctness"].to_numpy(),
                            y_pred=pred))
        coef_rows.append(coefficients(model))
    return results, coef_rows


def eval_gbt(df, folds):
    results, imp_rows = [], []
    for f in folds:
        model = fit_gbt(f["train"])
        pred = predict_gbt(model, f["test"])
        results.append(dict(person_id=f["person_id"],
                            too_few_flag=f["too_few_flag"],
                            y_true=f["test"]["correctness"].to_numpy(),
                            y_pred=pred))
        imp_rows.append(importances(model))
    return results, imp_rows


def main():
    df, drops = load_eval_table()
    folds = loso_folds(df)
    sections = [HEADER]

    results, rules = eval_threshold_rule(df, folds)
    sections.append("## Model 1: min-knee-angle threshold rule\n")
    sections.append(summarize(results, drops))
    sections.append("\nPer-fold fitted rule (threshold, direction, train acc):")
    for pid, r in rules:
        sections.append(f"- fold {pid}: predict incorrect when min_knee "
                        f"{'<' if r['direction'] == 'lt' else '>'} "
                        f"{r['threshold']:.0f} deg (train acc {r['train_acc']:.3f})")

    lr_results, coef_rows = eval_logreg(df, folds)
    sections.append("\n## Model 2: logistic regression (all features)\n")
    sections.append(summarize(lr_results, drops))
    import pandas as pd
    mean_coefs = pd.concat(coef_rows, axis=1).mean(axis=1)
    sections.append("\nMean standardized coefficients across folds "
                    "(positive pushes toward CORRECT):")
    for name, val in mean_coefs.sort_values(key=abs, ascending=False).items():
        sections.append(f"- {name}: {val:+.3f}")
    sections.append("\nCaveat: knee_asym_max_deg is view-confounded in "
                    "sagittal sessions (far-knee occlusion) — do not read "
                    "its coefficient as a symmetry finding.")

    gbt_results, imp_rows = eval_gbt(df, folds)
    sections.append("\n## Model 3: gradient-boosted trees (all features)\n")
    sections.append("Fixed hyperparameters (chosen a priori, not tuned on "
                    "test folds): 150 estimators, learning_rate 0.05, "
                    "max_depth 3, subsample 0.8; balanced sample weights.\n")
    sections.append(summarize(gbt_results, drops))
    mean_imp = pd.concat(imp_rows, axis=1).mean(axis=1)
    sections.append("\nMean feature importances across folds "
                    "(unsigned; larger = trees split on it more):")
    for name, val in mean_imp.sort_values(ascending=False).items():
        sections.append(f"- {name}: {val:.3f}")
    sections.append("\nCaveat: knee_asym_max_deg is view-confounded in "
                    "sagittal sessions (far-knee occlusion) — do not read "
                    "its importance as a symmetry finding.")

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    report = "\n".join(sections) + "\n"
    with open(OUT_MD, "w") as fh:
        fh.write(report)
    print(report)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()

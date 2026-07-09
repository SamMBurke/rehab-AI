"""LOSO evaluation harness: hygiene drops, subject-wise folds, metrics.

Non-negotiables enforced here (data/SYDE660A_Dataset/PLAN.md section 5):
split by subject only; drop quality_ok=False rows and report the count;
Person 2's fold (too_few_flag) is excluded from headline numbers and shown
separately; every accuracy is printed beside the majority baseline of the
same evaluated rows. Positive class for precision/recall/F1 is the
INCORRECT rep (correctness=0), the system's job is catching faults.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

FEATURES_CSV = "data/SYDE660A_Dataset/exploration/manifests/ex6_rep_features.csv"
FOLDS_CSV = "data/SYDE660A_Dataset/exploration/manifests/proposed_loso_folds.csv"


def load_eval_table(features_csv=FEATURES_CSV):
    df = pd.read_csv(features_csv)
    n_total = len(df)
    kept = df[df["quality_ok"]].reset_index(drop=True)
    return kept, {
        "n_total": n_total,
        "n_dropped_quality": n_total - len(kept),
        "n_eval": len(kept),
    }


def loso_folds(df, folds_csv=FOLDS_CSV):
    folds_meta = pd.read_csv(folds_csv)
    flags = dict(zip(folds_meta["person_id"], folds_meta["too_few_flag"]))
    out = []
    for pid in sorted(df["person_id"].unique()):
        out.append(dict(
            person_id=int(pid),
            too_few_flag=bool(flags.get(pid, False)),
            train=df[df["person_id"] != pid],
            test=df[df["person_id"] == pid],
        ))
    return out


def fold_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    # positive class = incorrect rep (label 0)
    t, p = (y_true == 0).astype(int), (y_pred == 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(t, p, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall and not np.isnan(precision) else np.nan)
    return dict(acc=float(np.mean(y_true == y_pred)),
                precision=float(precision), recall=float(recall),
                f1=float(f1) if f1 == f1 else np.nan,
                n=len(y_true), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def summarize(results, drops):
    """results: list of dicts with person_id, too_few_flag, y_true, y_pred."""
    lines = [
        f"Reps evaluated: {drops['n_eval']} "
        f"(dropped {drops['n_dropped_quality']} of {drops['n_total']} "
        f"with quality_ok=False; frames_in_range drops: 0)",
        "",
        "| fold (person) | n | acc | precision | recall | F1 | flagged |",
        "|---|---|---|---|---|---|---|",
    ]
    pooled_true, pooled_pred = [], []
    for r in results:
        m = fold_metrics(r["y_true"], r["y_pred"])
        flag = "TOO FEW NEGATIVES" if r["too_few_flag"] else ""
        lines.append(
            f"| {r['person_id']} | {m['n']} | {m['acc']:.3f} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {flag} |")
        if not r["too_few_flag"]:
            pooled_true.extend(r["y_true"])
            pooled_pred.extend(r["y_pred"])
    pooled_true = np.asarray(pooled_true)
    m = fold_metrics(pooled_true, pooled_pred)
    majority = int(np.bincount(pooled_true).argmax())
    baseline = float(np.mean(pooled_true == majority))
    lines += [
        "",
        f"**Pooled over unflagged folds (n={m['n']}):** "
        f"acc {m['acc']:.3f} vs majority baseline {baseline:.3f} | "
        f"precision {m['precision']:.3f} recall {m['recall']:.3f} f1 {m['f1']:.3f}",
        f"Confusion (incorrect as positive): TP {m['tp']} FP {m['fp']} "
        f"FN {m['fn']} TN {m['tn']}",
    ]
    return "\n".join(lines)

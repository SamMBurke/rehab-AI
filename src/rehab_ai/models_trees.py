"""Gradient-boosted trees on the per-rep feature vector.

A nonlinear comparison to the logistic-regression baseline. Feature
importances are the interpretability artifact (analogous to LR coefficients):
report them so the write-up can say which features the trees split on, not
just the accuracy.

Hyperparameters are fixed a priori and never tuned on test folds. Shallow
trees + row subsampling regularize the ~140-rep LOSO training sets. The
classes are imbalanced (134 correct / 61 incorrect), so we pass balanced
sample weights to match the logistic model's class_weight="balanced".
"""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from rehab_ai.features import FEATURE_COLUMNS


def fit_gbt(train_df):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=0)),
    ])
    y = train_df["correctness"].astype(int)
    sample_weight = compute_sample_weight("balanced", y)
    model.fit(train_df[FEATURE_COLUMNS], y, clf__sample_weight=sample_weight)
    return model


def predict_gbt(model, test_df):
    return model.predict(test_df[FEATURE_COLUMNS])


def importances(model):
    """Normalized (sum-to-1) impurity feature importances, name-indexed."""
    return pd.Series(model.named_steps["clf"].feature_importances_,
                     index=FEATURE_COLUMNS)

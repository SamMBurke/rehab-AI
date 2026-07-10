"""Logistic regression on the per-rep feature vector.

Standardized coefficients are the interpretability artifact: report them
alongside accuracy so the write-up can say WHICH features separate the
classes, not just that a black box scored X%.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rehab_ai.features import FEATURE_COLUMNS


def fit_logreg(train_df):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    model.fit(train_df[FEATURE_COLUMNS], train_df["correctness"].astype(int))
    return model


def predict_logreg(model, test_df):
    return model.predict(test_df[FEATURE_COLUMNS])


def coefficients(model):
    return pd.Series(model.named_steps["clf"].coef_[0], index=FEATURE_COLUMNS)

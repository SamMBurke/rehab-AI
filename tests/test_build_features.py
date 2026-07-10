import numpy as np
import pandas as pd

from rehab_ai.build_features import PASSTHROUGH_COLUMNS, build_feature_table
from rehab_ai.features import FEATURE_COLUMNS

MANIFEST = "data/SYDE660A_Dataset/exploration/manifests/ex6_rep_manifest_pose.csv"


def test_feature_table_shape_and_sanity():
    df = build_feature_table(MANIFEST)
    assert len(df) == 195
    assert list(df.columns) == PASSTHROUGH_COLUMNS + FEATURE_COLUMNS
    # the depth signal must exist for every rep on the current cache
    assert df["min_knee_deg"].notna().all()
    assert df["min_knee_deg"].between(40, 140).all()
    assert df["standing_knee_deg"].between(130, 180).all()
    # class balance from the dataset reference: 134 correct / 61 incorrect
    assert df["correctness"].sum() == 134

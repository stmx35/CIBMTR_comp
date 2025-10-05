from pathlib import Path

import pandas as pd
from lifelines import KaplanMeierFitter

from equity.conf.conf import DirConfig
from equity.preprocess.fe import add_features


def survival_prob(train: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate survival probability.
    """
    kmf = KaplanMeierFitter()

    # train["kmf_prob_race"] = 0
    train["risk_score_kmf_race"] = 0
    # train["kmf_prob"] = 0
    train["risk_score_kmf"] = 0

    kmf.fit(durations = train["efs_time"], event_observed=train["efs"])
    train["risk_score_kmf"] = kmf.survival_function_at_times(train["efs_time"]).values

    for race in train["race_group"].unique():
        idx = train[train["race_group"] == race].index
        _train = train.loc[idx]
        kmf.fit(durations = _train["efs_time"], event_observed=_train["efs"])
        _train["risk_score_kmf_race"] = kmf.survival_function_at_times(_train["efs_time"]).values
        train.loc[idx, "risk_score_kmf_race"] = _train["risk_score_kmf_race"].values
    train.loc[train["efs"] == 0, "risk_score_kmf"] -= 0.15
    train.loc[train["efs"] == 0, "risk_score_kmf_race"] -= 0.15
    train["risk_score_kmf"] = train["risk_score_kmf"] * -1
    train["risk_score_kmf_race"] = train["risk_score_kmf_race"] * -1
    return train



def load_data(cfg: DirConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load data and add features.
    """
    test = pd.read_csv(Path(cfg.data_dir) /  "test.csv")
    test = add_features(test)
    print("Test shape:", test.shape)
    train = pd.read_csv(Path(cfg.data_dir) /  "train.csv")
    train = add_features(train)
    train = survival_prob(train)
    print("Train shape:", train.shape)
    return test, train

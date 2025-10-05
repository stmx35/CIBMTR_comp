from warnings import filterwarnings

import numpy as np
import pandas as pd
import torch
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler, TargetEncoder
from torch.utils.data import TensorDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from equity.model.gnn import calc_edge_index

filterwarnings('ignore')


def get_X_cat(df: pd.DataFrame, cat_cols: list[str], transformers: list[LabelEncoder] | None = None) -> tuple[list[LabelEncoder], np.ndarray]:
    """
    Apply a specific categorical data transformer or a LabelEncoder if None.
    """
    if transformers is None:
        transformers = [LabelEncoder().fit(df[col]) for col in cat_cols]
    return transformers, np.array(
        [transformer.transform(df[col]) for col, transformer in zip(cat_cols, transformers, strict=False)]
    ).T


def preprocess_data(train: pd.DataFrame, val: pd.DataFrame) -> tuple:
    """
    Standardize numerical variables and transform (Label-encode) categoricals.
    Fill NA values with mean for numerical.
    Create torch dataloaders to prepare data for training and evaluation.
    """
    X_cat_train, X_cat_val, numerical, transformers = get_categoricals(train, val)
    # train, categorical_cols_te, processor = target_encoding(train, categorical_cols)
    # val, _, _ = target_encoding(val, categorical_cols, processor)
    # numerical += categorical_cols_te
    scaler = StandardScaler()
    imp = SimpleImputer(missing_values=np.nan, strategy='mean', add_indicator=True)
    X_num_train = imp.fit_transform(train[numerical])
    X_num_train = scaler.fit_transform(X_num_train)
    X_num_val = imp.transform(val[numerical])
    X_num_val = scaler.transform(X_num_val)
    dl_train = init_dl(X_cat_train, X_num_train, train, training=True)
    dl_val = init_dl(X_cat_val, X_num_val, val)
    return X_cat_val, X_num_train, X_num_val, dl_train, dl_val, transformers


def get_categoricals(train: pd.DataFrame, val: pd.DataFrame) -> tuple:
    """
    Remove constant categorical columns and transform them using LabelEncoder.
    Return the label-transformers for each categorical column, categorical dataframes and numerical columns.
    """
    categorical_cols, numerical = get_feature_types(train)
    remove = []
    for col in categorical_cols:
        if train[col].nunique() == 1:
            remove.append(col)
        ind = ~val[col].isin(train[col])
        if ind.any():
            val.loc[ind, col] = np.nan
    categorical_cols = [col for col in categorical_cols if col not in remove]
    transformers, X_cat_train = get_X_cat(train, categorical_cols)
    _, X_cat_val = get_X_cat(val, categorical_cols, transformers)
    return X_cat_train, X_cat_val, numerical, transformers#, categorical_cols


def create_target_kmf_by_race(data: pd.DataFrame) -> np.ndarray:
    for race in data["race_group"].unique():
        extracted_data = data[data["race_group"] == race]
        kmf = KaplanMeierFitter()
        kmf.fit(extracted_data["efs_time"], event_observed=extracted_data["efs"])
        data.loc[data["race_group"] == race, "kmf_by_race"] = kmf.survival_function_at_times(extracted_data["efs_time"]).values
        data.loc[data["efs"] == 0, "kmf_by_race"] -= 0.15
    return np.array(data["kmf_by_race"].values)


def init_dl(X_cat: np.ndarray, X_num: np.ndarray, df: pd.DataFrame, training: bool = False) -> torch.utils.data.DataLoader:
    """
    Initialize data loaders with 4 dimensions : categorical dataframe, numerical dataframe and target values (efs and efs_time).
    Notice that efs_time is log-transformed.
    Fix batch size to 2048 and return dataloader for training or validation depending on training value.
    """
    # print(f"X_cat type : {type(X_cat)}")
    # print(f"X_num type : {type(X_num)}")
    # df_copy = df.copy()
    # target_kmf_by_race = create_target_kmf_by_race(df_copy)
    ds_train = TensorDataset(
        torch.tensor(X_cat, dtype=torch.long),
        torch.tensor(X_num, dtype=torch.float32),
        torch.tensor(df.efs_time.values, dtype=torch.float32).log(),
        torch.tensor(df.efs.values, dtype=torch.long),
        torch.tensor(df.risk_score_kmf.values, dtype=torch.float32)
    )
    bs = 1024

    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=bs, pin_memory=True, shuffle=training)
    return dl_train


def init_dl_for_gnn(X_cat: np.ndarray, X_num: np.ndarray, df: pd.DataFrame, training: bool = False) -> DataLoader:
    """
    Initialize data loaders with 4 dimensions : categorical dataframe, numerical dataframe and target values (efs and efs_time).
    Notice that efs_time is log-transformed.
    Fix batch size to 2048 and return dataloader for training or validation depending on training value.
    """
    df_copy = df.copy()
    target_kmf_by_race = create_target_kmf_by_race(df_copy)
    edge_index = calc_edge_index(torch.tensor(X_cat, dtype=torch.long), 0)
    ds_train = Data(x=torch.tensor(X_num, dtype=torch.float32), edge_index=edge_index)
    ds_train.X_cat = torch.tensor(X_cat, dtype=torch.long)
    ds_train.efs_time = torch.tensor(df.efs_time.values, dtype=torch.float32).log()
    ds_train.efs = torch.tensor(df.efs.values, dtype=torch.long)
    ds_train.target_kmf_by_race = torch.tensor(target_kmf_by_race, dtype=torch.float32)
    # ds_train = TensorDataset(
    #     torch.tensor(X_cat, dtype=torch.long),
    #     torch.tensor(X_num, dtype=torch.float32),
    #     torch.tensor(df.efs_time.values, dtype=torch.float32).log(),
    #     torch.tensor(df.efs.values, dtype=torch.long)
    # )
    print(f"ds_train keys : {ds_train.keys}")
    bs = 2048
    dl_train = DataLoader(ds_train, batch_size=bs, pin_memory=True, shuffle=training)
    # dl_train = torch.utils.data.DataLoader(ds_train, batch_size=bs, pin_memory=True, shuffle=training)
    return dl_train


def get_feature_types(train: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Utility function to return categorical and numerical column names.
    """
    categorical_cols = [col for i, col in enumerate(train.columns) if ((train[col].dtype == "object") | (2 < train[col].nunique() < 25))]
    RMV = ["ID", "efs", "efs_time", "y", "risk_score_kmf", "risk_score_kmf_race"]
    FEATURES = [c for c in train.columns if c not in RMV]
    numerical = [i for i in FEATURES if i not in categorical_cols]
    return categorical_cols, numerical


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create some new features to help the model focus on specific patterns.
    """
    # sex_match = df.sex_match.astype(str)
    # sex_match = sex_match.str.split("-").str[0] == sex_match.str.split("-").str[1]
    # df['sex_match_bool'] = sex_match
    # df.loc[df.sex_match.isna(), 'sex_match_bool'] = np.nan
    # df['big_age'] = df.age_at_hct > 16
    # df.loc[df.year_hct == 2019, 'year_hct'] = 2020
    df['is_cyto_score_same'] = (df['cyto_score'] == df['cyto_score_detail']).astype(int)
    # df['strange_age'] = df.age_at_hct == 0.044
    # df['age_bin'] = pd.cut(df.age_at_hct, [0, 0.0441, 16, 30, 50, 100])
    # df['age_ts'] = df.age_at_hct / df.donor_age
    df['year_hct'] -= 2000

    return df


def target_encoding(df: pd.DataFrame, categorical_cols: list[str], processor: dict | None = None) -> tuple[pd.DataFrame, list[str], dict]:
    """
    Target encoding.
    """
    if processor is None:
        processor = {}
        te = TargetEncoder(categories='auto', target_type='continuous', smooth='auto', cv=5, shuffle=True, random_state=42)
        te.fit(df[categorical_cols].values, df['risk_score_kmf_race'].values)

        processor['te'] = te

    transformed = processor['te'].transform(df[categorical_cols].values)

    categorical_cols_te = [f + '_te' for f in categorical_cols]
    transformed_df = pd.DataFrame(transformed, columns=categorical_cols_te)
    df = pd.concat([df.reset_index(drop=True), transformed_df], axis=1)
    return df, categorical_cols_te, processor

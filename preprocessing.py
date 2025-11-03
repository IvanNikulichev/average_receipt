import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import RANDOM_STATE, TEST_SIZE, MAX_AVG_BILL

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["average_bill"])
    df = df[df["average_bill"] <= MAX_AVG_BILL].copy()
    return df

def split(df: pd.DataFrame):
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train = train.drop(columns=["average_bill"])
    X_test  = test.drop(columns=["average_bill"])
    y_train = train["average_bill"]
    y_test  = test["average_bill"]
    return X_train, X_test, y_train, y_test

def add_modified_columns(X_train: pd.DataFrame, X_test: pd.DataFrame):
    # modified_rubrics: частые рубрики, остальное -> 'other'
    vc = X_train["rubrics_id"].value_counts()
    frequent = vc[vc >= 100].index
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train["modified_rubrics"] = np.where(
        X_train["rubrics_id"].isin(frequent), X_train["rubrics_id"], "other"
    )
    X_test["modified_rubrics"] = np.where(
        X_test["rubrics_id"].isin(frequent), X_test["rubrics_id"], "other"
    )

    # типы
    for c in ("rubrics_id", "features_id"):
        X_train[c] = X_train[c].astype(str)
        X_test[c]  = X_test[c].astype(str)

    # modified_features: склейка rubrics_id и features_id
    X_train["modified_features"] = X_train["rubrics_id"] + " q " + X_train["features_id"]
    X_test["modified_features"]  = X_test["rubrics_id"] + " q " + X_test["features_id"]

    # привести rare фичи к 'other' по множеству train
    known = set(X_train["modified_features"].unique())
    X_test["modified_features"] = np.where(
        X_test["modified_features"].isin(known), X_test["modified_features"], "other"
    )
    return X_train, X_test

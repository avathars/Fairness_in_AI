# data_pre.py

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def load_adult_data():
    """
    Load the UCI Adult Income dataset from OpenML.
    Target: income (>50K vs <=50K)
    Protected attribute: 'sex'
    """
    print("Loading Adult dataset from OpenML...")
    adult = fetch_openml("adult", version=2, as_frame=True)
    df = adult.frame

    # Clean column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Target: income / class
    target_col = "class" if "class" in df.columns else "income"
    df.rename(columns={target_col: "income"}, inplace=True)
    target_col = "income"

    # Binary target: 1 if >50K / >50K., else 0
    df[target_col] = df[target_col].apply(
        lambda x: 1 if str(x).strip().startswith(">50K") else 0
    )

    # Protected attribute: sex
    protected_attr = "sex"
    df[protected_attr] = df[protected_attr].astype(str).str.strip()

    # Drop rows with missing values
    df = df.dropna()

    X = df.drop(columns=[target_col])
    y = df[target_col]
    A = df[protected_attr]  # protected attribute

    return X, y, A


def build_preprocessor(X: pd.DataFrame):
    """
    Build a ColumnTransformer with:
    - OneHotEncoder for categorical features
    - StandardScaler for numeric features
    """
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor, categorical_cols, numeric_cols


def compute_reweighing_weights(y_train, A_train):
    """
    Simple reweighing:
    Compute inverse prevalence weights for each (A, y) combination.
    Approximates reweighing used in fairness toolkits.
    """
    df = pd.DataFrame({"y": y_train, "A": A_train})
    joint_counts = df.groupby(["A", "y"]).size()
    joint_probs = joint_counts / len(df)

    p_y = df["y"].value_counts(normalize=True)
    p_A = df["A"].value_counts(normalize=True)

    weights = []
    for a_val, y_val in zip(A_train, y_train):
        p_ya = joint_probs.loc[a_val, y_val]
        w = p_y[y_val] * p_A[a_val] / p_ya
        weights.append(w)

    return np.array(weights)

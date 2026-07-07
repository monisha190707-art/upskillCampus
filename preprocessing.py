import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def select_feature_columns(df: pd.DataFrame) -> list:
    preferred = ["Age", "Annual Income (k$)", "Spending Score (1-100)", "Gender"]
    existing = [col for col in preferred if col in df.columns]
    if existing:
        return existing
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != "CustomerID"]
    return numeric_cols[:3]


def preprocess_dataset(df: pd.DataFrame, feature_columns=None):
    data = df.copy()

    if "CustomerID" in data.columns:
        data = data.drop(columns=["CustomerID"])

    for col in data.select_dtypes(include=["object", "category"]).columns:
        data[col] = data[col].fillna(data[col].mode()[0]).astype(str)

    for col in data.select_dtypes(include=[np.number]).columns:
        data[col] = data[col].fillna(data[col].median())

    data = data.drop_duplicates().reset_index(drop=True)

    categorical_cols = data.select_dtypes(exclude=[np.number]).columns.tolist()
    if categorical_cols:
        data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

    if feature_columns is None:
        feature_columns = select_feature_columns(data)

    feature_columns = [col for col in feature_columns if col in data.columns]
    if not feature_columns:
        feature_columns = data.select_dtypes(include=[np.number]).columns.tolist()

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(data[feature_columns])
    scaled_df = pd.DataFrame(scaled_values, columns=feature_columns, index=data.index)
    processed = data.drop(columns=feature_columns).reset_index(drop=True)
    processed = pd.concat([processed, scaled_df], axis=1)
    return processed, scaler, feature_columns


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    processed, _, feature_columns = preprocess_dataset(df)
    return processed[feature_columns]

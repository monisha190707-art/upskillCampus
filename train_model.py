import os
import joblib
import pandas as pd
from preprocessing import load_dataset, preprocess_dataset
from clustering import train_kmeans, recommend_clusters, calculate_wcss

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Mall_Customers.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")


def train_and_save_model():
    df = load_dataset(DATASET_PATH)
    processed, scaler, feature_columns = preprocess_dataset(df)
    features = processed[feature_columns]
    wcss = calculate_wcss(features)
    n_clusters = recommend_clusters(wcss)
    model, labels = train_kmeans(features, n_clusters=n_clusters)
    payload = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "n_clusters": n_clusters,
        "labels": labels,
        "wcss": wcss,
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Recommended clusters: {n_clusters}")


if __name__ == "__main__":
    train_and_save_model()

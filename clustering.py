import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def calculate_wcss(data, max_clusters=10):
    wcss = []
    for i in range(1, max_clusters + 1):
        model = KMeans(n_clusters=i, random_state=42, n_init=10)
        model.fit(data)
        wcss.append(model.inertia_)
    return wcss


def recommend_clusters(wcss):
    if len(wcss) < 3:
        return 2
    differences = np.diff(wcss)
    second_differences = np.diff(differences)
    if len(second_differences) == 0:
        return 3
    return int(np.argmax(second_differences) + 2)


def train_kmeans(data, n_clusters=3):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(data)
    return model, labels


def build_cluster_summary(data, labels):
    cluster_frame = data.copy()
    cluster_frame["Cluster"] = labels
    summary = cluster_frame.groupby("Cluster").agg({
        "Age": "mean",
        "Annual Income (k$)": "mean",
        "Spending Score (1-100)": "mean"
    }).round(2)
    return summary

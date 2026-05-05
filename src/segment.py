"""
Hotel Price Prediction — Customer/Hotel Segmentation
KMeans k=4 clustering with smart auto-labeling of segments.
"""

import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


SEGMENT_LABEL_RULES = {
    "Luxury Hotels":   "Highest predicted price, premium tier",
    "At Risk / Low":   "Low price + high competition signal",
    "Business Class":  "Medium-high price, stable bookings",
    "Budget Hotels":   "Lowest price category, high volume",
}


def auto_label_clusters(df: pd.DataFrame, cluster_col: str, price_col: str) -> dict:
    """
    Rank clusters by mean predicted_price and assign meaningful labels.
    """
    cluster_means = df.groupby(cluster_col)[price_col].mean().sort_values(ascending=False)
    labels_ordered = ["Luxury Hotels", "Business Class", "Budget Hotels", "Seasonal / Value"]
    label_map = {}
    for i, (cluster_id, _) in enumerate(cluster_means.items()):
        label_map[cluster_id] = labels_ordered[i] if i < len(labels_ordered) else f"Segment {i}"
    return label_map


def run_segmentation():
    pred_path = "exports/predictions.csv"
    if not os.path.exists(pred_path):
        raise FileNotFoundError("predictions.csv not found. Run predict.py first.")

    df = pd.read_csv(pred_path)
    print(f"[INFO] Loaded predictions: {df.shape}")

    # Choose behavioral features for clustering
    candidate_features = [
        "predicted_price", "price_category",
        # Common hotel dataset features — use what's available
        "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies",
        "booking_changes", "adr", "total_of_special_requests",
        "required_car_parking_spaces", "total_stays",
    ]
    available = [c for c in candidate_features if c in df.columns]
    available = [c for c in available if pd.api.types.is_numeric_dtype(df[c])]

    # Fallback: use all numeric columns except ID-like ones
    if len(available) < 2:
        available = df.select_dtypes(include=np.number).columns.tolist()
        available = [c for c in available if "id" not in c.lower()][:10]

    print(f"[INFO] Clustering on features: {available}")

    X_seg = df[available].fillna(df[available].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_seg)

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster_id"] = km.fit_predict(X_scaled)

    # Auto-label clusters by predicted price
    price_ref = "predicted_price" if "predicted_price" in df.columns else available[0]
    label_map = auto_label_clusters(df, "cluster_id", price_ref)
    df["segment"] = df["cluster_id"].map(label_map)

    # Segment summary
    summary = df.groupby("segment").agg(
        Count=("segment", "count"),
        Avg_Price=(price_ref, "mean"),
    ).reset_index()

    print("\n[INFO] Segment Summary:")
    print(summary.to_string(index=False))

    os.makedirs("exports", exist_ok=True)
    df.to_csv("exports/segments.csv", index=False)
    summary.to_csv("exports/segment_summary.csv", index=False)

    # Save KMeans model
    os.makedirs("models", exist_ok=True)
    joblib.dump(km, "models/kmeans.pkl")

    print("\n[SUCCESS] Segments saved to exports/segments.csv")
    print("[SUCCESS] KMeans model saved to models/kmeans.pkl")
    return df


if __name__ == "__main__":
    run_segmentation()

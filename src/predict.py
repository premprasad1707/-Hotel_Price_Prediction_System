"""
Hotel Price Prediction — Scoring Engine
Loads model, generates predictions, adds price_category + pricing_strategy.
"""

import os
import json
import pandas as pd
import numpy as np
import joblib


def load_artifacts():
    required = ["models/best_model.pkl", "models/scaler.pkl", "models/features.json"]
    for path in required:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing artifact: {path}. Run train.py first.")

    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    with open("models/features.json") as f:
        feature_info = json.load(f)

    print("[INFO] Artifacts loaded.")
    return model, scaler, feature_info


def price_category_tertiles(prices: pd.Series) -> pd.Series:
    """Assign Budget / Standard / Premium by lower/middle/upper thirds of predicted prices (scale-agnostic)."""
    low, high = prices.quantile([1 / 3, 2 / 3])
    low, high = float(low), float(high)
    if low >= high:
        return pd.Series("Standard", index=prices.index, dtype="object")
    return pd.Series(
        np.select(
            [prices < low, prices < high],
            ["Budget", "Standard"],
            default="Premium",
        ),
        index=prices.index,
    )


def get_pricing_strategy(actual: float, predicted: float) -> str:
    ratio = predicted / (actual + 1e-9)
    if ratio > 1.1:
        return "📈 Increase price — model predicts higher value"
    elif ratio < 0.9:
        return "🏷️ Offer discount — current price may be too high"
    else:
        return "✅ Keep price — current price is well-calibrated"


def run_prediction():
    model, scaler, feature_info = load_artifacts()
    target = feature_info["target"]
    features = feature_info["features"]

    df = pd.read_csv("data/processed/cleaned.csv")

    missing_feats = [f for f in features if f not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing feature columns in data: {missing_feats}")

    X = df[features].values
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    df["predicted_price"] = np.round(preds, 2)
    df["price_category"] = price_category_tertiles(df["predicted_price"])

    if target in df.columns:
        df["pricing_strategy"] = df.apply(
            lambda row: get_pricing_strategy(row[target], row["predicted_price"]), axis=1
        )
    else:
        df["pricing_strategy"] = df["price_category"].map({
            "Budget": "🏷️ Offer discount or upsell",
            "Standard": "✅ Keep price — well-calibrated",
            "Premium": "📈 Emphasize luxury value",
        })

    os.makedirs("exports", exist_ok=True)
    df.to_csv("exports/predictions.csv", index=False)

    print(f"\n[INFO] Predictions generated: {len(df)} rows")
    print(f"  Budget  : {(df['price_category'] == 'Budget').sum()}")
    print(f"  Standard: {(df['price_category'] == 'Standard').sum()}")
    print(f"  Premium : {(df['price_category'] == 'Premium').sum()}")
    print("[SUCCESS] Predictions saved to exports/predictions.csv")

    return df


if __name__ == "__main__":
    run_prediction()

"""
Hotel Price Prediction — Model Training
Trains 5 regression models, selects the best by R², tunes it, saves artifacts.
"""

import os
import json
import warnings
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42, verbosity=0, n_jobs=-1),
    "LightGBM": LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1),
}

TUNING_PARAMS = {
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
        "learning_rate": [0.05, 0.1],
    },
    "LightGBM": {
        "n_estimators": [100, 200],
        "num_leaves": [31, 63],
        "learning_rate": [0.05, 0.1],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    },
    "Linear Regression": {},
    "Ridge Regression": {"alpha": [0.1, 1.0, 10.0]},
}


def load_data():
    path = "data/processed/cleaned.csv"
    if not os.path.exists(path):
        raise FileNotFoundError("cleaned.csv not found. Run preprocess.py first.")
    df = pd.read_csv(path)
    print(f"[INFO] Loaded cleaned data: {df.shape}")
    return df


def get_target(df):
    meta_path = "data/processed/columns.json"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        return meta["target"]
    # fallback: last column
    return df.columns[-1]


def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    cv_r2 = cross_val_score(model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1).mean()

    print(f"\n  {'-'*40}")
    print(f"  Model    : {name}")
    print(f"  RMSE     : {rmse:.4f}")
    print(f"  MAE      : {mae:.4f}")
    print(f"  R2       : {r2:.4f}")
    print(f"  CV R2    : {cv_r2:.4f}")
    return {"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2, "CV_R2": cv_r2}


def tune_model(name, model, X_train, y_train):
    params = TUNING_PARAMS.get(name, {})
    if not params:
        print(f"[INFO] No tuning params for {name}. Skipping GridSearch.")
        return model
    print(f"\n[INFO] Tuning {name} with GridSearchCV (5-fold)...")
    gs = GridSearchCV(model, params, cv=5, scoring="r2", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"  Best params : {gs.best_params_}")
    print(f"  Best CV R2  : {gs.best_score_:.4f}")
    return gs.best_estimator_


def get_feature_importances(model, feature_names):
    if hasattr(model, "feature_importances_"):
        return dict(zip(feature_names, model.feature_importances_))
    elif hasattr(model, "coef_"):
        return dict(zip(feature_names, np.abs(model.coef_)))
    return {}


def run_training():
    df = load_data()
    target = get_target(df)
    feature_cols = [c for c in df.columns if c != target]

    X = df[feature_cols].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "="*50)
    print("MODEL TRAINING - HOTEL PRICE PREDICTION")
    print("="*50)

    results = []
    trained_models = {}

    for name, model in MODELS.items():
        try:
            result = evaluate_model(model, X_train_scaled, X_test_scaled, y_train, y_test, name)
            results.append(result)
            trained_models[name] = model
        except Exception as e:
            print(f"[ERROR] {name} failed: {e}")

    if not results:
        raise RuntimeError("No models finished training successfully. Check logs above.")

    # Select best model
    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    best_name = results_df.iloc[0]["Model"]
    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best_name} (R2 = {results_df.iloc[0]['R2']:.4f})")
    print("="*50)

    # Tune best model
    best_base = MODELS[best_name]
    # Reset to base estimator for tuning
    best_model = tune_model(best_name, best_base, X_train_scaled, y_train)
    best_model.fit(X_train_scaled, y_train)

    # Final evaluation after tuning
    final_preds = best_model.predict(X_test_scaled)
    final_r2 = r2_score(y_test, final_preds)
    final_rmse = np.sqrt(mean_squared_error(y_test, final_preds))
    print(f"\n[INFO] Tuned model - R2: {final_r2:.4f} | RMSE: {final_rmse:.4f}")

    # Save artifacts
    os.makedirs("models", exist_ok=True)
    os.makedirs("exports", exist_ok=True)

    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    feature_info = {
        "target": target,
        "features": feature_cols,
        "best_model": best_name,
        "best_r2": float(final_r2),
        "best_rmse": float(final_rmse),
    }
    with open("models/features.json", "w") as f:
        json.dump(feature_info, f, indent=2)

    # Feature importance
    importances = get_feature_importances(best_model, feature_cols)
    importance_df = pd.DataFrame(
        list(importances.items()), columns=["Feature", "Importance"]
    ).sort_values("Importance", ascending=False)
    importance_df.to_csv("exports/feature_importance.csv", index=False)

    # Save model comparison
    results_df.to_csv("exports/model_comparison.csv", index=False)
    print("\n[SUCCESS] Model saved to models/best_model.pkl")
    print("[SUCCESS] Model comparison saved to exports/model_comparison.csv")

    return best_model, scaler, feature_cols, target


if __name__ == "__main__":
    run_training()

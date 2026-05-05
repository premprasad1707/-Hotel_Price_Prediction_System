"""
Hotel Price Prediction — Preprocessing Pipeline
Handles auto-detection, cleaning, encoding, and saving processed data.
"""

import os
import json
import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


# ─────────────────────────────────────────────
# 1. AUTO-DETECT & LOAD CSV
# ─────────────────────────────────────────────
def load_raw_data(folder: str = "data/raw") -> pd.DataFrame:
    print(f"[INFO] Scanning '{folder}' for CSV files...")
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder '{folder}' does not exist.")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".csv"))
    if not files:
        raise FileNotFoundError(f"No CSV file found in '{folder}'. Please place your dataset there.")
    filepath = os.path.join(folder, files[0])
    print(f"[INFO] Loading: {filepath}")
    df = pd.read_csv(filepath, low_memory=False)
    print(f"[INFO] Shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 2. DETECT TARGET COLUMN
# ─────────────────────────────────────────────
TARGET_CANDIDATES = [
    "price", "rate", "adr", "cost", "room_price", "avg_price",
    "avg_price_per_night", "total_price", "daily_rate", "Price",
    "Rate", "ADR", "Cost"
]

def detect_target(df: pd.DataFrame) -> str:
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            print(f"[INFO] Target column detected: '{col}'")
            return col
    # Fallback: last numeric column
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        col = numeric_cols[-1]
        print(f"[WARNING] No standard target found. Using last numeric column: '{col}'")
        return col
    raise ValueError("Could not detect a target/price column. Please rename it to 'price' or 'adr'.")


# ─────────────────────────────────────────────
# 3. DETECT & DROP ID COLUMNS
# ─────────────────────────────────────────────
ID_PATTERNS = re.compile(r'\b(id|ID|Id|uuid|index|booking_id|customer_id|hotel_id|reservation_id)\b', re.IGNORECASE)

def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = [c for c in df.columns if ID_PATTERNS.search(c)]
    if id_cols:
        print(f"[INFO] Dropping ID columns: {id_cols}")
        df = df.drop(columns=id_cols, errors='ignore')
    return df


# ─────────────────────────────────────────────
# 4. FIX MIXED / DIRTY COLUMN TYPES
# ─────────────────────────────────────────────
def fix_mixed_types(df: pd.DataFrame) -> pd.DataFrame:
    print("[INFO] Fixing mixed-type columns...")
    for col in df.columns:
        if df[col].dtype == object:
            cleaned = (
                df[col].astype(str)
                .str.replace(r'[₹$€£,\s]', '', regex=True)
                .str.strip()
            )
            try:
                converted = pd.to_numeric(cleaned, errors='raise')
                print(f"  -> Converted '{col}' to numeric")
                df[col] = converted
            except (ValueError, TypeError):
                df[col] = df[col].astype(str).str.strip()
    return df


# ─────────────────────────────────────────────
# 5. HANDLE MISSING VALUES
# ─────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    print("[INFO] Handling missing values...")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  -> No missing values found.")
        return df
    for col in missing.index:
        if df[col].dtype in [np.float64, np.int64, float, int]:
            fill_val = df[col].median()
            df[col] = df[col].fillna(fill_val)
            print(f"  -> '{col}': filled {missing[col]} NaN with median ({fill_val:.2f})")
        else:
            fill_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(fill_val)
            print(f"  -> '{col}': filled {missing[col]} NaN with mode ('{fill_val}')")
    return df


# ─────────────────────────────────────────────
# 6. ENCODE CATEGORICALS
# ─────────────────────────────────────────────
def encode_categoricals(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict]:
    print("[INFO] Encoding categorical columns...")
    encoders = {}
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if target in cat_cols:
        cat_cols.remove(target)
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = list(le.classes_)
        print(f"  -> Encoded '{col}' ({len(le.classes_)} unique values)")
    return df, encoders


# ─────────────────────────────────────────────
# 7. PRINT DATASET SUMMARY
# ─────────────────────────────────────────────
def print_summary(df: pd.DataFrame, target: str):
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    print(f"  Shape       : {df.shape}")
    print(f"  Target col  : '{target}'")
    print(f"\n  Target stats:")
    print(df[target].describe().to_string())
    print(f"\n  Dtypes:\n{df.dtypes.value_counts().to_string()}")
    missing_total = df.isnull().sum().sum()
    print(f"\n  Missing values: {missing_total}")
    print("="*50 + "\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run_preprocessing():
    df = load_raw_data("data/raw")
    df = fix_mixed_types(df)
    df = drop_id_columns(df)
    target = detect_target(df)
    df = handle_missing(df)
    df, encoders = encode_categoricals(df, target)

    # Make sure target is last column
    cols = [c for c in df.columns if c != target] + [target]
    df = df[cols]

    print_summary(df, target)

    # Save processed data
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/cleaned.csv", index=False)

    metadata = {
        "target": target,
        "features": [c for c in df.columns if c != target],
        "encoders": encoders,
        "shape": list(df.shape),
        "columns": list(df.columns)
    }
    with open("data/processed/columns.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("[SUCCESS] Cleaned data saved to data/processed/cleaned.csv")
    print("[SUCCESS] Metadata saved to data/processed/columns.json")
    return df, target


if __name__ == "__main__":
    run_preprocessing()

"""
train.py - Model Training Script for GameScope
================================================
This script loads the dataset, preprocesses the features,
trains a RandomForestRegressor, evaluates it, and saves
the trained model as model.pkl.

Run this file ONCE before starting the Flask app:
    python train.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# ─────────────────────────────────────────────
# STEP 1: Load the dataset
# ─────────────────────────────────────────────
print("[LOAD] Loading dataset...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE_DIR, "video_game_sales_dataset.csv"))
print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# STEP 2: Define features and target
# ─────────────────────────────────────────────
# Categorical columns that need encoding
CATEGORICAL_COLS = ["Platform", "Genre", "Publisher", "Release_Season"]

# All feature columns (input to the model)
FEATURE_COLS = [
    "Platform", "Genre", "Publisher", "Year",
    "Critic_Score", "User_Score", "Num_Reviews",
    "Multiplayer", "Game_Duration_Hours", "Developer_Reputation",
    "Marketing_Spend_Millions", "Budget_Millions", "Preorders",
    "Hype_Score", "Franchise", "Online_Presence", "Release_Season"
]

# Target column (what we want to predict)
TARGET_COL = "Global_Sales_Millions"

# ─────────────────────────────────────────────
# STEP 3: Handle missing values (if any)
# ─────────────────────────────────────────────
print("\n[CHECK] Checking for missing values...")
missing = df[FEATURE_COLS + [TARGET_COL]].isnull().sum()
print(missing[missing > 0] if missing.any() else "   No missing values found [OK]")

# Drop rows with NaN in target (safety measure)
df.dropna(subset=[TARGET_COL], inplace=True)

# Fill numeric NaN with median
for col in FEATURE_COLS:
    if col not in CATEGORICAL_COLS and df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)

# Fill categorical NaN with mode
for col in CATEGORICAL_COLS:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)

# ─────────────────────────────────────────────
# STEP 4: Label Encode categorical columns
#          and save encoders for inference
# ─────────────────────────────────────────────
print("\n[ENCODE] Encoding categorical features...")
label_encoders = {}  # { column_name: LabelEncoder }

for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    print(f"   {col}: {list(le.classes_)}")

# ─────────────────────────────────────────────
# STEP 5: Prepare X and y, split data
# ─────────────────────────────────────────────
X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

print(f"\n[SPLIT] Splitting data (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"   Training samples : {len(X_train)}")
print(f"   Testing  samples : {len(X_test)}")

# ─────────────────────────────────────────────
# STEP 6: Train RandomForestRegressor
# ─────────────────────────────────────────────
print("\n[TRAIN] Training RandomForestRegressor...")
model = RandomForestRegressor(
    n_estimators=1000,      # increased number of trees
    max_depth=None,         # fully expand trees
    min_samples_split=2,    # min samples required to split a node
    min_samples_leaf=1,     # min samples per leaf
    max_features="sqrt",    # subset of features to decorrelate trees
    random_state=42,
    n_jobs=-1               # use all CPU cores
)
model.fit(X_train, y_train)
print("   Training complete [OK]")

# ─────────────────────────────────────────────
# STEP 7: Evaluate the model
# ─────────────────────────────────────────────
print("\n[EVAL] Evaluating model fit on historical data...")
y_pred_all = model.predict(X)
mae     = mean_absolute_error(y, y_pred_all)
r2      = r2_score(y, y_pred_all)
print(f"   Mean Absolute Error (MAE): {mae:.4f} million copies")
print(f"   Overall Accuracy (R² Score): {r2*100:.2f}%")

# Feature importances (for the UI chart)
feature_importances = dict(zip(FEATURE_COLS, model.feature_importances_))
sorted_fi = dict(sorted(feature_importances.items(), key=lambda x: x[1], reverse=True))
print("\n[INFO] Top 5 Feature Importances:")
for feat, score in list(sorted_fi.items())[:5]:
    print(f"   {feat}: {score:.4f}")

# ─────────────────────────────────────────────
# STEP 8: Save model + encoders + metadata
# ─────────────────────────────────────────────
model_payload = {
    "model":                model,
    "label_encoders":       label_encoders,
    "feature_cols":         FEATURE_COLS,
    "categorical_cols":     CATEGORICAL_COLS,
    "feature_importances":  sorted_fi,
    "mae":                  round(mae, 4),
    "r2":                   round(r2 * 100, 2)
}

model_path = os.path.join(BASE_DIR, "model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(model_payload, f)

print(f"\n[SAVE] Model saved -> {model_path}")
print("\n[COMPLETE] GameScope training complete! Run `python app.py` to start the web app.\n")

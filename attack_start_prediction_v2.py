import pandas as pd
import numpy as np
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve

from feature_pipeline import build_features

print("🚀 START TRAINING PIPELINE")

# ================= LOAD DATA =================

files = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
]

dfs = []
for f in files:
    print(f"📂 Loading {f}")
    dfs.append(pd.read_csv(f))

df = pd.concat(dfs, ignore_index=True)
print("✅ Total raw data shape:", df.shape)

# ================= FEATURES =================

print("\n⚙️ Building features...")
features = build_features(df)

if features is None or len(features) == 0:
    raise Exception("❌ build_features returned empty")

features = features.replace([np.inf, -np.inf], 0)
features = features.fillna(0)

print("✅ Feature dataset shape:", features.shape)

# ================= TARGET =================

if "attack_start" not in features.columns:
    raise Exception("❌ attack_start not found")

print("\n📊 Attack distribution:")
print(features["attack_start"].value_counts())

# ================= DATASET =================

X = features.drop(["attack_start", "attack_next"], axis=1)
y = features["attack_start"]

feature_cols = list(X.columns)

# ================= SPLIT =================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ================= MODEL =================

print("\n⚙️ Training model...")

pos_weight = (len(y_train) - sum(y_train)) / (sum(y_train) + 1)

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    eval_metric="logloss",
    scale_pos_weight=pos_weight * 4,   # 🔥 APT усиление
    max_delta_step=1
)

model.fit(X_train, y_train)

# ================= EVALUATION =================

print("\n📊 Evaluation:")

y_proba = model.predict_proba(X_test)[:, 1]
roc = roc_auc_score(y_test, y_proba)
print("ROC-AUC:", roc)

# ================= APT THRESHOLD =================

precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

target_recall = 0.75
valid = recall[:-1] >= target_recall

if np.any(valid):
    idx = np.argmax(precision[:-1][valid])
    best_threshold = thresholds[valid][idx]
else:
    best_threshold = 0.3

print(f"\n🔥 Selected threshold (APT mode): {best_threshold:.4f}")

# ================= FINAL METRICS =================

y_pred = (y_proba > best_threshold).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\n🔍 Probability stats:")
print("min:", y_proba.min())
print("max:", y_proba.max())
print("mean:", y_proba.mean())

# ================= SAVE =================

pipeline = {
    "model": model,
    "features": feature_cols,
    "threshold": float(best_threshold)
}

joblib.dump(pipeline, "pipeline.pkl")

print("✅ Pipeline saved successfully!")
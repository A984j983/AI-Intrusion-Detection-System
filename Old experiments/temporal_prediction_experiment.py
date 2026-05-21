import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

print("Loading datasets...")

# ================= LOAD DATA =================

df_normal = pd.read_csv("Tuesday-WorkingHours.pcap_ISCX.csv")
df_attack = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

df = pd.concat([df_normal, df_attack])

df.columns = df.columns.str.strip()

df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

df = df.select_dtypes(include=["int64","float64"])

df.replace([np.inf,-np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

df = df.sample(n=200000, random_state=42).reset_index(drop=True)

print("Dataset shape:", df.shape)

# ================= TEMPORAL WINDOWS =================

window_size = 200

df["time_bin"] = df.index // window_size

grouped = df.groupby("time_bin")

# статистика окна
features_mean = grouped.mean()
features_std = grouped.std().add_suffix("_std")

features = pd.concat([features_mean, features_std], axis=1)

attack_ratio = grouped["target"].mean()

features["attack_window"] = (attack_ratio > 0.2).astype(int)

# ================= PREDICTION HORIZON =================

prediction_horizon = 5

features["future_attack"] = features["attack_window"].shift(-prediction_horizon)

features.dropna(inplace=True)

print("Temporal dataset:", features.shape)

print("\nClass distribution:")
print(features["future_attack"].value_counts())

# ================= DATA =================

X = features.drop(["future_attack"], axis=1)
y = features["future_attack"]

# ================= BALANCED TRAINING =================

attack = features[features["future_attack"] == 1]
normal = features[features["future_attack"] == 0]

min_size = min(len(attack), len(normal))

attack_sample = attack.sample(min_size, random_state=42)
normal_sample = normal.sample(min_size, random_state=42)

balanced = pd.concat([attack_sample, normal_sample])

X = balanced.drop(["future_attack"], axis=1)
y = balanced["future_attack"]

# ================= SPLIT =================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# ================= MODEL =================

print("\nTraining model...")

model = XGBClassifier(
    n_estimators=120,
    max_depth=6,
    learning_rate=0.07,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# ================= PREDICT =================

print("\nPredicting...")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

print("\nClassification report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_proba))

print("\nPrediction horizon:", prediction_horizon, "windows")
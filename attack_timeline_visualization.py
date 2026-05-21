import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

print("Loading dataset...")

# ================= LOAD DATA =================

df_tuesday = pd.read_csv("Tuesday-WorkingHours.pcap_ISCX.csv")
df_wednesday = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

df = pd.concat([df_tuesday, df_wednesday])

df.columns = df.columns.str.strip()

# binary target
df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# numeric only
df = df.select_dtypes(include=["int64", "float64"])

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# берём часть датасета для скорости
df = df.head(200000).reset_index(drop=True)

print("Dataset shape:", df.shape)

# ================= TEMPORAL WINDOWS =================

window_size = 200

print("Creating temporal windows...")

df["window"] = df.index // window_size

grouped = df.groupby("window")

# window statistics
features_mean = grouped.mean()
features_std = grouped.std().add_suffix("_std")

features = pd.concat([features_mean, features_std], axis=1)

# убрать target чтобы избежать leakage
features.drop(columns=["target"], inplace=True, errors="ignore")
features.drop(columns=["target_std"], inplace=True, errors="ignore")

# attack ratio
attack_ratio = grouped["target"].mean()

features["attack_window"] = (attack_ratio > 0.2).astype(int)

# attack start
features["attack_next"] = features["attack_window"].shift(-1)

features["attack_start"] = (
    (features["attack_next"] == 1) &
    (features["attack_window"] == 0)
).astype(int)

features.dropna(inplace=True)

print("Temporal dataset shape:", features.shape)

# ================= DATASET =================

X = features.drop(["attack_start", "attack_next"], axis=1)
y = features["attack_start"]

print("Training model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.07,
    n_jobs=-1,
    eval_metric="logloss"
)

model.fit(X, y)

# prediction probabilities
proba = model.predict_proba(X)[:, 1]

# ================= TIMELINE VISUALIZATION =================

print("Plotting attack timeline...")

timeline_size = 200

proba_plot = proba[:timeline_size]
y_plot = y.values[:timeline_size]

attack_starts = np.where(y_plot == 1)[0]

plt.figure(figsize=(14,6))

plt.plot(proba_plot, label="Attack probability", linewidth=2)

plt.scatter(
    attack_starts,
    proba_plot[attack_starts],
    color="red",
    label="Attack start",
    zorder=5
)

plt.title("Attack Timeline Prediction")
plt.xlabel("Temporal Window")
plt.ylabel("Attack Probability")

plt.legend()
plt.grid()

plt.show()
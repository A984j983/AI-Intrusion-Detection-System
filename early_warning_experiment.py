import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

print("Loading dataset...")

df_tuesday = pd.read_csv("Tuesday-WorkingHours.pcap_ISCX.csv")
df_wednesday = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

df = pd.concat([df_tuesday, df_wednesday])

df.columns = df.columns.str.strip()

df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

df = df.select_dtypes(include=["int64","float64"])

df.replace([np.inf,-np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

df = df.head(200000).reset_index(drop=True)

print("Dataset shape:", df.shape)

# ================= TEMPORAL WINDOWS =================

window_size = 200

df["window"] = df.index // window_size

grouped = df.groupby("window")

features_mean = grouped.mean()
features_std = grouped.std().add_suffix("_std")

features = pd.concat([features_mean, features_std], axis=1)

features.drop(columns=["target"], inplace=True, errors="ignore")
features.drop(columns=["target_std"], inplace=True, errors="ignore")

attack_ratio = grouped["target"].mean()

features["attack_window"] = (attack_ratio > 0.2).astype(int)

print("Temporal dataset:", features.shape)

# ================= EARLY WARNING TARGETS =================

horizons = [1,3,5]

results = []

for h in horizons:

    print("\nEvaluating horizon:", h)

    features["future_attack"] = features["attack_window"].shift(-h)

    data = features.dropna()

    X = data.drop(["future_attack"], axis=1)
    y = data["future_attack"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.07,
        n_jobs=-1,
        eval_metric="logloss"
    )

    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:,1]

    roc = roc_auc_score(y_test, y_proba)

    print("ROC-AUC:", roc)

    results.append(roc)

# ================= PLOT RESULTS =================

plt.figure(figsize=(8,5))

plt.plot(horizons, results, marker="o")

plt.xlabel("Prediction Horizon (windows)")
plt.ylabel("ROC-AUC")

plt.title("Early Warning Attack Prediction")

plt.grid()

plt.show()
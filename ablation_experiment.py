import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

print("Loading processed datasets...")

# =====================================================
# LOAD CICIDS
# =====================================================

df = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df.columns = df.columns.str.strip()

df["target"] = (df["Label"] != "BENIGN").astype(int)

df["duration"] = df["Flow Duration"]
df["bytes"] = df["Total Length of Fwd Packets"] + df["Total Length of Bwd Packets"]
df["packets"] = df["Total Fwd Packets"] + df["Total Backward Packets"]
df["packet_size"] = df["bytes"] / (df["packets"] + 1)
df["packet_rate"] = df["packets"] / (df["duration"] + 1)

df = df[[
"duration",
"bytes",
"packets",
"packet_size",
"packet_rate",
"target"
]]

df.replace([np.inf,-np.inf],np.nan,inplace=True)
df.dropna(inplace=True)

df = df.sample(200000, random_state=42)

X = df.drop("target", axis=1)
y = df["target"]

# =====================================================
# BASE MODEL
# =====================================================

model = XGBClassifier(
    n_estimators=120,
    max_depth=5,
    learning_rate=0.1,
    n_jobs=-1
)

model.fit(X,y)

y_pred = model.predict_proba(X)[:,1]

baseline_auc = roc_auc_score(y,y_pred)

print("\nBaseline ROC-AUC:", baseline_auc)

# =====================================================
# ABLATION TEST
# =====================================================

features = list(X.columns)

results = []

for f in features:

    print("\nRemoving feature:", f)

    X_temp = X.drop(columns=[f])

    model = XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.1,
        n_jobs=-1
    )

    model.fit(X_temp,y)

    y_pred = model.predict_proba(X_temp)[:,1]

    auc = roc_auc_score(y,y_pred)

    print("ROC-AUC:", auc)

    results.append((f,auc))

# =====================================================
# RESULTS
# =====================================================

print("\n=== Ablation Results ===")

for r in results:
    print("Without", r[0], "→ ROC-AUC:", r[1])
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

print("Loading CICIDS dataset...")

# ===============================
# LOAD CICIDS
# ===============================

df = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df.columns = df.columns.str.strip()

df["target"] = (df["Label"] != "BENIGN").astype(int)

df["duration"] = df["Flow Duration"]
df["bytes"] = df["Total Length of Fwd Packets"] + df["Total Length of Bwd Packets"]
df["packets"] = df["Total Fwd Packets"] + df["Total Backward Packets"]

df["packet_size"] = df["bytes"] / (df["packets"] + 1)
df["packet_rate"] = df["packets"] / (df["duration"] + 1)

df = df[
[
"duration",
"bytes",
"packets",
"packet_size",
"packet_rate",
"target"
]
]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

df = df.sample(200000, random_state=42)

X_train = df.drop("target", axis=1)
y_train = df["target"]

print("CICIDS processed:", X_train.shape)


# ===============================
# LOAD UNSW
# ===============================

print("\nLoading UNSW dataset...")

unsw1 = pd.read_csv("UNSW-NB15_1.csv", header=None)
unsw2 = pd.read_csv("UNSW-NB15_2.csv", header=None)

df_unsw = pd.concat([unsw1, unsw2], axis=0)

columns = [
"srcip","sport","dstip","dsport","proto","state","dur","sbytes","dbytes",
"sttl","dttl","sloss","dloss","service","Sload","Dload","Spkts","Dpkts",
"swin","dwin","stcpb","dtcpb","smeansz","dmeansz","trans_depth",
"res_bdy_len","Sjit","Djit","Stime","Ltime","Sintpkt","Dintpkt",
"tcprtt","synack","ackdat","is_sm_ips_ports","ct_state_ttl",
"ct_flw_http_mthd","is_ftp_login","ct_ftp_cmd","ct_srv_src",
"ct_srv_dst","ct_dst_ltm","ct_src_ltm","ct_src_dport_ltm",
"ct_dst_sport_ltm","ct_dst_src_ltm","attack_cat","label"
]

df_unsw.columns = columns

df_unsw["target"] = df_unsw["label"].astype(int)

# universal features

df_unsw["duration"] = df_unsw["dur"]
df_unsw["bytes"] = df_unsw["sbytes"] + df_unsw["dbytes"]
df_unsw["packets"] = df_unsw["Spkts"] + df_unsw["Dpkts"]

df_unsw["packet_size"] = df_unsw["bytes"] / (df_unsw["packets"] + 1)
df_unsw["packet_rate"] = df_unsw["packets"] / (df_unsw["duration"] + 1)

df_unsw = df_unsw[
[
"duration",
"bytes",
"packets",
"packet_size",
"packet_rate",
"target"
]
]

df_unsw.replace([np.inf, -np.inf], np.nan, inplace=True)
df_unsw.dropna(inplace=True)

df_unsw = df_unsw.sample(200000, random_state=42)

X_test = df_unsw.drop("target", axis=1)
y_test = df_unsw["target"]

print("UNSW processed:", X_test.shape)


# ===============================
# BASELINE MODEL
# ===============================

print("\nTraining baseline model...")

model = XGBClassifier(
    n_estimators=120,
    max_depth=5,
    learning_rate=0.1,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred = model.predict_proba(X_test)[:,1]

baseline_auc = roc_auc_score(y_test, y_pred)

print("\nBaseline ROC-AUC:", baseline_auc)


# ===============================
# CROSS DATASET ABLATION
# ===============================

features = list(X_train.columns)

results = []

for f in features:

    print("\nRemoving feature:", f)

    X_train_temp = X_train.drop(columns=[f])
    X_test_temp = X_test.drop(columns=[f])

    model = XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.1,
        n_jobs=-1
    )

    model.fit(X_train_temp, y_train)

    y_pred = model.predict_proba(X_test_temp)[:,1]

    auc = roc_auc_score(y_test, y_pred)

    print("ROC-AUC:", auc)

    results.append((f, auc))


# ===============================
# RESULTS
# ===============================

print("\n=== Cross-Dataset Ablation Results ===")

for r in results:
    print("Without", r[0], "→ ROC-AUC:", r[1])
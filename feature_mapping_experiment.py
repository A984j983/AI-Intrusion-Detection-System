import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

# =====================================================
# 1. LOAD CICIDS
# =====================================================

print("Loading CICIDS dataset...")

df = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

# убрать пробелы
df.columns = df.columns.str.strip()

# target
df["target"] = (df["Label"] != "BENIGN").astype(int)

# -----------------------------------------------------
# UNIVERSAL FEATURES FOR CICIDS
# -----------------------------------------------------

df["duration"] = df["Flow Duration"]

df["bytes"] = (
    df["Total Length of Fwd Packets"] +
    df["Total Length of Bwd Packets"]
)

df["packets"] = (
    df["Total Fwd Packets"] +
    df["Total Backward Packets"]
)

df["packet_size"] = df["bytes"] / (df["packets"] + 1)

df["packet_rate"] = df["packets"] / (df["duration"] + 1)

df_cicids = df[[
    "duration",
    "bytes",
    "packets",
    "packet_size",
    "packet_rate",
    "target"
]]

df_cicids.replace([np.inf, -np.inf], np.nan, inplace=True)
df_cicids.dropna(inplace=True)

df_cicids = df_cicids.sample(200000, random_state=42)

print("CICIDS processed:", df_cicids.shape)


# =====================================================
# 2. LOAD UNSW
# =====================================================

print("\nLoading UNSW dataset...")

unsw1 = pd.read_csv("UNSW-NB15_1.csv", header=None)
unsw2 = pd.read_csv("UNSW-NB15_2.csv", header=None)

df_unsw = pd.concat([unsw1, unsw2], axis=0)

unsw_columns = [
"srcip","sport","dstip","dsport","proto","state","dur","sbytes","dbytes",
"sttl","dttl","sloss","dloss","service","Sload","Dload","Spkts","Dpkts",
"swin","dwin","stcpb","dtcpb","smeansz","dmeansz","trans_depth",
"res_bdy_len","Sjit","Djit","Stime","Ltime","Sintpkt","Dintpkt",
"tcprtt","synack","ackdat","is_sm_ips_ports","ct_state_ttl",
"ct_flw_http_mthd","is_ftp_login","ct_ftp_cmd","ct_srv_src",
"ct_srv_dst","ct_dst_ltm","ct_src_ltm","ct_src_dport_ltm",
"ct_dst_sport_ltm","ct_dst_src_ltm","attack_cat","label"
]

df_unsw.columns = unsw_columns

# target
df_unsw["target"] = df_unsw["label"].astype(int)

# -----------------------------------------------------
# UNIVERSAL FEATURES FOR UNSW
# -----------------------------------------------------

df_unsw["duration"] = df_unsw["dur"]

df_unsw["bytes"] = df_unsw["sbytes"] + df_unsw["dbytes"]

df_unsw["packets"] = df_unsw["Spkts"] + df_unsw["Dpkts"]

df_unsw["packet_size"] = df_unsw["bytes"] / (df_unsw["packets"] + 1)

df_unsw["packet_rate"] = df_unsw["packets"] / (df_unsw["duration"] + 1)

df_unsw = df_unsw[[
    "duration",
    "bytes",
    "packets",
    "packet_size",
    "packet_rate",
    "target"
]]

df_unsw.replace([np.inf, -np.inf], np.nan, inplace=True)
df_unsw.dropna(inplace=True)

df_unsw = df_unsw.sample(200000, random_state=42)

print("UNSW processed:", df_unsw.shape)


# =====================================================
# 3. TRAIN MODEL ON CICIDS
# =====================================================

print("\nTraining model on CICIDS...")

X_train = df_cicids.drop("target", axis=1)
y_train = df_cicids["target"]

model = XGBClassifier(
    n_estimators=120,
    max_depth=5,
    learning_rate=0.1,
    n_jobs=-1
)

model.fit(X_train, y_train)


# =====================================================
# 4. TEST ON UNSW
# =====================================================

print("\nTesting on UNSW dataset...")

X_test = df_unsw.drop("target", axis=1)
y_test = df_unsw["target"]

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_proba))


# =====================================================
# 5. FEATURE IMPORTANCE
# =====================================================

print("\nFeature importance:")

features = X_train.columns
importances = model.feature_importances_

for f, i in zip(features, importances):
    print(f"{f} : {round(i,4)}")
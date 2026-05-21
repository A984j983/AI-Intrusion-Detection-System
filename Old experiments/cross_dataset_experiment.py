import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

print("Loading CICIDS (training)...")

# ================= LOAD CICIDS =================

df_wed = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df_fri = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

df_train = pd.concat([df_wed, df_fri], axis=0)

# убрать пробелы
df_train.columns = df_train.columns.str.strip()

# target
df_train["target"] = (df_train["Label"] != "BENIGN").astype(int)

# оставить только numeric
numeric_cols = df_train.select_dtypes(include=["int64", "float64"]).columns
df_train = df_train[numeric_cols]

df_train.replace([np.inf, -np.inf], np.nan, inplace=True)
df_train.dropna(inplace=True)

df_train = df_train.sample(n=200000, random_state=42).reset_index(drop=True)

X_train = df_train.drop("target", axis=1)
y_train = df_train["target"]

print("CICIDS train shape:", X_train.shape)

# ================= TRAIN MODEL =================

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()

scale_pos_weight = neg / pos

model = XGBClassifier(
    n_estimators=40,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    n_jobs=-1,
    eval_metric="logloss"
)

print("Training model...")
model.fit(X_train, y_train)

# ================= LOAD UNSW =================

print("\nLoading UNSW dataset...")

unsw1 = pd.read_csv("UNSW-NB15_1.csv", header=None, low_memory=False)
unsw2 = pd.read_csv("UNSW-NB15_2.csv", header=None, low_memory=False)
unsw3 = pd.read_csv("UNSW-NB15_3.csv", header=None, low_memory=False)
unsw4 = pd.read_csv("UNSW-NB15_4.csv", header=None, low_memory=False)

df_unsw = pd.concat([unsw1, unsw2, unsw3, unsw4], axis=0)

print("UNSW raw shape:", df_unsw.shape)

# ================= UNSW COLUMN NAMES =================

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

# оставить только numeric
numeric_cols_unsw = df_unsw.select_dtypes(include=["int64", "float64"]).columns
df_unsw = df_unsw[numeric_cols_unsw]

df_unsw.replace([np.inf, -np.inf], np.nan, inplace=True)
df_unsw.dropna(inplace=True)

df_unsw = df_unsw.sample(n=200000, random_state=42).reset_index(drop=True)

print("UNSW processed shape:", df_unsw.shape)

# ================= FEATURE SPACE ANALYSIS =================

print("\nComparing feature spaces...")

cicids_features = set(X_train.columns)
unsw_features = set(df_unsw.columns)

common_features = list(cicids_features.intersection(unsw_features))

print("CICIDS features:", len(cicids_features))
print("UNSW features:", len(unsw_features))
print("Common features:", len(common_features))

# ================= HANDLE FEATURE MISMATCH =================

if len(common_features) == 0:

    print("\n⚠ RESULT:")
    print("No common feature space between CICIDS2017 and UNSW-NB15.")
    print("Direct cross-dataset evaluation is impossible.")
    print("This demonstrates feature space incompatibility between IDS datasets.")

    exit()

# ================= CROSS DATASET TEST =================

print("\nRunning cross-dataset evaluation...")

X_unsw = df_unsw[common_features]
y_unsw = df_unsw["target"]

X_train_aligned = X_train[common_features]

model.fit(X_train_aligned, y_train)

y_pred = model.predict(X_unsw)
y_proba = model.predict_proba(X_unsw)[:,1]

print(classification_report(y_unsw, y_pred))
print("ROC-AUC:", roc_auc_score(y_unsw, y_proba))
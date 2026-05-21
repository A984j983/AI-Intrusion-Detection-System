import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("Loading datasets...")

# ========= LOAD =========
df_wed = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df_thu = pd.read_csv("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")
df_fri1 = pd.read_csv("Friday-WorkingHours-Morning.pcap_ISCX.csv")
df_fri2 = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

df_fri = pd.concat([df_fri1, df_fri2], axis=0)

# Clean columns
for df in [df_wed, df_thu, df_fri]:
    df.columns = df.columns.str.strip()
    df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# ========= SAMPLE =========
df_wed = df_wed.sample(n=150000, random_state=42).reset_index(drop=True)
df_thu = df_thu.sample(n=80000, random_state=42).reset_index(drop=True)
df_fri = df_fri.sample(n=150000, random_state=42).reset_index(drop=True)

# ========= PREPROCESS =========
def preprocess(df):
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df_wed = preprocess(df_wed)
df_thu = preprocess(df_thu)
df_fri = preprocess(df_fri)

# ========= MIX TRAIN =========
df_train = pd.concat([df_wed, df_thu], axis=0).reset_index(drop=True)

df_train_num = df_train.select_dtypes(include=["int64", "float64"])
df_fri_num = df_fri.select_dtypes(include=["int64", "float64"])

X_train = df_train_num.drop("target", axis=1)
y_train = df_train_num["target"]

X_test = df_fri_num.drop("target", axis=1)
y_test = df_fri_num["target"]

# ========= IMBALANCE =========
neg = sum(y_train == 0)
pos = sum(y_train == 1)
scale_pos_weight = neg / pos

print("Scale_pos_weight:", scale_pos_weight)

# ========= TRAIN =========
xgb = XGBClassifier(
    n_estimators=40,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    n_jobs=-1,
    eval_metric="logloss"
)

print("\nTraining model...")
xgb.fit(X_train, y_train)

# ========= TEST =========
print("\n=== Evaluation on Friday ===")
y_pred = xgb.predict(X_test)
y_proba = xgb.predict_proba(X_test)[:, 1]

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
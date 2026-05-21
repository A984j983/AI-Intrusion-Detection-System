import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("Loading datasets...")

# ========= LOAD DATA =========
df_train = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df_thursday = pd.read_csv("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")
df_friday1 = pd.read_csv("Friday-WorkingHours-Morning.pcap_ISCX.csv")
df_friday2 = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

df_friday = pd.concat([df_friday1, df_friday2], axis=0)

# Clean column names
for df in [df_train, df_thursday, df_friday]:
    df.columns = df.columns.str.strip()

# Binary target
for df in [df_train, df_thursday, df_friday]:
    df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# ========= SAMPLE + RESET INDEX =========
df_train = df_train.sample(n=200000, random_state=42).reset_index(drop=True)
df_thursday = df_thursday.sample(n=100000, random_state=42).reset_index(drop=True)
df_friday = df_friday.sample(n=150000, random_state=42).reset_index(drop=True)

print("Train:", df_train.shape)
print("Thursday:", df_thursday.shape)
print("Friday:", df_friday.shape)

# ========= PREPROCESS =========
def preprocess(df):
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df_train = preprocess(df_train)
df_thursday = preprocess(df_thursday)
df_friday = preprocess(df_friday)

# ========= NUMERIC VERSION =========
df_train_num = df_train.select_dtypes(include=["int64", "float64"])
df_thu_num = df_thursday.select_dtypes(include=["int64", "float64"])
df_fri_num = df_friday.select_dtypes(include=["int64", "float64"])

# ========= SPLIT =========
X_train = df_train_num.drop("target", axis=1)
y_train = df_train_num["target"]

X_thu = df_thu_num.drop("target", axis=1)
y_thu = df_thu_num["target"]

X_fri = df_fri_num.drop("target", axis=1)
y_fri = df_fri_num["target"]

# ========= HANDLE IMBALANCE =========
neg = sum(y_train == 0)
pos = sum(y_train == 1)
scale_pos_weight = neg / pos

print("Scale_pos_weight:", scale_pos_weight)

# ========= TRAIN MODEL =========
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

# ========= EVALUATE THURSDAY =========
print("\n=== Evaluation on Thursday ===")
y_pred_thu = xgb.predict(X_thu)
y_proba_thu = xgb.predict_proba(X_thu)[:, 1]

print(confusion_matrix(y_thu, y_pred_thu))
print(classification_report(y_thu, y_pred_thu))
print("ROC-AUC:", roc_auc_score(y_thu, y_proba_thu))

# ========= EVALUATE FRIDAY =========
print("\n=== Evaluation on Friday ===")
y_pred_fri = xgb.predict(X_fri)
y_proba_fri = xgb.predict_proba(X_fri)[:, 1]

print(confusion_matrix(y_fri, y_pred_fri))
print(classification_report(y_fri, y_pred_fri))
print("ROC-AUC:", roc_auc_score(y_fri, y_proba_fri))

# ========= ERROR ANALYSIS =========
print("\n=== Error Analysis (Friday) ===")

df_fri_eval = df_friday.copy()
df_fri_eval["prediction"] = y_pred_fri

false_negatives = df_fri_eval[
    (df_fri_eval["target"] == 1) &
    (df_fri_eval["prediction"] == 0)
]

false_positives = df_fri_eval[
    (df_fri_eval["target"] == 0) &
    (df_fri_eval["prediction"] == 1)
]

print("False Negatives:", len(false_negatives))
print("False Positives:", len(false_positives))

print("\nMost common attack labels among False Negatives:")
print(false_negatives["Label"].value_counts().head())
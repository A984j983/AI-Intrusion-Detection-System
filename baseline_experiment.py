import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score
)
from sklearn.preprocessing import StandardScaler

print("Loading datasets...")

# ================= LOAD DATA =================
df_train = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df_test1 = pd.read_csv("Friday-WorkingHours-Morning.pcap_ISCX.csv")
df_test2 = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

df_test = pd.concat([df_test1, df_test2], axis=0)

# Clean column names
df_train.columns = df_train.columns.str.strip()
df_test.columns = df_test.columns.str.strip()

# Binary target
df_train["target"] = df_train["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)
df_test["target"] = df_test["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# Keep numeric only
df_train = df_train.select_dtypes(include=["int64", "float64"])
df_test = df_test.select_dtypes(include=["int64", "float64"])

# Replace infinity
df_train.replace([np.inf, -np.inf], np.nan, inplace=True)
df_test.replace([np.inf, -np.inf], np.nan, inplace=True)

df_train.dropna(inplace=True)
df_test.dropna(inplace=True)

# ================= SPEED OPTIMIZATION =================
# Берём подвыборку для ускорения (можешь изменить размер)
df_train = df_train.sample(n=200000, random_state=42)
df_test = df_test.sample(n=150000, random_state=42)

print("Train shape:", df_train.shape)
print("Test shape:", df_test.shape)

X_train = df_train.drop("target", axis=1)
y_train = df_train["target"]

X_test = df_test.drop("target", axis=1)
y_test = df_test["target"]

# ================= XGBOOST =================

print("\nTraining Fast XGBoost...")

xgb = XGBClassifier(
    n_estimators=30,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

y_pred = xgb.predict(X_test)
y_proba = xgb.predict_proba(X_test)[:, 1]

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("\nROC-AUC:", roc_auc_score(y_test, y_proba))

# ================= FAST THRESHOLD SEARCH =================

best_f1 = 0
best_threshold = 0.5

for t in np.linspace(0.01, 0.99, 50):
    y_pred_temp = (y_proba >= t).astype(int)
    f1_temp = f1_score(y_test, y_pred_temp)
    if f1_temp > best_f1:
        best_f1 = f1_temp
        best_threshold = t

print("\nBest threshold:", best_threshold)
print("Best F1-score:", best_f1)

# ================= ROC CURVE =================

fpr, tpr, _ = roc_curve(y_test, y_proba)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost")
plt.savefig("roc_curve.png")
plt.close()

# ================= FEATURE IMPORTANCE =================

importances = xgb.feature_importances_

feature_importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": importances
}).sort_values(by="importance", ascending=False)

top_features = feature_importance_df.head(10)

print("\nTop 10 Most Important Features:")
print(top_features)

plt.figure()
plt.barh(top_features["feature"], top_features["importance"])
plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("\nGraphs saved as roc_curve.png and feature_importance.png")
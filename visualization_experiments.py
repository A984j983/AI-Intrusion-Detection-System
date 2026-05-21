import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Loading dataset...")

# ==============================
# LOAD DATA
# ==============================

df = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

df.columns = df.columns.str.strip()

df["target"] = (df["Label"] != "BENIGN").astype(int)

# numeric only
df = df.select_dtypes(include=["int64","float64"])

df.replace([np.inf,-np.inf],np.nan,inplace=True)
df.dropna(inplace=True)

df = df.sample(200000, random_state=42)

X = df.drop("target", axis=1)
y = df["target"]

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
X,y,test_size=0.3,random_state=42
)

# scaling for logistic
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# MODELS
# ==============================

models = {

"Logistic Regression": LogisticRegression(max_iter=1000),

"Random Forest": RandomForestClassifier(
n_estimators=80,
n_jobs=-1,
random_state=42
),

"XGBoost": XGBClassifier(
n_estimators=80,
max_depth=5,
learning_rate=0.1,
n_jobs=-1
)

}

plt.figure()

best_model = None
best_name = None
best_auc = 0

# ==============================
# ROC CURVES
# ==============================

print("\nTraining models and building ROC curves...")

for name, model in models.items():

    if name == "Logistic Regression":

        model.fit(X_train_scaled, y_train)
        y_proba = model.predict_proba(X_test_scaled)[:,1]

    else:

        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:,1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)

    auc = roc_auc_score(y_test, y_proba)

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    if auc > best_auc:
        best_auc = auc
        best_model = model
        best_name = name

plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.savefig("roc_curves.png", dpi=300)

print("ROC curve saved: roc_curves.png")

# ==============================
# CONFUSION MATRIX
# ==============================

print("\nBuilding confusion matrix...")

if best_name == "Logistic Regression":
    y_pred = best_model.predict(X_test_scaled)
else:
    y_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure()

sns.heatmap(
cm,
annot=True,
fmt="d",
cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix ({best_name})")

plt.savefig("confusion_matrix.png", dpi=300)

print("Confusion matrix saved: confusion_matrix.png")

# ==============================
# FEATURE IMPORTANCE
# ==============================

print("\nBuilding feature importance...")

importances = best_model.feature_importances_

features = X.columns

importance_df = pd.DataFrame({

"feature":features,
"importance":importances

})

importance_df = importance_df.sort_values(
by="importance",
ascending=False
).head(10)

plt.figure()

sns.barplot(
x="importance",
y="feature",
data=importance_df
)

plt.title("Top Feature Importances")

plt.savefig("feature_importance.png", dpi=300)

print("Feature importance saved: feature_importance.png")

print("\nAll figures generated successfully.")
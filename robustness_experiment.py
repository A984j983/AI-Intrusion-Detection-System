import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

print("Loading dataset...")

df = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

df.columns = df.columns.str.strip()

df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

df = df.select_dtypes(include=["int64","float64"])

df.replace([np.inf,-np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

sizes = [50000,100000,200000]

results = []

for s in sizes:

    print("\nTraining with size:", s)

    sample = df.sample(n=s, random_state=42)

    X = sample.drop("target", axis=1)
    y = sample["target"]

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

plt.figure(figsize=(8,5))

plt.plot(sizes, results, marker="o")

plt.xlabel("Training Dataset Size")
plt.ylabel("ROC-AUC")

plt.title("Model Robustness vs Dataset Size")

plt.grid()

plt.show()
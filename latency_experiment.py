import time
import pandas as pd
import numpy as np
from xgboost import XGBClassifier

print("Loading dataset...")

df = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df.columns = df.columns.str.strip()

df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

numeric = df.select_dtypes(include=["int64","float64"])
numeric.replace([np.inf,-np.inf], np.nan, inplace=True)
numeric.dropna(inplace=True)

numeric = numeric.sample(n=50000, random_state=42)

X = numeric.drop("target", axis=1)
y = numeric["target"]

print("Training model...")

model = XGBClassifier(
    n_estimators=40,
    max_depth=5,
    learning_rate=0.1,
    n_jobs=-1,
    eval_metric="logloss"
)

model.fit(X, y)

print("\nMeasuring prediction latency...")

start = time.time()

pred = model.predict(X)

end = time.time()

total_time = end - start
time_per_sample = total_time / len(X)

print("Total prediction time:", total_time)
print("Time per flow:", time_per_sample)
print("Flows per second:", 1 / time_per_sample)
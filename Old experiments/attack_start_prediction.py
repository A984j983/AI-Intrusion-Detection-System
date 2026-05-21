import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

print("Loading datasets...")

# ================= LOAD DATA =================

df_tuesday = pd.read_csv("Tuesday-WorkingHours.pcap_ISCX.csv")
df_wednesday = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")

df = pd.concat([df_tuesday, df_wednesday])

# убрать пробелы
df.columns = df.columns.str.strip()

# target
df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

# оставить только numeric
df = df.select_dtypes(include=["int64","float64"])

# очистка
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# IMPORTANT: сохраняем временной порядок
df = df.head(300000).reset_index(drop=True)

print("Dataset shape:", df.shape)

# ================= TEMPORAL WINDOWS =================

window_size = 200

print("\nCreating temporal windows...")

df["window"] = df.index // window_size

grouped = df.groupby("window")

# агрегированные признаки
features_mean = grouped.mean()
features_std = grouped.std().add_suffix("_std")

features = pd.concat([features_mean, features_std], axis=1)

# доля атак
attack_ratio = grouped["target"].mean()

features["attack_window"] = (attack_ratio > 0.2).astype(int)

# ================= ATTACK START =================

print("\nCreating attack start labels...")

features["attack_next"] = features["attack_window"].shift(-1)

features["attack_start"] = (
    (features["attack_next"] == 1) &
    (features["attack_window"] == 0)
).astype(int)

features.dropna(inplace=True)

print("Temporal dataset shape:", features.shape)

print("\nAttack start distribution:")
print(features["attack_start"].value_counts())

# ================= DATASET =================

X = features.drop(["attack_start","attack_next"], axis=1)
y = features["attack_start"]

# ================= BALANCING =================

attack = features[features["attack_start"] == 1]
normal = features[features["attack_start"] == 0]

if len(attack) == 0:
    print("\nNo attack-start events found. Try smaller window_size.")
    exit()

min_size = min(len(attack), len(normal))

attack_sample = attack.sample(min_size, random_state=42)
normal_sample = normal.sample(min_size, random_state=42)

balanced = pd.concat([attack_sample, normal_sample])

X = balanced.drop(["attack_start","attack_next"], axis=1)
y = balanced["attack_start"]

# ================= SPLIT =================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# ================= MODEL =================

print("\nTraining model...")

model = XGBClassifier(
    n_estimators=120,
    max_depth=6,
    learning_rate=0.07,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# ================= PREDICTION =================

print("\nPredicting attack start...")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_proba))

print("\nPrediction task:")
print("Predict the START of an attack (normal → attack transition)")
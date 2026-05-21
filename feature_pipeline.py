import pandas as pd
import numpy as np

def build_features(df, window_size=200):
    """
    Универсальный pipeline:
    CSV → одинаковые фичи (train + inference)
    """

    df = df.copy()
    df.columns = df.columns.str.strip()

    # ===== TARGET =====
    if "Label" in df.columns:
        df["target"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)
    else:
        df["target"] = 0  # если нет Label (для продакшена)

    # ===== NUMERIC =====
    df = df.select_dtypes(include=["int64", "float64"])

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    df = df.reset_index(drop=True)

    # ===== WINDOWS =====
    df["window"] = df.index // window_size
    grouped = df.groupby("window")

    # ===== FEATURES =====
    features_mean = grouped.mean()
    features_std = grouped.std().add_suffix("_std")

    features = pd.concat([features_mean, features_std], axis=1)

    # убрать утечку
    features.drop(columns=["target"], errors="ignore", inplace=True)
    features.drop(columns=["target_std"], errors="ignore", inplace=True)

    # ===== WINDOW LABEL =====
    attack_ratio = grouped["target"].mean()
    features["attack_window"] = (attack_ratio > 0.2).astype(int)

    # ===== ATTACK START =====
    features["attack_next"] = features["attack_window"].shift(-1)
    features["attack_start"] = (
        (features["attack_next"] == 1) &
        (features["attack_window"] == 0)
    ).astype(int)

    # ===== HISTORY =====
    features["attack_prev_1"] = features["attack_window"].shift(1)
    features["attack_prev_2"] = features["attack_window"].shift(2)
    features["attack_prev_3"] = features["attack_window"].shift(3)

    # ===== CLEAN =====
    features.dropna(inplace=True)

    return features
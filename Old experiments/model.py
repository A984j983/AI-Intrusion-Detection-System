import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("Loading data...")

df_wed = pd.read_csv("Wednesday-workingHours.pcap_ISCX.csv")
df_fri_ddos = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

print("Data loaded")

# Объединяем
df = pd.concat([df_wed, df_fri_ddos], axis=0)

print("Initial shape:", df.shape)

# Убираем пробелы в названиях колонок
df.columns = df.columns.str.strip()

# Создаем бинарную цель
df['target'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

print("\nClass distribution:")
print(df['target'].value_counts())

# Оставляем только числовые признаки
df = df.select_dtypes(include=['int64', 'float64'])

# === ВАЖНАЯ ОЧИСТКА ДЛЯ CICIDS ===
# Заменяем infinity на NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Удаляем строки с NaN
df.dropna(inplace=True)

print("\nShape after cleaning:", df.shape)

# Разделяем признаки и цель
X = df.drop('target', axis=1)
y = df['target']

# Делим на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Training model...")

# Обучаем Random Forest
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Предсказание
y_pred = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
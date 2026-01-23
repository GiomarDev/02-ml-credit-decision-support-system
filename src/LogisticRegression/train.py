import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# -----------------------------
# Configuración
# -----------------------------
DATA_DIR = "data"
FILE_NAME = "credit_default.csv"
FILE_PATH = os.path.join(DATA_DIR, FILE_NAME)
URL = "https://github.com/ybifoundation/Dataset/raw/main/Credit%20Default.csv"

# -----------------------------
# Crear carpeta data si no existe
# -----------------------------
os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------------
# Descargar dataset solo si no existe
# -----------------------------
if not os.path.exists(FILE_PATH):
    print("📥 Descargando dataset...")
    df = pd.read_csv(URL)
    df.to_csv(FILE_PATH, index=False)
    print(f"✅ Dataset guardado en: {FILE_PATH}")
else:
    print("📂 Usando dataset local")
    df = pd.read_csv(FILE_PATH)

# -----------------------------
# Features y target
# -----------------------------
X = df.drop("Default", axis=1)
y = df["Default"]

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=0.7,
    random_state=2529,
    stratify=y  # buena práctica en clasificación
)

# -----------------------------
# Modelo
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# Predicciones
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Evaluación
# -----------------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
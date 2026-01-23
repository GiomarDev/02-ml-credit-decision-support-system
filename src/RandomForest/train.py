import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Configuración
# -----------------------------
DATA_DIR = "data"
FILE_PATH = os.path.join(DATA_DIR, "credit_default.csv")

# Umbrales de riesgo (configurables)
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60

# -----------------------------
# Cargar dataset local
# -----------------------------
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"No se encontró el dataset en {FILE_PATH}. Descárgalo primero."
    )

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
    stratify=y
)

# -----------------------------
# Modelo: Random Forest
# (controlado para evitar overfitting)
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=50,
    random_state=2529,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -----------------------------
# Predicciones
# -----------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # Probabilidad de default

# -----------------------------
# Clasificación de riesgo
# -----------------------------
def classify_risk(prob_default):
    if prob_default < LOW_RISK_THRESHOLD:
        return "Bajo Riesgo"
    elif prob_default < HIGH_RISK_THRESHOLD:
        return "Riesgo Medio"
    else:
        return "Alto Riesgo"

risk_category = [classify_risk(p) for p in y_proba]

# -----------------------------
# Evaluación
# -----------------------------
print("📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# Resultados de scoring
# -----------------------------
results = X_test.copy()
results["Probabilidad_Default"] = y_proba
results["Categoria_Riesgo"] = risk_category
results["Default_Real"] = y_test.values

print("\n📌 Ejemplo de resultados (primeros 10):")
print(results.head(10))

# -----------------------------
# Importancia de variables
# (explicabilidad global)
# -----------------------------
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importancia": model.feature_importances_
}).sort_values(by="Importancia", ascending=False)

print("\n🔍 Importancia de variables:")
print(feature_importance)
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Configuración
# -----------------------------
DATA_DIR = "data"
FILE_PATH = os.path.join(DATA_DIR, "credit_default.csv")

# Parámetros del scorecard (configurables)
BASE_SCORE = 600
PDO = 50   # Points to Double the Odds

# Umbrales del score
LOW_RISK_SCORE = 650
HIGH_RISK_SCORE = 500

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
# Escalado (clave para scorecard)
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Modelo: Regresión Logística
# -----------------------------
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

model.fit(X_train_scaled, y_train)

# -----------------------------
# Probabilidad de default
# -----------------------------
y_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = model.predict(X_test_scaled)

# -----------------------------
# Conversión probabilidad → Score
# Fórmula estándar de banca
# -----------------------------
def probability_to_score(prob, base_score=BASE_SCORE, pdo=PDO):
    odds = (1 - prob) / prob
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(1)
    score = offset + factor * np.log(odds)
    return score

scores = probability_to_score(y_proba)

# -----------------------------
# Clasificación de riesgo
# -----------------------------
def classify_risk(score):
    if score >= LOW_RISK_SCORE:
        return "Bajo Riesgo"
    elif score >= HIGH_RISK_SCORE:
        return "Riesgo Medio"
    else:
        return "Alto Riesgo"

risk_category = [classify_risk(s) for s in scores]

# -----------------------------
# Evaluación
# -----------------------------
print("📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# Resultados del scorecard
# -----------------------------
results = X_test.copy()
results["Probabilidad_Default"] = y_proba
results["Credit_Score"] = scores
results["Categoria_Riesgo"] = risk_category
results["Default_Real"] = y_test.values

print("\n📌 Ejemplo de resultados (primeros 10):")
print(results.head(10))

# -----------------------------
# Interpretabilidad:
# Coeficientes del modelo
# -----------------------------
coef_df = pd.DataFrame({
    "Variable": X.columns,
    "Coeficiente": model.coef_[0]
}).sort_values(by="Coeficiente", ascending=False)

print("\n🔍 Coeficientes del modelo (impacto en el riesgo):")
print(coef_df)
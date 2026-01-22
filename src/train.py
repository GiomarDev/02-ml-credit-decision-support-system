import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import pandas as pd
import os

url = "https://github.com/ybifoundation/Dataset/raw/main/Credit%20Default.csv"
os.makedirs("data", exist_ok=True)
# Falta cambiar el DF para que utilice el del path /data/:
df = pd.read_csv(url)
file_path = "data/credit_default.csv"
df.to_csv(file_path, index=False)
print(f"Dataset guardado en: {file_path}")

# Features and target
X = df.drop("Default", axis=1)
y = df["Default"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.7, random_state=2529
)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)


# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
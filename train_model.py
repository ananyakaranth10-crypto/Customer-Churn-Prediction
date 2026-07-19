import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# -----------------------------
# Data Cleaning
# -----------------------------
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# -----------------------------
# Create Tenure Groups
# -----------------------------
# NOTE: label format ("1 - 12") must match the format app.py builds when it
# bins tenure for live prediction requests. A mismatch here silently zeroes
# out the tenure_group feature for every prediction (previous bug).
labels = [f"{i} - {i + 11}" for i in [1, 13, 25, 37, 49, 61]]

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 36, 48, 60, 72],
    labels=labels,
    include_lowest=True,
)

df.drop("tenure", axis=1, inplace=True)

# -----------------------------
# Convert Target
# -----------------------------
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# -----------------------------
# One Hot Encoding
# -----------------------------
X = pd.get_dummies(df.drop("Churn", axis=1))
y = df["Churn"]

# Save training column names (app.py reindexes live requests onto these)
joblib.dump(X.columns.tolist(), "columns.pkl")

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_depth=12,
    min_samples_split=5,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, proba)

print("=" * 40)
print("Model Trained Successfully (Random Forest)")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("ROC-AUC  :", round(auc, 3))
print("-" * 40)
print(classification_report(y_test, pred, target_names=["No Churn", "Churn"]))
print("=" * 40)

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "model.sav")

print("model.sav saved successfully.")
print("columns.pkl saved successfully.")

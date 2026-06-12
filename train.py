import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# Load Dataset
# =========================
df = pd.read_csv("data/temperature_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =========================
# Remove Missing Values
# =========================
df = df.dropna()

# =========================
# Features & Target
# =========================
X = df[["Temperature", "Min", "Max", "Average"]]
y = df["Weather"]

# =========================
# Encode Labels
# =========================
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# =========================
# Train/Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Model
# =========================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

# =========================
# Train
# =========================
model.fit(X_train, y_train)

# =========================
# Predict
# =========================
predictions = model.predict(X_test)

# =========================
# Metrics
# =========================
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# =========================
# Feature Importance
# =========================
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

print("\nFeature Importance:")
print(importance.sort_values("Importance", ascending=False))

# =========================
# Save Model
# =========================
joblib.dump(model, "models/weather_model.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

print("\nModel Saved Successfully!")
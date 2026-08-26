import os
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from evidently import Report, Dataset, DataDefinition, BinaryClassification
from evidently.presets import DataDriftPreset, ClassificationPreset

print("Python interpreter:")
print(sys.executable)

print("\nPandas version:", pd.__version__)
print("NumPy version:", np.__version__)

print("\nLoading dataset...")

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = pd.Series(
    data.target,
    name="target"
)

df = X.copy()
df["target"] = y

print("Dataset loaded successfully!")
print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())

print("\nTarget distribution:")
print(df["target"].value_counts())

reference_data, current_data = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["target"]
)

print("\nReference data shape:", reference_data.shape)
print("Current data shape:", current_data.shape)

print("\nGenerating Data Drift Report...")

drift_report = Report([
    DataDriftPreset()
])
drift_evaluation = drift_report.run(
    current_data,
    reference_data
)

drift_evaluation.save_html(
    "reports/data_drift_report.html"
)

print("Data Drift Report generated successfully!")

feature = "mean radius"

plt.figure(figsize=(8, 5))

plt.hist(
    reference_data[feature],
    bins=20,
    alpha=0.6,
    label="Reference"
)

plt.hist(
    current_data[feature],
    bins=20,
    alpha=0.6,
    label="Current"
)

plt.xlabel(feature)
plt.ylabel("Frequency")
plt.title("Reference vs Current Data")

plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/reference_vs_current.png"
)

plt.show()

print("\nCreating artificial drift...")

drifted_data = current_data.copy()

drifted_data["mean radius"] = (
    drifted_data["mean radius"] * 1.5
)

artificial_drift_report = Report([
    DataDriftPreset()
])

artificial_drift_evaluation = artificial_drift_report.run(
    drifted_data,
    reference_data
)

artificial_drift_evaluation.save_html(
    "reports/artificial_drift_report.html"
)

print("Artificial drift report generated!")
print("\nPreparing data for model training...")

X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Model trained successfully!")

print("\nMaking predictions...")

y_pred = model.predict(X_test)

print("Predictions generated successfully!")

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

print("\nModel Performance")
print("-----------------------")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)
cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png"
)

plt.show()

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(
    importance.head(10)
)
top_features = importance.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Feature Importances")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png"
)

plt.show()

print("\nGenerating Model Performance Report...")

evaluation_data = X_test.copy()

evaluation_data["target"] = y_test.values
evaluation_data["prediction"] = y_pred

evaluation_dataset = Dataset.from_pandas(
    evaluation_data,
    data_definition=DataDefinition(
        classification=[
            BinaryClassification(
                target="target",
                prediction_labels="prediction"
            )
        ]
    )
)

classification_report_evidently = Report([
    ClassificationPreset()
])

classification_evaluation = classification_report_evidently.run(
    evaluation_dataset,
    None
)

classification_evaluation.save_html(
    "reports/model_performance_report.html"
)

print("Model Performance Report saved.")
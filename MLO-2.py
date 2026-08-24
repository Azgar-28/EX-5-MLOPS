import os
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# ----------------------------
# Configure MLflow
# ----------------------------
mlflow.set_tracking_uri("sqlite:///mlflow.db")

print("Tracking URI:", mlflow.get_tracking_uri())

# Create or select experiment
mlflow.set_experiment("Iris_Classification")

# ----------------------------
# Load Dataset
# ----------------------------
iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ----------------------------
# Start MLflow Run
# ----------------------------
with mlflow.start_run():

    # Model Hyperparameters
    n_estimators = 200
    random_state = 42

    # Create Model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )

    # Train Model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # ----------------------------
    # Evaluation Metrics
    # ----------------------------
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    report = classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )

    # ----------------------------
    # Log Parameters
    # ----------------------------
    mlflow.log_param("Dataset", "Iris")
    mlflow.log_param("Algorithm", "RandomForestClassifier")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("train_samples", len(X_train))
    mlflow.log_param("test_samples", len(X_test))

    # ----------------------------
    # Log Metrics
    # ----------------------------
    mlflow.log_metric("Accuracy", accuracy)
    mlflow.log_metric("Precision", precision)
    mlflow.log_metric("Recall", recall)
    mlflow.log_metric("F1_Score", f1)

    # ----------------------------
    # Log Model
    # ----------------------------
    mlflow.sklearn.log_model(
        sk_model=model,
        name="RandomForest_Model"
    )

    # ----------------------------
    # Confusion Matrix
    # ----------------------------
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=iris.target_names
    )

    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.close()

    # Log confusion matrix
    mlflow.log_artifact("confusion_matrix.png")

    # ----------------------------
    # Print Results
    # ----------------------------
    print("\nModel Trained Successfully!")

    print("\nAccuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(report)
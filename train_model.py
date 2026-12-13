"""
Train an Iris flower classifier and save the trained pipeline as iris_model.joblib.

Run:
    python train_model.py
The script uses scikit-learn's built-in Iris dataset, so no CSV download is needed.
"""
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

def main():
    iris = load_iris(as_frame=True)
    X = iris.data[FEATURES]
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Scaling and classification are kept together in one Pipeline.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=iris.target_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save the complete pipeline so the app applies the same scaling.
    joblib.dump(
        {"model": model, "feature_names": FEATURES, "class_names": list(iris.target_names)},
        "iris_model.joblib"
    )
    print("\nSaved iris_model.joblib successfully.")

if __name__ == "__main__":
    main()

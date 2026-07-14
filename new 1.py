from pathlib import Path
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_dataset():
    candidates = [
        Path("data sets/flood"),
        Path("data sets/flood.csv"),
        Path("data sets/flood.tsv"),
        Path("data sets/flood.txt"),
    ]

    for path in candidates:
        if path.exists() and path.is_file():
            if path.suffix.lower() in {".csv", ".txt", ".tsv"}:
                sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
                return pd.read_csv(path, sep=sep)
            if path.suffix.lower() in {".xlsx", ".xls"}:
                return pd.read_excel(path)
            if path.suffix.lower() == "":
                return pd.read_csv(path, sep="\t")

    raise FileNotFoundError("Could not find a flood dataset file in the workspace.")


def train_models(dataset):
    feature_columns = [col for col in dataset.columns if col != "flood"]
    X = dataset[feature_columns].values
    y = dataset["flood"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=10
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        trained_models[name] = {
            "model": model,
            "predictions": y_pred,
            "accuracy": accuracy_score(y_test, y_pred),
            "confusion": confusion_matrix(y_test, y_pred),
            "report": classification_report(y_test, y_pred),
        }

    return trained_models, y_test


def main():
    dataset = load_dataset()
    print("Loaded dataset shape:", dataset.shape)
    print(dataset.head())
    print("Columns:", dataset.columns.tolist())

    trained_models, y_test = train_models(dataset)

    for name, result in trained_models.items():
        print(f"\n=== {name} ===")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print("Confusion Matrix:")
        print(result['confusion'])
        print("Classification Report:")
        print(result['report'])

    rf_model = trained_models["Random Forest"]["model"]
    with open("rdf.pkl", "wb") as handle:
        pickle.dump(rf_model, handle)

    print("\nSaved model to rdf.pkl")


if __name__ == "__main__":
    main()
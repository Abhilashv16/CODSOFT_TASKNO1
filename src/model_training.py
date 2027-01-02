
import time

import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.feature_extraction import create_feature_extractor


def create_models() -> dict:
    """
    Create classifiers for comparison.
    """

    return {
        "ComplementNB": ComplementNB(
            alpha=0.5
        ),

        "LogisticRegression": LogisticRegression(
            alpha=0.25,
            max_iter=1000
        ),

        "LinearSVC": LinearSVC(
            C=0.3,
            max_iter=2000
        )
    }


def train_and_compare(
    texts: list[str],
    labels: list[str]
):
    """
    Train and compare classifiers using a stratified
    training-validation split.

    TF-IDF feature extraction is performed only once.
    """

    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))

    # Feature extraction
    extractor = create_feature_extractor()

    print("\nExtracting TF-IDF features...", flush=True)

    X_train_features = extractor.fit_transform(X_train)
    X_val_features = extractor.transform(X_val)

    print(
        "Training feature matrix:",
        X_train_features.shape,
        flush=True
    )

    print(
        "Validation feature matrix:",
        X_val_features.shape,
        flush=True
    )

    models = create_models()

    results = []
    trained_models = {}

    for name, classifier in models.items():

        print(f"\nTraining {name}...", flush=True)

        model = clone(classifier)

        start_time = time.perf_counter()

        model.fit(X_train_features, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_val_features)

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
            "Training Time (seconds)": round(training_time, 2)
        })

        trained_models[name] = model

        print(f"Accuracy: {accuracy:.4f}", flush=True)
        print(f"Macro F1: {macro_f1:.4f}", flush=True)
        print(
            f"Training time: {training_time:.2f} seconds",
            flush=True
        )

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="Macro F1",
        ascending=False
    ).reset_index(drop=True)

    best_name = comparison.iloc[0]["Model"]
    best_classifier = trained_models[best_name]

    best_pipeline = Pipeline([
        ("features", extractor),
        ("classifier", best_classifier)
    ])

    print("\nModel comparison:", flush=True)
    print(comparison.to_string(index=False), flush=True)

    print("\nBest model:", best_name, flush=True)

    return comparison, best_pipeline, best_name
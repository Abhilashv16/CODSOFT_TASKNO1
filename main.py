import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

MODEL_FILE = "genre_model.joblib"


def load(path, has_genre=True):
    cols = ["id", "title", "genre", "plot"] if has_genre else ["id", "title", "plot"]
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ::: ", len(cols) - 1)
            if len(parts) == len(cols):
                rows.append([p.strip() for p in parts])
    if not rows:
        raise ValueError(f"No valid rows in {path}")
    df = pd.DataFrame(rows, columns=cols)
    df["text"] = df["title"] + " " + df["plot"]
    return df


def build(clf):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                                 sublinear_tf=True, stop_words="english",
                                 max_features=200_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 sublinear_tf=True, max_features=200_000)),
    ])
    return Pipeline([("tfidf", features), ("clf", clf)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Genre Classification Dataset")
    ap.add_argument("--predict", help="plot summary to classify with the saved model")
    args = ap.parse_args()

    if args.predict:
        print(joblib.load(MODEL_FILE).predict([args.predict])[0])
        return

    data = Path(args.data_dir)
    train = load(data / "train_data.txt")
    X_tr, X_val, y_tr, y_val = train_test_split(
        train.text, train.genre, test_size=0.2, stratify=train.genre, random_state=42)

    models = {
        "Naive Bayes": ComplementNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(C=4, max_iter=1000),
        "Linear SVM": LinearSVC(C=0.3),
    }
    scores = {}
    for name, clf in models.items():
        pred = build(clf).fit(X_tr, y_tr).predict(X_val)
        scores[name] = accuracy_score(y_val, pred)
        print(f"{name:20s} accuracy={scores[name]:.4f} "
              f"macro-F1={f1_score(y_val, pred, average='macro', zero_division=0):.4f}")

    best = max(scores, key=scores.get)
    print(f"\nBest on validation: {best}. Retraining on all training data...")
    model = build(models[best]).fit(train.text, train.genre)
    joblib.dump(model, MODEL_FILE)

    solution = data / "test_data_solution.txt"
    if solution.exists():
        test = load(solution)
        pred = model.predict(test.text)
        print(f"Test accuracy: {accuracy_score(test.genre, pred):.4f}\n")
        print(classification_report(test.genre, pred, zero_division=0))


if __name__ == "__main__":
    main()

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.feature_extraction import create_feature_extractor


def create_models() -> dict:
    """
    Create the classifiers used for model comparison.
    """

    return {
        "ComplementNB": ComplementNB(alpha=0.5),

        "LogisticRegression": LogisticRegression(
            C=4,
            max_iter=1000
        ),

        "LinearSVC": LinearSVC(
            C=0.3
        )
    }


def create_model_pipeline(classifier) -> Pipeline:
    """
    Combine TF-IDF feature extraction and classification.
    """

    return Pipeline([
        ("features", create_feature_extractor()),
        ("classifier", classifier)
    ])


import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def create_feature_extractor() -> FeatureUnion:
    """
    Create a hybrid TF-IDF feature extractor using word and
    character n-grams.
    """

    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
        max_features=200_000,
        dtype=np.float32
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=200_000,
        dtype=np.float32
    )

    feature_extractor = FeatureUnion([
        ("word_tfidf", word_tfidf),
        ("char_tfidf", char_tfidf)
    ])

    return feature_extractor

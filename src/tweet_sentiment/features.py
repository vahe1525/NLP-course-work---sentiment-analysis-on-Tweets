"""Text vectorizers for the classical models."""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from tweet_sentiment.preprocessing import tokenize_classical

VECTORIZER_NAMES: list[str] = [
    "bow_word_1",
    "tfidf_word_1",
    "tfidf_word_1-2",
    "tfidf_char_2-5",
    "tfidf_word_1-2+char_2-5",
]


def make_vectorizer(name: str):
    """Return a new, unfitted vectorizer for one of VECTORIZER_NAMES."""
    # Our tokenizer already lowercases; sklearn's lowercasing would turn ":D" into ":d".
    word_args = dict(tokenizer=tokenize_classical, lowercase=False, token_pattern=None)
    if name == "bow_word_1":
        return CountVectorizer(**word_args)
    if name == "tfidf_word_1":
        return TfidfVectorizer(**word_args)
    if name == "tfidf_word_1-2":
        return TfidfVectorizer(**word_args, ngram_range=(1, 2))
    if name == "tfidf_char_2-5":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    if name == "tfidf_word_1-2+char_2-5":
        return FeatureUnion(
            [("word", make_vectorizer("tfidf_word_1-2")), ("char", make_vectorizer("tfidf_char_2-5"))]
        )
    raise ValueError(f"Unknown vectorizer {name!r}. Choose from {VECTORIZER_NAMES}")

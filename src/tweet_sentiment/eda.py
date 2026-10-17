"""Helpers for exploratory data analysis: regex patterns, row percentages, log-odds."""

import math
import re
from collections import Counter

import pandas as pd

# Patterns are applied with Python `re` (pandas' pyarrow regex engine has no
# lookahead or backreferences, which `other_mention` and `elongated_word` need).
PATTERNS: dict[str, str] = {
    # data quality
    "escaped_unicode": r"\\u[0-9a-fA-F]{4}",  # literal text like \u2019
    "html_entity": r"&#?\w+;",  # &amp; &gt; &#039;
    "leading_quote": r'^"',
    "rt_qt_prefix": r'^"?(?:RT|QT)\b',
    "url": r"https?://\S+|www\.\S+",
    "other_mention": r"@(?!user\b)\w+",  # an @mention that is not the @user placeholder
    # tweet elements
    "user_mention": r"@user\b",
    "hashtag": r"#\w+",
    "emoji": "[\U0001F300-\U0001FAFF\u2600-\u27BF]",
    "emoticon": r"(?:^|\s)(?:[:;=8][-o*']?[)(\]\[dDpP/\\|]|<3)",  # :) ;-( :D <3
    "all_caps_word": r"\b[A-Z]{2,}\b",
    "elongated_word": r"([a-zA-Z])\1{2,}",  # sooo, noooo
    "negation": r"(?i)\b(?:not|no|never|nothing|nobody|none|nor|neither|cannot)\b"
    r"|n(?:'|’|\\u2019)t\b",  # don't, don’t, don\u2019t
}

QUALITY_PATTERNS = ["escaped_unicode", "html_entity", "leading_quote", "rt_qt_prefix", "url", "other_mention"]
ELEMENT_PATTERNS = ["user_mention", "hashtag", "emoji", "emoticon", "all_caps_word", "elongated_word", "negation"]


def pct_rows_matching(texts: pd.Series, pattern: str) -> float:
    """Percentage of texts where `pattern` occurs at least once."""
    regex = re.compile(pattern)
    matches = texts.map(lambda text: regex.search(text) is not None)
    return float(matches.mean() * 100)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words, dropping the 'user' placeholder."""
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    return [word for word in words if word != "user"]


def log_odds_per_class(df: pd.DataFrame, min_count: int = 20, top_n: int = 15) -> pd.DataFrame:
    """Top `top_n` words per class by smoothed log-odds ratio (class vs. all other classes).

    Returns columns: label_name, word, count_in_class, log_odds.
    """
    counts = {name: Counter() for name in df["label_name"].unique()}
    for text, name in zip(df["text"], df["label_name"]):
        counts[name].update(tokenize(text))
    total = sum(counts.values(), Counter())

    rows = []
    for name, class_counts in counts.items():
        n_class = sum(class_counts.values())
        n_rest = sum(total.values()) - n_class
        for word, word_total in total.items():
            if word_total < min_count:
                continue
            in_class = class_counts[word]
            in_rest = word_total - in_class
            odds_class = (in_class + 1) / (n_class - in_class + 1)
            odds_rest = (in_rest + 1) / (n_rest - in_rest + 1)
            rows.append((name, word, in_class, math.log(odds_class) - math.log(odds_rest)))

    result = pd.DataFrame(rows, columns=["label_name", "word", "count_in_class", "log_odds"])
    result = result.sort_values("log_odds", ascending=False)
    return result.groupby("label_name").head(top_n).reset_index(drop=True)

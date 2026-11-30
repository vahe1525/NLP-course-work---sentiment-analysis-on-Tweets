"""Text preprocessing in two layers.

Layer A, normalize(): fixes technical artifacts (escapes, HTML entities, quoting) so all
splits look alike; used for every model (its output is data/processed/).
Layer B, tokenize_classical(): splits normalized text into tokens for the classical
TF-IDF/BoW vectorizers; the embedding model uses its own tokenizer.
"""

import html
import re

from nltk.tokenize import TweetTokenizer

# Created once: lowercases words (emoticons like :D keep their case) and shortens
# 4+ repeated characters to 3 ("goooood" -> "goood").
_TWEET_TOKENIZER = TweetTokenizer(preserve_case=False, reduce_len=True)


def normalize(text: str) -> str:
    """Fix escape, HTML and quoting artifacts; keep the content unchanged."""
    # 1) Train/validation contain literal escapes for ' and , (test has none).
    text = text.replace("\\u2019", "'").replace("\\u002c", ",")
    # 2) Escaped quotes \" come from a CSV export; other backslashes (\o/, \m/) are real emoticons.
    text = text.replace('\\"', '"')
    # 3) Decode HTML entities; loop because some are double-encoded (&amp;amp;).
    while True:
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    # 4) Whitespace at the ends would hide wrapping quotes.
    text = text.strip()
    # 5) Remove quotes that wrap the whole tweet (export artifact), keep real quotations.
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    elif text.startswith('"') and text.count('"') == 1:
        text = text[1:]
    # 6) Runs of quotes ("" or """") are CSV quote-doubling, not content.
    text = re.sub(r'"{2,}', '"', text)
    # 7) One space between words.
    return re.sub(r"\s+", " ", text).strip()


def tokenize_classical(text: str) -> list[str]:
    """Tokenize normalized text for the classical models; '#happy' -> 'happy'."""
    tokens = _TWEET_TOKENIZER.tokenize(text)
    # A hashtag is usually a normal word, so it should share the word's feature.
    return [token[1:] if token.startswith("#") and len(token) > 1 else token for token in tokens]

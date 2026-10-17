"""Check tokenize_classical and compare it with plain whitespace splitting on the processed data."""

from collections import Counter

from tweet_sentiment.config import RANDOM_SEED
from tweet_sentiment.data import load_split
from tweet_sentiment.preprocessing import tokenize_classical

# 1) Hand-written examples: (normalized text, expected tokens).
EXAMPLES = [
    (
        "Sooo excited for #WWE tomorrow!!! can't wait :D",
        ["sooo", "excited", "for", "wwe", "tomorrow", "!", "!", "!", "can't", "wait", ":D"],
    ),
    ("goooooood morning #HappyMonday", ["goood", "morning", "happymonday"]),
    ("Love this 😍 so much", ["love", "this", "😍", "so", "much"]),  # emoji kept
    (
        "@user thanks for the follow! http://t.co/abc",
        ["@user", "thanks", "for", "the", "follow", "!", "http://t.co/abc"],  # @user and URL kept
    ),
    ("I DON'T like it :(", ["i", "don't", "like", "it", ":("]),  # lowercase, negation, emoticon
    ("Top 10 # list #Trump2016", ["top", "10", "#", "list", "trump2016"]),  # a lone '#' stays
]
for text, expected in EXAMPLES:
    result = tokenize_classical(text)
    assert result == expected, f"{text!r} -> {result}, expected {expected}"
print(f"All {len(EXAMPLES)} tokenize_classical() examples passed\n")

# 2) Vocabulary size on train and test OOV rate (% of test token occurrences not seen in train).
train = load_split("train", processed=True)
test = load_split("test", processed=True)

METHODS = {
    "split": str.split,
    "lower+split": lambda text: text.lower().split(),
    "tokenize_classical": tokenize_classical,
}
print(f"{'method':<20}{'train vocab':>12}{'test OOV %':>12}")
for name, method in METHODS.items():
    train_vocab = {token for text in train["text"] for token in method(text)}
    test_tokens = [token for text in test["text"] for token in method(text)]
    oov_pct = sum(token not in train_vocab for token in test_tokens) / len(test_tokens) * 100
    print(f"{name:<20}{len(train_vocab):>12,}{oov_pct:>12.1f}")

# 3) Most frequent train tokens and a few tokenized examples.
counts = Counter(token for text in train["text"] for token in tokenize_classical(text))
print("\n30 most frequent train tokens:")
print(counts.most_common(30))

print("\nRandom tokenized train examples:")
for text in train["text"].sample(3, random_state=RANDOM_SEED):
    print(f"\n  text:   {text}\n  tokens: {tokenize_classical(text)}")

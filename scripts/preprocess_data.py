"""Apply layer A normalization to every raw split and save it to data/processed/<split>.parquet."""

import re

import pandas as pd

from tweet_sentiment.config import PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR
from tweet_sentiment.eda import PATTERNS
from tweet_sentiment.preprocessing import normalize

# 1) Check normalize() on hand-written examples before touching any file.
#    r"..." strings keep backslashes literal, as they appear in the data.
EXAMPLES = [
    ("I don\\u2019t know\\u002c really", "I don't know, really"),  # step 1
    (r'He said \"hi\" today', 'He said "hi" today'),  # step 2
    ("Tom &amp; Jerry &gt; all", "Tom & Jerry > all"),  # step 3
    ("fish &amp;amp; chips", "fish & chips"),  # step 3, double-encoded
    ('  "Happy birthday!"  ', "Happy birthday!"),  # steps 4 + 5, wrapping quotes
    ('"Great game tonight', "Great game tonight"),  # step 5, single leading quote
    ('"We lost": Aleppo falls', '"We lost": Aleppo falls'),  # step 5, real quotation: unchanged
    ('He said ""yes""', 'He said "yes"'),  # step 6
    ("too   many \t spaces\nhere", "too many spaces here"),  # step 7
    (r"So happy \o/ and \m/", r"So happy \o/ and \m/"),  # emoticons: unchanged
    ("Normal tweet about #Trump @user :)", "Normal tweet about #Trump @user :)"),  # unchanged
    (r'"\""""@user: hi\"""" lol"', '"@user: hi" lol'),  # real train case, all steps
]
for raw_text, expected in EXAMPLES:
    result = normalize(raw_text)
    assert result == expected, f"{raw_text!r} -> {result!r}, expected {expected!r}"
print(f"All {len(EXAMPLES)} normalize() examples passed\n")


def text_report(texts: pd.Series) -> dict:
    """Artifact statistics for one split (percentages are % of rows)."""
    def pct(mask: pd.Series) -> float:
        return round(float(mask.mean() * 100), 2)

    return {
        "rows": len(texts),
        "% literal \\uXXXX": pct(texts.map(lambda t: re.search(r"\\u[0-9a-fA-F]{4}", t) is not None)),
        'count of \\"': int(texts.map(lambda t: t.count('\\"')).sum()),
        "% HTML entities": pct(texts.map(lambda t: re.search(PATTERNS["html_entity"], t) is not None)),
        '% starting with "': pct(texts.map(lambda t: t.startswith('"'))),
        '% containing ""': pct(texts.map(lambda t: '""' in t)),
        "% double spaces": pct(texts.map(lambda t: "  " in t)),
        "exact duplicates": int(texts.duplicated().sum()),
        "empty texts": int((texts.str.strip() == "").sum()),
    }


# 2) Normalize each split, report before/after, write the file if it does not exist yet.
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
before, after = {}, {}
for split in ["train", "validation", "test"]:
    raw = pd.read_parquet(RAW_DATA_DIR / f"{split}.parquet")
    processed = raw.assign(text=raw["text"].map(normalize))
    assert len(processed) == len(raw) and processed["label"].equals(raw["label"])
    before[split], after[split] = raw, processed

    print(f"=== {split} ===")
    print(pd.DataFrame({"before": text_report(raw["text"]), "after": text_report(processed["text"])}))

    path = PROCESSED_DATA_DIR / f"{split}.parquet"
    if path.exists():
        print(f"{path.name} already exists, skipping\n")
    else:
        processed.to_parquet(path, index=False)
        print(f"Saved {split}: {len(processed)} rows -> {path}\n")

for name, data in [("before", before), ("after", after)]:
    overlap = set(data["train"]["text"]) & set(data["test"]["text"])
    print(f"train ∩ test exact overlap ({name}): {len(overlap)}")

# 3) Random examples of changed texts, from all splits together.
changed = pd.concat(
    [
        pd.DataFrame({"split": split, "before": before[split]["text"], "after": after[split]["text"]})
        for split in before
    ],
    ignore_index=True,
)
changed = changed[changed["before"] != changed["after"]]
print(f"\nChanged texts: {len(changed)}. Random examples:")
for row in changed.sample(5, random_state=RANDOM_SEED).itertuples():
    print(f"\n[{row.split}]\n  before: {row.before}\n  after:  {row.after}")

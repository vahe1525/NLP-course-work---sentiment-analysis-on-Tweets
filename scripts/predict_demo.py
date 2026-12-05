"""Run the final model on 24 hand-written tweets and some odd inputs, and time it."""

import sys
import time

import pandas as pd

from tweet_sentiment.config import PROJECT_ROOT
from tweet_sentiment.inference import load_models, predict

sys.stdout.reconfigure(encoding="utf-8")  # emoji and Armenian text; the Windows console may not be utf-8
pd.set_option("display.width", 200)

EXAMPLES_PATH = PROJECT_ROOT / "examples" / "new_tweets.csv"
EDGE_CASES = [
    "",
    "   ",
    "😂😂😂",
    "https://t.co/abc123",
    "I love it " * 60,
    "Այսօր շատ գեղեցիկ օր է",
    "OMG @user this is 🔥🔥 #bestdayever lol",
]
N_SINGLE = 10

# 1) Load the models (timed separately from prediction).
start = time.perf_counter()
load_models()
load_seconds = time.perf_counter() - start

# 2) The 24 hand-written tweets.
examples = pd.read_csv(EXAMPLES_PATH, keep_default_na=False)  # empty note stays "" (not NaN)
start = time.perf_counter()
out = predict(examples["text"].tolist())
batch_seconds = time.perf_counter() - start

table = pd.DataFrame({
    "expected": examples["expected"],
    "predicted": out["label"],
    "p_neg": out["p_negative"].round(3),
    "p_neu": out["p_neutral"].round(3),
    "p_pos": out["p_positive"].round(3),
    "match": examples["expected"] == out["label"],
    "note": examples["note"],
    "text": examples["text"].str.slice(0, 60),
})
print(table.to_string())
print("\nSanity check, 24 hand-written tweets, not a metric:")
print(f"  overall: {int(table['match'].sum())}/{len(table)} match")
for label, group in table.groupby("expected", sort=False):
    print(f"  {label}: {int(group['match'].sum())}/{len(group)} match")

# 3) Odd inputs: no special handling, just show what comes out.
edge = predict(EDGE_CASES)
edge["text"] = edge["text"].map(lambda t: repr(t[:40] + ("..." if len(t) > 40 else "")))
print("\nEdge cases:")
print(edge.round(3).to_string())

# 4) Timing of a single-tweet call (after one warm-up call).
predict("warm-up call")
times = []
for _ in range(N_SINGLE):
    start = time.perf_counter()
    predict("Just got the job!!! So happy right now")
    times.append(time.perf_counter() - start)
print(f"\nTiming: model load {load_seconds:.1f} s | 24-tweet batch {batch_seconds:.3f} s | "
      f"single tweet {sum(times) / len(times) * 1000:.1f} ms (mean of {N_SINGLE})")

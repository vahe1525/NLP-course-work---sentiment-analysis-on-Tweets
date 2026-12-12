"""Check a running server (scripts/serve.py) against direct calls to predict()."""

import json
import sys
import urllib.error
import urllib.request

from tweet_sentiment.inference import predict

sys.stdout.reconfigure(encoding="utf-8")  # emoji; the Windows console may not be utf-8

URL = "http://localhost:8000"  # the same address the extension uses
TOLERANCE = 1e-6
CASES = [  # (text, expected label)
    ("Just got the job!!! So happy right now 🎉", "positive"),
    ("Worst customer service ever. Waited 2 hours and nobody even apologized. #fail", "negative"),
]
EMPTY_TEXTS = ["", "   ", '""']


def request(path: str, body: dict | None = None) -> tuple[int, dict]:
    """Send GET (no body) or POST (JSON body) and return (status code, parsed JSON)."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:  # 4xx/5xx still carry a JSON body
        return error.code, json.load(error)


status, answer = request("/health")
print(f"/health -> {status} {answer}")
assert status == 200 and answer["model_loaded"]

for text, expected in CASES:
    status, answer = request("/predict", {"text": text})
    direct = predict(text).iloc[0]
    diff = max(abs(answer[key] - float(direct[key])) for key in ["p_negative", "p_neutral", "p_positive"])
    print(f"\n{text!r}\n  -> {status} {answer}\n  direct predict(): {direct['label']}, max |p diff| = {diff:.2e}")
    assert status == 200
    assert answer["label"] == direct["label"] == expected
    assert diff < TOLERANCE

print()
for text in EMPTY_TEXTS:
    status, answer = request("/predict", {"text": text})
    print(f"{text!r} -> {status} {answer}")
    assert status == 400

print("\nAll checks passed.")

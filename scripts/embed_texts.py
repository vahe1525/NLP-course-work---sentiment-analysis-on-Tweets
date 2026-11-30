"""Encode every tweet with Qwen3-Embedding-0.6B and save the vectors as .npy files."""

import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from tweet_sentiment.config import EMBEDDING_MODEL, EMBEDDING_MODEL_REVISION, EMBEDDINGS_DIR
from tweet_sentiment.data import load_split

PROMPT = "Instruct: Classify the sentiment of a given tweet as negative, neutral, or positive\nQuery:"
BATCH_SIZE = 64
DIM = 1024
OUT_DIR = EMBEDDINGS_DIR / "qwen3-embedding-0.6b"
SENTENCES = [
    "I love this movie so much :)",
    "this film is amazing",
    "I hate this movie",
    "the movie starts at 8pm",
]

print(f"PROMPT = {PROMPT!r}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_MODEL_REVISION, device="cuda",
                            model_kwargs={"dtype": torch.float16})

for split in ["train", "validation", "test"]:
    texts = load_split(split, processed=True)["text"].tolist()  # normalized text, original order
    path = OUT_DIR / f"{split}.npy"
    if path.exists():  # same behavior as download_data.py: never overwrite
        emb = np.load(path)
        print(f"{path.name} already exists, skipping encoding: shape {emb.shape}, "
              f"{path.stat().st_size / 2**20:.1f} MB")
    else:
        start = time.perf_counter()
        emb = model.encode(texts, prompt=PROMPT, batch_size=BATCH_SIZE,
                           normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        seconds = time.perf_counter() - start
        np.save(path, emb)
        print(f"{split}: shape {emb.shape}, {seconds:.1f} s, {path.stat().st_size / 2**20:.1f} MB")

    assert emb.shape == (len(texts), DIM)
    assert np.isfinite(emb).all()  # no NaN / inf
    assert np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-3)

print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")

# Sanity print: the vectors have norm 1, so the dot product is the cosine similarity.
emb = model.encode(SENTENCES, prompt=PROMPT, normalize_embeddings=True).astype(np.float32)
similarity = pd.DataFrame(emb @ emb.T, index=SENTENCES, columns=[1, 2, 3, 4])
print("\nCosine similarity:")
print(similarity.round(3).to_string())

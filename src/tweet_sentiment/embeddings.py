"""Sentence embeddings with Qwen3-Embedding-0.6B: shared by embed_texts.py and inference."""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from tweet_sentiment.config import EMBEDDING_MODEL, EMBEDDING_MODEL_REVISION

PROMPT = "Instruct: Classify the sentiment of a given tweet as negative, neutral, or positive\nQuery:"
BATCH_SIZE = 64


def load_embedding_model() -> SentenceTransformer:
    """Load the pinned Qwen3 embedding model on the GPU in float16."""
    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_MODEL_REVISION, device="cuda",
                               model_kwargs={"dtype": torch.float16})


def embed(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Return L2-normalized float32 embeddings, one row per text, in input order."""
    return model.encode(texts, prompt=PROMPT, batch_size=BATCH_SIZE,
                        normalize_embeddings=True).astype(np.float32)

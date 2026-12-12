"""Local HTTP server for the browser extension: the final model behind /predict and /health."""

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from tweet_sentiment.inference import load_models, predict
from tweet_sentiment.preprocessing import normalize

HOST = "127.0.0.1"  # this computer only
PORT = 8000  # the extension expects this port


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models once, before the server accepts the first request."""
    load_models()
    yield


app = FastAPI(lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str


# The endpoints are "async def" on purpose: requests are then handled one at a time,
# so the model and its tokenizer are never called from parallel threads.
@app.get("/health")
async def health() -> dict:
    """The server only starts after the models are loaded, so reaching it means both are fine."""
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
async def predict_sentiment(request: PredictRequest) -> dict:
    """Return the label and the three class probabilities for one text."""
    # Checked after normalization, so whitespace and a bare "" are rejected too.
    if not normalize(request.text):
        raise HTTPException(status_code=400, detail="Text is empty.")
    row = predict(request.text).iloc[0]
    return {
        "label": row["label"],
        "p_negative": float(row["p_negative"]),  # numpy float -> plain float for JSON
        "p_neutral": float(row["p_neutral"]),
        "p_positive": float(row["p_positive"]),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)

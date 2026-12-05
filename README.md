# NLP course work - sentiment analysis on Tweets

Three-class sentiment analysis (negative / neutral / positive) on the
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) `sentiment` dataset.
Two feature types are compared with the same classifier (Logistic Regression):
TF-IDF/BoW vectorizers and frozen [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
sentence embeddings. The second classifier is a Linear SVM (LinearSVC), run on the same features;
no LLM, no fine-tuning.
The primary metric is macro-averaged recall (AvgRec); secondary metrics are accuracy,
macro-F1, F1^PN and log loss.

## Project structure

```
data/raw/            original dataset (written once by a download script, never edited)
data/processed/      derived data
data/embeddings/     sentence embeddings (.npy), one file per split
notebooks/           analysis notebooks (call code from src/, present results)
scripts/             command-line entry points
results/             metrics and summaries
results/predictions/ per-model predictions (reproducible, not committed)
models/              the final trained classifier (.joblib, committed)
examples/            hand-written tweets for the demo
reports/figures/     figures for the report
src/tweet_sentiment/ reusable package; config.py holds all paths and constants
```

Data and model files are not committed; they are reproduced by the scripts.

## Setup (Windows, Python 3.12)

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m ipykernel install --user --name tweet-sentiment --display-name "Python (tweet-sentiment)"
```

`requirements.txt` installs the CUDA build of torch (via its `--extra-index-url` line) and
the `tweet_sentiment` package in editable mode (`-e .`),
so `import tweet_sentiment` works from `scripts/`, `notebooks/` or any other directory.
In notebooks, select the **Python (tweet-sentiment)** kernel.

Check the setup:

```bash
.venv/Scripts/python.exe -c "import tweet_sentiment.config as c; print(c.PROJECT_ROOT)"
```

### Colab / Kaggle

```bash
git clone https://github.com/vahe1525/NLP-course-work---sentiment-analysis-on-Tweets.git
cd NLP-course-work---sentiment-analysis-on-Tweets
pip install -r requirements.txt
```

## Reproduce the results

Run the scripts in this order with `.venv/Scripts/python.exe scripts/<name>.py`:

| # | Script | What it does → what it writes |
|---|---|---|
| 1 | `download_data.py` | download TweetEval sentiment → `data/raw/<split>.parquet` |
| 2 | `validate_data.py` | check the raw splits against the expected numbers (prints only) |
| 3 | `preprocess_data.py` | layer A normalization → `data/processed/<split>.parquet` |
| 4 | `check_tokenizer.py` | check `tokenize_classical` vs whitespace splitting (prints only) |
| 5 | `inspect_vectors.py` | fit every vectorizer on train and inspect it → `results/vectorization_summary.csv` |
| 6 | `train_logreg.py` | Logistic Regression on every vectorizer → `results/predictions/logreg__*.csv`, `results/logreg_summary.csv` |
| 7 | `embed_texts.py` (GPU) | Qwen3 embeddings → `data/embeddings/qwen3-embedding-0.6b/<split>.npy` |
| 8 | `train_logreg_embeddings.py` | Logistic Regression on the embeddings → `results/predictions/logreg__*.csv`, `results/logreg_embeddings_summary.csv` |
| 9 | `train_svm.py` | Linear SVM (LinearSVC) on the same 6 feature types → `results/predictions/svm__*.csv`, `results/svm_summary.csv` |
| 10 | `evaluate.py` | metrics for all predictions → `results/metrics.csv`, `results/confusion_matrices.csv` |
| 11 | `train_final.py` | final model (LR on Qwen3 embeddings, balanced, C=1, train only) → `models/logreg_qwen3-embedding-0.6b_balanced.joblib` |
| 12 | `check_inference.py` (GPU) | raw tweets through `predict()` must reproduce the saved validation/test predictions (prints only) |
| 13 | `predict_demo.py` (GPU) | final model on `examples/new_tweets.csv`, odd inputs and timing (prints only) |

## Use the final model

```python
from tweet_sentiment.inference import predict
predict("Just got the job!!! So happy right now 🎉")  # DataFrame: text, label, p_negative, p_neutral, p_positive
```

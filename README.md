# NLP course work - sentiment analysis on Tweets

Three-class sentiment analysis (negative / neutral / positive) on the
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) `sentiment` dataset.
Classical models (TF-IDF + NB / LR / SVM) are compared with a fine-tuned transformer;
the primary metric is macro-averaged recall.

## Project structure

```
data/raw/            original dataset (written once by a download script, never edited)
data/processed/      derived data
notebooks/           analysis notebooks (call code from src/, present results)
scripts/             command-line entry points
results/             metrics, predictions, models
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

`requirements.txt` installs the `tweet_sentiment` package in editable mode (`-e .`),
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

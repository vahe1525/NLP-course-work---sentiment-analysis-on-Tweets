# Project: Twitter Sentiment Analysis (NLP course work)

## Context
University course work for the NLP course ("Բնական լեզվի մշակում"): a system that performs
sentiment analysis on social-media posts.
- Dataset: TweetEval, `sentiment` config (`cardiffnlp/tweet_eval` on Hugging Face).
- Labels: 0 = negative, 1 = neutral, 2 = positive.
- Splits: train 45,615 / validation 2,000 / test 12,284.
- Approach: two feature types are compared with the same classifier (Logistic Regression):
  TF-IDF/BoW vectorizers and frozen Qwen3-Embedding-0.6B sentence embeddings.
  The second classifier is a Linear SVM (LinearSVC), run on the same features. No LLM, no fine-tuning.
- Final model: Logistic Regression on Qwen3 embeddings, class_weight="balanced", C=1.0, trained on
  train only, stored in models/; to change it, edit the constants in scripts/train_final.py and re-run it.
- Primary metric: macro-averaged recall (AvgRec). Secondary: accuracy, macro-F1, F1^PN, log loss.
- The final report is written in Armenian; every figure and table must be reproducible from code.

## Communication
- Plans, explanations, questions and reports to the user: **Armenian**.
- Code, comments, docstrings, identifiers, commit messages: **English**.

## Workflow rules (MANDATORY)
1. One task at a time. Each task comes as a prompt from the user.
2. Before creating or changing ANY file, present a plan and WAIT for explicit approval.
   The plan must be code-level:
   - files to create/modify and the purpose of each
   - key functions/classes with signatures and short pseudocode
   - libraries used and why; alternatives considered
   - edge cases and how they are handled
   - how the result will be verified (checks, expected numbers)
3. If anything is ambiguous, ask in the plan instead of assuming.
4. After approval, implement ONLY the approved plan. If a deviation becomes necessary, stop and ask.
5. After finishing: run the verification, report results and anything surprising, then STOP.
   Never start the next task on your own.

## Simplicity (MANDATORY)
The user must understand every line of the code. Therefore:
- Write the simplest code that solves the task. No extra features, options or abstractions
  that the task did not ask for.
- Prefer plain functions over classes, explicit code over clever code, few files over many.
- No defensive over-engineering (CLI flags, plugins, generic frameworks) unless requested.
- In the plan, explain every new concept or library the user may not know, in simple terms.
- If a simpler alternative exists, mention it in the plan together with its trade-off.

## Environment
- OS: Windows, shell: Git Bash. Virtual environment: `.venv` (venv + pip).
- Activation does not persist between commands, so ALWAYS call the interpreter explicitly:
  `.venv/Scripts/python.exe -m pip install ...`, `.venv/Scripts/python.exe scripts/<name>.py`.
- Never install packages into the global Python.
- torch is a CUDA build (installed via the `--extra-index-url` line in requirements.txt);
  embeddings are computed on the GPU.
- Add a dependency only when the current task needs it; pin exact versions in `requirements.txt`.

## Data rules
- `data/raw/` is immutable: written once by the download script, never edited by hand or by code.
- All transformations happen in code; derived data goes to `data/processed/`.
- The test split is used only for final evaluation, never for model selection or hyperparameter tuning.
- Data files are not committed to git; they are reproducible via scripts.

## Code conventions
- Reusable logic lives in the `src/` package; notebooks only call it and present results.
- Type hints and short docstrings on public functions.
- All paths come from a central config (pathlib, relative to the project root). No absolute paths,
  so the project also runs on Colab/Kaggle.
- Fixed random seed (42) wherever randomness is involved.

## Git
- Do NOT run git commands that change the repository (no add, commit, push, branch, reset).
  The user handles all git operations himself. Read-only commands (status, diff, log) are fine.
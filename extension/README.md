# Tweet Sentiment: Chrome extension

Select text on any page, right-click, choose **Predict sentiment**, and read the result in
Chrome's side panel. The page itself is never changed (no content scripts). The selected text
is sent only to the server on your own computer.

## 1. Start the server

From the project root (after the setup in the main README; an NVIDIA GPU is required):

```bash
.venv/Scripts/python.exe scripts/serve.py
```

Wait for `Uvicorn running on http://127.0.0.1:8000`. Keep the terminal open; `Ctrl+C` stops it.

Check it (second terminal, Git Bash):

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "I love this!"}'
.venv/Scripts/python.exe scripts/check_server.py   # compares the server with predict()
```

## 2. Load the extension (Chrome 116+)

1. Open `chrome://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and choose this `extension/` folder.

After editing a file here, press the reload button on the extension's card.

## 3. Use it

Select the text of a tweet, right-click, choose **Predict sentiment**.
The model was trained on English tweets only.

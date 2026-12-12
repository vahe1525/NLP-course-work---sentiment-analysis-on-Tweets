// Service worker: adds the context menu, calls the local server and stores the outcome
// in chrome.storage.session, where the side panel reads it.

const API_URL = "http://localhost:8000/predict";
const MENU_ID = "predict-sentiment";
const OFFLINE_MESSAGE =
  "The server is not running. Start it from the project folder:\n" +
  ".venv/Scripts/python.exe scripts/serve.py";

// Number of the newest request, so that a slower, older one cannot overwrite it.
let latestRequest = 0;

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: MENU_ID, title: "Predict sentiment", contexts: ["selection"] });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  // Must be called before any "await": Chrome only opens the panel during the user's click.
  // There is no tab when the text was selected inside the side panel itself (it is already open).
  if (tab) {
    chrome.sidePanel.open({ windowId: tab.windowId });
  }
  analyze(info.selectionText);
});

async function analyze(text) {
  latestRequest += 1;
  const requestNumber = latestRequest;
  await chrome.storage.session.set({ analysis: { status: "loading", text } });

  const analysis = await requestPrediction(text);
  if (requestNumber === latestRequest) {
    await chrome.storage.session.set({ analysis });
  }
}

// Returns the object the side panel draws: a result or an error.
async function requestPrediction(text) {
  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (response.status === 400) {
      return { status: "error", text, message: "The selected text is empty." };
    }
    if (!response.ok) {
      return { status: "error", text, message: `The server returned an error (HTTP ${response.status}).` };
    }
    return { status: "ok", text, result: await response.json() };
  } catch (error) {
    // fetch() itself fails only when the server cannot be reached.
    console.error(error);
    return { status: "error", text, message: OFFLINE_MESSAGE };
  }
}

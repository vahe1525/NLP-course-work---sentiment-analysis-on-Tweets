// Side panel: draws whatever background.js last stored under "analysis".

const LABELS = ["negative", "neutral", "positive"];

function element(id) {
  return document.getElementById(id);
}

// analysis: undefined, or {status: "loading" | "ok" | "error", text, result?, message?}
function render(analysis) {
  const status = analysis?.status;
  element("idle").hidden = status !== undefined;
  element("text").hidden = status === undefined;
  element("loading").hidden = status !== "loading";
  element("error").hidden = status !== "error";
  element("result").hidden = status !== "ok";

  if (status === undefined) {
    return;
  }
  // textContent, never innerHTML: the text comes from an arbitrary web page.
  element("text").textContent = analysis.text;
  if (status === "error") {
    element("error").textContent = analysis.message;
  }
  if (status === "ok") {
    renderResult(analysis.result);
  }
}

function renderResult(result) {
  element("label").textContent = result.label;
  element("label").className = result.label; // picks the color in sidepanel.css
  for (const label of LABELS) {
    const percent = (result[`p_${label}`] * 100).toFixed(1) + "%";
    element(`bar-${label}`).style.width = percent;
    element(`percent-${label}`).textContent = percent;
  }
}

// Listen first, then read the current value: the request may have started before the panel loaded.
chrome.storage.session.onChanged.addListener((changes) => {
  if (changes.analysis) {
    render(changes.analysis.newValue);
  }
});
chrome.storage.session.get("analysis").then(({ analysis }) => render(analysis));

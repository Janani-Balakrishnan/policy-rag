// Demo client for POST /ask/stream. No framework, no build step.
// EventSource only supports GET without custom headers, so the stream is read with fetch()
// and the Server-Sent Events are parsed here. All text is inserted as text (textContent),
// never parsed as HTML: the answer and file names are untrusted.
"use strict";

const $ = (id) => document.getElementById(id);
const CITATION = /\[\s*[Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*\s*\]/g;

let state = null;   // { sources: Map(id -> source), text: "", gotDone: false, runId: null }

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  reset();
  $("ask").disabled = true;
  try {
    const response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Role": $("role").value },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) {
      showStatus(await errorText(response));
      return;
    }
    await readEvents(response.body, handleEvent);
    if (!state.gotDone && !state.gotError) interrupted("The connection was closed early.");
  } catch (err) {
    interrupted("Network error, please try again.");
  } finally {
    $("ask").disabled = false;
  }
});

function reset() {
  state = { sources: new Map(), text: "", gotDone: false, gotError: false, runId: null };
  $("answer").textContent = "";
  $("answer").classList.remove("interrupted");
  $("status").hidden = true;
  $("badge").hidden = true;
  $("sources").textContent = "";
  $("sources-section").hidden = true;
  $("meta").textContent = "";
  $("feedback").hidden = true;
  $("feedback-status").textContent = "";
  $("thumbs-up").disabled = $("thumbs-down").disabled = false;
}

async function errorText(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch (_) { /* not JSON */ }
  return `Request failed (${response.status}).`;
}

// Reads "event: x\ndata: {...}\n\n" blocks from the byte stream.
async function readEvents(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let name = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue;                 // keep-alive comment
        if (line.startsWith("event:")) name = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length) onEvent(name, JSON.parse(data.join("\n")));
    }
  }
}

function handleEvent(name, data) {
  if (name === "sources") {
    renderSources(data.sources);
  } else if (name === "token") {
    state.text += data.text;
    renderAnswer(state.text);
  } else if (name === "done") {
    state.gotDone = true;
    renderAnswer(data.answer);
    markCited(data.citations);
    // A real answer (no not-found reason) that cites nothing must be checked by hand.
    if (!data.grounded && !data.reason) $("badge").hidden = false;
    const t = data.timings_ms || {};
    $("meta").textContent = [
      data.model && `model ${data.model}`,
      t.llm_first_token && `first token ${Math.round(t.llm_first_token)} ms`,
      t.llm && `answer ${Math.round(t.llm)} ms`,
    ].filter(Boolean).join(" · ");
    // Only traced answers have a run id (tracing on and this request sampled).
    state.runId = data.run_id || null;
    $("feedback").hidden = !state.runId;
  } else if (name === "error") {
    state.gotError = true;
    if (state.text) interrupted(data.message);
    else showStatus(data.message);
  }
}

function renderSources(sources) {
  for (const s of sources) {
    state.sources.set(s.id, s);
    const item = document.createElement("li");
    item.id = `source-${s.id}`;
    const sid = document.createElement("span");
    sid.className = "sid";
    sid.textContent = s.id;
    const page = document.createElement("span");
    page.className = "page";
    page.textContent = `, page ${s.page}`;
    item.append(sid, document.createTextNode(s.filename), page);
    $("sources").append(item);
  }
  $("sources-section").hidden = sources.length === 0;
}

// Answer text with each [Sn] turned into a link to its source card. Ids that were never
// sent are shown greyed out and struck through.
function renderAnswer(text) {
  const box = $("answer");
  box.textContent = "";
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    box.append(document.createTextNode(text.slice(last, match.index)));
    box.append(document.createTextNode("["));
    const ids = match[0].slice(1, -1).split(/[,;]/).map((x) => x.trim().toUpperCase());
    ids.forEach((id, i) => {
      if (i > 0) box.append(document.createTextNode(", "));
      box.append(citationLink(id));
    });
    box.append(document.createTextNode("]"));
    last = match.index + match[0].length;
  }
  box.append(document.createTextNode(text.slice(last)));
}

function citationLink(id) {
  const link = document.createElement("a");
  link.textContent = id;
  if (!state.sources.has(id)) {
    link.className = "cite invalid";
    link.title = "This source was not sent to the model";
    return link;
  }
  link.className = "cite";
  link.href = `#source-${id}`;
  link.addEventListener("click", (event) => {
    event.preventDefault();
    const card = $(`source-${id}`);
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    card.classList.add("highlight");
    setTimeout(() => card.classList.remove("highlight"), 1500);
  });
  return link;
}

function markCited(citations) {
  for (const c of citations || []) {
    const card = $(`source-${c.id}`);
    if (card) card.classList.add("cited");
  }
}

function interrupted(message) {
  $("answer").classList.add("interrupted");
  showStatus(`Answer interrupted: ${message}`);
}

// Thumbs up/down for the traced answer, sent to POST /feedback (then on to LangSmith).
$("thumbs-up").addEventListener("click", () => sendFeedback(1));
$("thumbs-down").addEventListener("click", () => sendFeedback(0));

async function sendFeedback(score) {
  if (!state || !state.runId) return;
  $("thumbs-up").disabled = $("thumbs-down").disabled = true;
  try {
    const response = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: state.runId, score }),
    });
    $("feedback-status").textContent = response.ok ? "Thanks for the feedback."
                                                   : "Feedback could not be sent.";
  } catch (_) {
    $("feedback-status").textContent = "Feedback could not be sent.";
  }
}

function showStatus(message) {
  $("status").textContent = message;
  $("status").hidden = false;
}

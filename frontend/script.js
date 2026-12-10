
"use strict";

const MAX_FILE_BYTES = 2_000_000;
const ALLOWED_EXTENSIONS = [".txt", ".log", ".json"];
const $ = (id) => document.getElementById(id);

const input = $("incident-input");
const analyzeBtn = $("analyze-btn");
const assistantForm = $("assistant-form");
const assistantQuestion = $("assistant-question");
const assistantWelcome = $("assistant-welcome");
const resolvedConfirmation = $("resolved-confirmation");
const resolveButton = $("resolve-btn");
const assistantMessages = [];
let assistantContextToken = "";

// ---------- DOM helpers (all dynamic text goes through textContent: no HTML injection) ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

/** Render text; `backtick` spans become command blocks flagged for human review. */
function renderRichText(target, text) {
  const parts = String(text).split(/`([^`]+)`/);
  let hasCommand = false;
  parts.forEach((part, index) => {
    if (index % 2 === 1) {
      target.appendChild(el("code", "cmd", part));
      hasCommand = true;
    } else if (part) {
      target.appendChild(document.createTextNode(part));
    }
  });
  if (hasCommand) target.appendChild(el("span", "cmd-flag", "Suggested command - human review required"));
}

function fillList(listId, items, rich = false, emptyText = "None reported.") {
  const list = $(listId);
  clear(list);
  const values = items && items.length ? items : [emptyText];
  values.forEach((item) => {
    const li = el("li");
    rich ? renderRichText(li, item) : (li.textContent = item);
    list.appendChild(li);
  });
}

function fillChips(containerId, items, emptyText = "None detected") {
  const box = $(containerId);
  clear(box);
  if (!items || !items.length) { box.appendChild(el("span", "muted", emptyText)); return; }
  items.forEach((item) => box.appendChild(el("span", "chip", item)));
}

// ---------- UI state ----------

function showState(name) {
  ["empty", "loading", "error"].forEach((s) => { $(`state-${s}`).hidden = s !== name; });
}

function setBusy(busy) {
  analyzeBtn.disabled = busy;
  analyzeBtn.textContent = busy ? "Analyzing..." : "Analyze Incident";
}

function updateCharCount() {
  $("char-count").textContent = `${input.value.length.toLocaleString()} characters`;
}

function severityClass(label) {
  const key = String(label || "unknown").toLowerCase();
  return ["critical", "high", "medium", "low"].includes(key) ? `sev-${key}` : "sev-unknown";
}

// ---------- Rendering ----------

function renderAnalysis(analysis, signals) {
  const sev = severityClass(analysis.severity);
  $("severity-score").textContent = analysis.severity_score;
  const badge = $("severity-badge");
  badge.textContent = analysis.severity;
  badge.className = `badge ${sev}`;
  const meter = $("severity-meter");
  meter.className = `meter-fill ${sev}`;
  meter.style.width = `${analysis.severity_score}%`;
  $("confidence-score").textContent = analysis.confidence_score;
  $("confidence-meter").style.width = `${analysis.confidence_score}%`;

  $("summary").textContent = analysis.incident_summary || "Not provided.";
  $("root-cause").textContent = analysis.root_cause || "Not provided.";
  $("reasoning").textContent = analysis.reasoning || "Not provided.";
  fillChips("components", analysis.affected_components);
  fillList("symptoms", analysis.observed_symptoms);
  fillList("resolution", analysis.recommended_resolution, true, "No resolution steps were suggested.");
  fillList("prevention", analysis.preventive_actions);
  fillList("verification", analysis.verification_steps, true);
  renderFacts(signals);
  $("analysis").hidden = false;
}

function renderFacts(signals) {
  const facts = $("facts");
  clear(facts);
  const rows = signals ? [
    ["Service", signals.service], ["Environment", signals.environment], ["Category", signals.category],
    ["Error signals", signals.error_types], ["Components", signals.affected_components],
    ["Severity indicators", signals.severity_indicators],
  ] : [];
  rows.forEach(([label, value]) => {
    const text = Array.isArray(value) ? value.join(", ") : value;
    facts.appendChild(el("dt", "", label));
    facts.appendChild(el("dd", "", text || "not detected"));
  });
  if (signals && signals.redactions) {
    facts.appendChild(el("dt", "", "Masked secrets"));
    facts.appendChild(el("dd", "", `${signals.redactions} value(s) redacted before analysis`));
  }
  if (signals && signals.truncated) {
    facts.appendChild(el("dt", "", "Truncated"));
    facts.appendChild(el("dd", "", "Input was long; the middle section was omitted from the AI prompt."));
  }
}

function evidenceSection(title, items) {
  const wrap = el("div");
  wrap.appendChild(el("h5", "", title));
  if (Array.isArray(items)) {
    const ul = el("ul");
    (items.length ? items : ["(none recorded)"]).forEach((i) => ul.appendChild(el("li", "", i)));
    wrap.appendChild(ul);
  } else {
    wrap.appendChild(el("div", "", items || "(not recorded)"));
  }
  return wrap;
}

function renderEvidence(incidents, citedIds) {
  const panel = $("evidence-panel");
  const list = $("evidence");
  clear(list);
  panel.hidden = false;
  $("evidence-empty").hidden = incidents.length > 0;
  incidents.forEach((item) => {
    const card = el("div", "evidence-item");
    const top = el("div", "evidence-top");
    top.appendChild(el("span", "evidence-id", item.incident_id));
    top.appendChild(el("span", `badge ${severityClass(item.severity)}`, item.severity));
    if (citedIds.includes(item.incident_id)) top.appendChild(el("span", "cited", "Cited by AI"));
    card.appendChild(top);
    card.appendChild(el("div", "evidence-title", item.title));

    const meta = el("div", "evidence-meta");
    const sim = el("span");
    sim.appendChild(document.createTextNode(`Similarity: ${(item.similarity * 100).toFixed(1)}% `));
    const bar = el("span", "sim-bar");
    const fill = el("span");
    fill.style.width = `${Math.round(item.similarity * 100)}%`;
    bar.appendChild(fill);
    sim.appendChild(bar);
    meta.appendChild(sim);
    meta.appendChild(el("span", "", `Category: ${item.category}`));
    meta.appendChild(el("span", "", `Service: ${item.service}`));
    card.appendChild(meta);

    const details = el("details");
    details.appendChild(el("summary", "", "Show historical details"));
    details.appendChild(evidenceSection("Symptoms", item.symptoms));
    details.appendChild(evidenceSection("Root cause", item.root_cause));
    details.appendChild(evidenceSection("Resolution (historical)", item.resolution));
    details.appendChild(evidenceSection("Preventive actions", item.preventive_actions));
    card.appendChild(details);
    list.appendChild(card);
  });
}

function renderWarnings(warnings) {
  const panel = $("warnings-panel");
  const list = $("warnings");
  clear(list);
  const items = warnings && warnings.length ? warnings : ["Human review required."];
  items.forEach((w) => list.appendChild(el("li", "", w)));
  panel.hidden = false;
}

// ---------- Actions ----------

async function analyze() {
  const text = input.value.trim();
  $("analysis").hidden = true;
  $("evidence-panel").hidden = true;
  $("warnings-panel").hidden = true;
  $("resolution-panel").hidden = true;
  resetResolutionConfirmation();
  $("assistant-panel").hidden = true;
  assistantContextToken = "";
  assistantMessages.length = 0;
  resetAssistantConversation();
  $("assistant-error").hidden = true;
  if (!text) {
    $("error-message").textContent = "Incident text is empty. Paste logs or an incident description first.";
    $("error-note").hidden = true;
    showState("error");
    return;
  }

  setBusy(true);
  showState("loading");
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    let body;
    try { body = await response.json(); }
    catch { body = { success: false, error: `Server returned an unexpected response (HTTP ${response.status}).` }; }

    if (body.success) {
      showState(null);
      renderAnalysis(body.analysis, body.extracted_signals);
      renderEvidence(body.similar_incidents || [], body.analysis.evidence_incidents || []);
      renderWarnings(body.analysis.warnings);
      $("resolution-panel").hidden = false;
      assistantContextToken = body.assistant_context_token || "";
      $("assistant-panel").hidden = !assistantContextToken;
    } else {
      $("error-message").textContent = body.error || "The analysis failed for an unknown reason.";
      const evidence = body.similar_incidents || [];
      $("error-note").hidden = evidence.length === 0;
      showState("error");
      if (evidence.length) { renderEvidence(evidence, []); }
    }
  } catch (err) {
    $("error-message").textContent = "Could not reach the server. Is it still running?";
    $("error-note").hidden = true;
    showState("error");
  } finally {
    setBusy(false);
  }
}

async function saveResolvedIncident() {
  if (!resolvedConfirmation.checked || !assistantContextToken) return;

  resolveButton.disabled = true;
  const status = $("resolution-status");
  status.className = "";
  status.textContent = "Saving resolved incident...";
  status.hidden = false;
  try {
    const response = await fetch("/api/incidents/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        context_token: assistantContextToken,
        confirmed_resolved: true,
        resolution_note: $("resolution-note").value.trim(),
      }),
    });
    const body = await response.json();
    if (!response.ok || !body.success) throw new Error(body.error || "Could not save this incident.");
    status.textContent = `Saved to historical evidence (${body.incident_id}).`;
    status.className = "saved";
    resolveButton.textContent = "Saved to history";
    resolvedConfirmation.disabled = true;
    $("resolution-note").disabled = true;
  } catch (err) {
    status.textContent = err.message || "Could not save this incident.";
    status.className = "error";
    resolveButton.disabled = !resolvedConfirmation.checked;
  }
}

async function askAssistant(event) {
  event.preventDefault();
  const question = assistantQuestion.value.trim();
  if (!question || !assistantContextToken) return;

  $("assistant-error").hidden = true;
  const history = assistantMessages.slice(-8);
  assistantMessages.push({ role: "user", content: question });
  appendAssistantMessage("user", question);
  assistantQuestion.value = "";
  $("assistant-send").disabled = true;
  try {
    const response = await fetch("/api/assistant", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, context_token: assistantContextToken, history }),
    });
    const body = await response.json();
    if (!response.ok || !body.success) throw new Error(body.error || "The assistant could not answer.");
    assistantMessages.push({ role: "assistant", content: body.answer });
    appendAssistantMessage("assistant", body.answer);
  } catch (err) {
    $("assistant-error").textContent = err.message || "The assistant could not answer.";
    $("assistant-error").hidden = false;
  } finally {
    $("assistant-send").disabled = false;
    assistantQuestion.focus();
  }
}

function appendAssistantMessage(role, text) {
  assistantWelcome.hidden = true;
  const row = el("div", `assistant-message-row chat-${role}`);
  row.appendChild(el("span", "assistant-message-label", role === "user" ? "You" : "Assistant"));
  row.appendChild(el("div", `chat-message chat-${role}`, text));
  const messages = $("assistant-messages");
  messages.appendChild(row);
  messages.parentElement.scrollTop = messages.parentElement.scrollHeight;
}

function resetAssistantConversation() {
  clear($("assistant-messages"));
  assistantWelcome.hidden = false;
}

function resetResolutionConfirmation() {
  resolvedConfirmation.checked = false;
  resolvedConfirmation.disabled = false;
  $("resolution-note").value = "";
  $("resolution-note").disabled = false;
  resolveButton.disabled = true;
  resolveButton.textContent = "Confirm resolved & save";
  $("resolution-status").textContent = "";
  $("resolution-status").className = "";
  $("resolution-status").hidden = true;
}

async function loadFile(file) {
  const chip = $("file-chip");
  const showChip = (message, bad) => { chip.hidden = false; chip.textContent = message; chip.classList.toggle("bad", !!bad); };
  const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
  if (!ALLOWED_EXTENSIONS.includes(extension)) { showChip(`Unsupported file type. Use ${ALLOWED_EXTENSIONS.join(", ")}`, true); return; }
  if (file.size > MAX_FILE_BYTES) { showChip("File too large (limit 2 MB)", true); return; }
  const content = await file.text();
  if (extension === ".json") {
    try { JSON.parse(content); } catch { showChip(`${file.name}: malformed JSON`, true); return; }
  }
  input.value = content;
  updateCharCount();
  showChip(`Loaded ${file.name} (${(file.size / 1000).toFixed(1)} KB)`, false);
}

async function refreshStatus() {
  const dot = $("status-dot");
  const text = $("status-text");
  try {
    const response = await fetch("/health");
    const health = await response.json();
    const s = health.services;
    const allUp = health.status === "healthy" && s.llm === "configured" && health.indexed_incidents > 0;
    dot.className = `dot ${allUp ? "dot-up" : "dot-degraded"}`;
    text.textContent = allUp ? "All systems operational" : "Degraded";
    const notes = [`API: ${s.api}`, `ChromaDB: ${s.chromadb} (${health.indexed_incidents} incidents)`,
      `Embedding model: ${s.embedding_model}`, `Groq: ${s.llm}`];
    if (!health.indexed_incidents) notes.push("Run scripts/ingest_incidents.py");
    if (s.llm !== "configured") notes.push("Set GROQ_API_KEY in .env");
    $("status").title = notes.join("\n");
  } catch {
    dot.className = "dot dot-down";
    text.textContent = "API unreachable";
  }
}

analyzeBtn.addEventListener("click", analyze);
$("clear-btn").addEventListener("click", () => {
  input.value = ""; $("file-chip").hidden = true; updateCharCount();
  $("analysis").hidden = true; $("evidence-panel").hidden = true; $("warnings-panel").hidden = true;
  $("resolution-panel").hidden = true;
  $("assistant-panel").hidden = true; assistantContextToken = ""; assistantMessages.length = 0;
  resetResolutionConfirmation();
  resetAssistantConversation(); $("assistant-error").hidden = true;
  showState("empty");
});
$("file-input").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) loadFile(file);
  event.target.value = ""; // allow re-selecting the same file
});
input.addEventListener("input", updateCharCount);
input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") analyze();
});
assistantForm.addEventListener("submit", askAssistant);
resolvedConfirmation.addEventListener("change", () => {
  resolveButton.disabled = !resolvedConfirmation.checked;
});
resolveButton.addEventListener("click", saveResolvedIncident);
document.querySelectorAll("[data-assistant-question]").forEach((button) => {
  button.addEventListener("click", () => {
    assistantQuestion.value = button.dataset.assistantQuestion;
    assistantQuestion.focus();
  });
});

updateCharCount();
refreshStatus();
setInterval(refreshStatus, 30000);

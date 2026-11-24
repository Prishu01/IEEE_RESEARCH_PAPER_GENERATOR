/**
 * main.js — IEEE Paper Generator frontend
 * Handles form submission, SSE progress stream, and result rendering.
 */

// ── API base: works whether opened as file:// or served by FastAPI ────────────
const API_BASE = (() => {
  if (window.location.protocol === "file:") return "http://localhost:8000";
  return window.location.origin; // same origin when served by FastAPI
})();

// ── DOM refs ──────────────────────────────────────────────────────────────────
const form            = document.getElementById("paperForm");
const generateBtn     = document.getElementById("generateBtn");
const btnText         = document.getElementById("btnText");
const btnSpinner      = document.getElementById("btnSpinner");
const progressSection = document.getElementById("progress-section");
const resultSection   = document.getElementById("result-section");
const stageLog        = document.getElementById("stage-log");
const formError       = document.getElementById("form-error");

const STAGE_IDS = {
  planning:   "step-planning",
  literature: "step-literature",
  writing:    "step-writing",
  diagram:    "step-diagram",
  formatting: "step-formatting",
  reviewing:  "step-reviewing",
};

// ── Form submit ───────────────────────────────────────────────────────────────
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!validateForm()) return;

  const payload = buildPayload();
  startUI();
  await streamGeneration(payload);
});

// ── Validation ────────────────────────────────────────────────────────────────
function validateForm() {
  let ok = true;
  const required = ["title", "problem_statement", "description", "technologies", "methodology"];
  required.forEach(id => {
    const el = document.getElementById(id);
    if (!el.value.trim()) {
      el.classList.add("invalid");
      ok = false;
    } else {
      el.classList.remove("invalid");
    }
  });
  if (!ok) {
    formError.classList.remove("hidden");
    formError.scrollIntoView({ behavior: "smooth", block: "center" });
  } else {
    formError.classList.add("hidden");
  }
  return ok;
}

// ── Payload builder ───────────────────────────────────────────────────────────
function buildPayload() {
  const val = id => document.getElementById(id).value.trim();
  const technologies = val("technologies")
    .split(",")
    .map(t => t.trim())
    .filter(Boolean);

  return {
    title:             val("title"),
    problem_statement: val("problem_statement"),
    description:       val("description"),
    technologies,
    methodology:       val("methodology"),
    dataset:           val("dataset")      || null,
    results:           val("results")      || null,
    author_names:      val("author_names") || null,
    affiliation:       val("affiliation")  || null,
    target_venue:      val("target_venue") || null,
  };
}

// ── UI state ──────────────────────────────────────────────────────────────────
function startUI() {
  btnText.textContent = "Generating…";
  btnSpinner.classList.remove("hidden");
  generateBtn.disabled = true;
  formError.classList.add("hidden");

  progressSection.classList.remove("hidden");
  resultSection.classList.add("hidden");

  // Hide download buttons until URLs are ready
  document.getElementById("download-docx").classList.add("hidden");
  document.getElementById("download-latex").classList.add("hidden");

  stageLog.innerHTML = "";

  // Reset all steps
  Object.values(STAGE_IDS).forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove("running", "done", "error");
    el.querySelector(".step-status").textContent = "waiting";
  });

  progressSection.scrollIntoView({ behavior: "smooth" });
}

function resetBtn() {
  btnText.textContent = "🚀 Generate Paper";
  btnSpinner.classList.add("hidden");
  generateBtn.disabled = false;
}

// ── SSE stream ────────────────────────────────────────────────────────────────
async function streamGeneration(payload) {
  try {
    const response = await fetch(`${API_BASE}/papers/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: "Unknown error" }));
      appendLog(`❌ API error ${response.status}: ${err.detail || JSON.stringify(err)}`, "error");
      resetBtn();
      return;
    }

    const reader  = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop(); // keep incomplete line

      for (const line of lines) {
        if (line.startsWith("data: ")) {
          const raw = line.slice(6).trim();
          if (!raw) continue;
          try {
            handleEvent(JSON.parse(raw));
          } catch (ex) {
            console.warn("SSE parse error:", ex, raw);
          }
        }
      }
    }
  } catch (err) {
    appendLog(`❌ Network error: ${err.message}`, "error");
    resetBtn();
  }
}

// ── Event handler ─────────────────────────────────────────────────────────────
function handleEvent(event) {
  const { stage, status, data } = event;

  if (stage === "error") {
    appendLog(`❌ ${data?.message || "Unknown pipeline error"}`, "error");
    // Mark the currently running step as error
    Object.values(STAGE_IDS).forEach(id => {
      const el = document.getElementById(id);
      if (el.classList.contains("running")) {
        el.classList.remove("running");
        el.classList.add("error");
        el.querySelector(".step-status").textContent = "error ✗";
      }
    });
    resetBtn();
    return;
  }

  if (stage === "done" && status === "completed") {
    renderResult(data);
    resetBtn();
    return;
  }

  const stepId = STAGE_IDS[stage];
  if (!stepId) return;

  const stepEl = document.getElementById(stepId);

  if (status === "started") {
    stepEl.classList.add("running");
    stepEl.querySelector(".step-status").textContent = "running…";
    appendLog(`▶ ${capitalize(stage)} started…`);
  } else if (status === "completed") {
    stepEl.classList.remove("running");
    stepEl.classList.add("done");
    stepEl.querySelector(".step-status").textContent = "done ✓";
    appendLog(stageCompletedMsg(stage, data));
  }
}

function stageCompletedMsg(stage, data) {
  switch (stage) {
    case "planning":
      return `✅ Planning — ${data?.sections?.length || 0} sections, ${data?.search_queries?.length || 0} queries, index terms: ${(data?.index_terms || []).join(", ")}`;
    case "literature":
      return `✅ Literature — ${data?.paper_count || 0} references retrieved`;
    case "writing":
      return `✅ Writing — ${data?.sections_drafted || 0} sections drafted (${data?.abstract_word_count || 0}-word abstract)`;
    case "diagram":
      return `✅ Diagram — ${data?.caption || (data?.skipped ? "Skipped" : "Architecture rendered")}`;
    case "formatting":
      return `✅ Formatting — DOCX + LaTeX exported`;
    case "reviewing":
      return `✅ Review — ${data?.passed ? "PASSED ✓" : "ISSUES FOUND ✗"} (${data?.warning_count || 0} notice(s))`;
    default:
      return `✅ ${capitalize(stage)} completed`;
  }
}

function appendLog(msg, type = "") {
  const line = document.createElement("div");
  line.className = "log-line" + (type ? ` log-${type}` : "");
  const time = new Date().toLocaleTimeString();
  line.textContent = `[${time}] ${msg}`;
  stageLog.appendChild(line);
  stageLog.scrollTop = stageLog.scrollHeight;
}

// ── Result rendering ──────────────────────────────────────────────────────────
function renderResult(data) {
  resultSection.classList.remove("hidden");
  resultSection.scrollIntoView({ behavior: "smooth" });

  document.getElementById("result-title").textContent = data.title;

  // Abstract
  document.getElementById("paper-abstract").textContent = data.abstract || "—";

  // Index terms
  document.getElementById("paper-terms").textContent =
    (data.index_terms || []).join(", ") || "—";

  // Diagram Preview (Fig. 1)
  const diagramContainer = document.getElementById("diagram-container");
  const diagramImg = document.getElementById("diagram-img");
  const diagramCap = document.getElementById("diagram-caption");
  const removeDiagBtn = document.getElementById("remove-diagram-btn");

  if (diagramContainer && diagramImg && diagramCap) {
    if (data.figure && (data.figure.url || data.figure.image_path)) {
      diagramContainer.classList.remove("hidden");
      diagramImg.src = data.figure.url || data.figure.image_path;
      diagramCap.textContent = `Fig. 1. ${data.figure.caption || "System Architecture and Workflow Overview"}`;
      if (removeDiagBtn) {
        removeDiagBtn.onclick = () => {
          diagramContainer.classList.add("hidden");
          appendLog("ℹ️ Diagram removed from preview.");
        };
      }
    } else {
      diagramContainer.classList.add("hidden");
    }
  }

  // Body sections
  const sectionsEl = document.getElementById("paper-sections");
  sectionsEl.innerHTML = "";
  (data.sections || []).forEach(sec => {
    if (["title", "abstract", "index terms"].includes(sec.section_name.toLowerCase())) return;
    const div = document.createElement("div");
    div.className = "paper-section body-section";
    const ph = sec.is_placeholder
      ? `<span class="placeholder-badge">⚠ Placeholder</span>`
      : "";
    div.innerHTML = `
      <h3>${escHtml(sec.section_name)}${ph}</h3>
      <p class="paper-text">${escHtml(sec.content)}</p>
    `;
    sectionsEl.appendChild(div);
  });

  // References
  const refList = document.getElementById("paper-references");
  refList.innerHTML = "";
  (data.references || []).forEach(ref => {
    const authors = (ref.authors || []).slice(0, 6).join(", ");
    const suffix  = (ref.authors || []).length > 6 ? " et al." : "";
    const year    = ref.year || "n.d.";
    const venue   = ref.venue ? `, ${ref.venue}` : "";
    const doi     = ref.doi   ? ` doi: ${ref.doi}` : (ref.url ? ` ${ref.url}` : "");
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="ref-num">[${ref.ref_number}]</span>
      ${escHtml(authors + suffix)}, "${escHtml(ref.title)}"${escHtml(venue)}, ${year}.${escHtml(doi)}
    `;
    refList.appendChild(li);
  });

  // Reviewer report
  const reportEl = document.getElementById("reviewer-report");
  const review   = data.reviewer_report || {};
  const passedHtml = review.passed
    ? `<div class="review-passed">✅ Review passed — paper is consistent and complete.</div>`
    : `<div class="review-failed">❌ Review found issues — please check below before submitting.</div>`;

  const warningsHtml = (review.warnings || []).map(w => {
    const icon = w.severity === "error" ? "❌" : w.severity === "warning" ? "⚠️" : "ℹ️";
    return `<div class="review-warning ${w.severity}">${icon} ${escHtml(w.message)}</div>`;
  }).join("");

  reportEl.innerHTML = passedHtml + (warningsHtml || "<p style='color:#6b7280;font-size:.88rem'>No warnings.</p>");

  // Download links — only shown when URLs are set
  const docxBtn  = document.getElementById("download-docx");
  const latexBtn = document.getElementById("download-latex");

  if (data.docx_url) {
    docxBtn.href = `${API_BASE}${data.docx_url}`;
    docxBtn.classList.remove("hidden");
  }
  if (data.latex_url) {
    latexBtn.href = `${API_BASE}${data.latex_url}`;
    latexBtn.classList.remove("hidden");
  }
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function capitalize(s) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function escHtml(s) {
  if (!s) return "";
  return String(s)
    .replace(/&/g,  "&amp;")
    .replace(/</g,  "&lt;")
    .replace(/>/g,  "&gt;")
    .replace(/"/g,  "&quot;")
    .replace(/'/g,  "&#39;");
}

/**
 * history.js — loads and displays previously generated papers
 */

const API_BASE = (() => {
  if (window.location.protocol === "file:") return "http://localhost:8000";
  return window.location.origin;
})();

const loadingEl = document.getElementById("history-loading");
const emptyEl   = document.getElementById("history-empty");
const tableEl   = document.getElementById("history-table");
const bodyEl    = document.getElementById("history-body");

(async function init() {
  try {
    const resp = await fetch(`${API_BASE}/papers/history?limit=50`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const { papers } = await resp.json();

    loadingEl.classList.add("hidden");

    if (!papers || papers.length === 0) {
      emptyEl.classList.remove("hidden");
      return;
    }

    tableEl.classList.remove("hidden");
    papers.forEach((p, i) => {
      const tr = document.createElement("tr");
      const created = p.created_at
        ? new Date(p.created_at).toLocaleString()
        : "—";

      // paper.docx_url and paper.latex_url are now both projected by the API
      const docxHref  = p.paper?.docx_url  ? `${API_BASE}${p.paper.docx_url}`  : null;
      const latexHref = p.paper?.latex_url ? `${API_BASE}${p.paper.latex_url}` : null;

      const dlButtons = [
        docxHref  ? `<a href="${escHtml(docxHref)}"  class="btn btn-secondary" style="font-size:.8rem;padding:.35rem .8rem">DOCX</a>`  : "",
        latexHref ? `<a href="${escHtml(latexHref)}" class="btn btn-secondary" style="font-size:.8rem;padding:.35rem .8rem">LaTeX</a>` : "",
      ].join(" ");

      tr.innerHTML = `
        <td>${i + 1}</td>
        <td class="title-cell">${escHtml(p.title)}</td>
        <td>${escHtml(created)}</td>
        <td>${dlButtons || "—"}</td>
        <td>
          <button class="btn btn-danger" style="font-size:.8rem;padding:.35rem .8rem"
                  data-id="${escHtml(p.paper_id)}">🗑 Delete</button>
        </td>
      `;
      // Use data attribute + event delegation instead of inline onclick to avoid XSS
      tr.querySelector("button[data-id]").addEventListener("click", function () {
        deletePaper(this.dataset.id, this);
      });

      bodyEl.appendChild(tr);
    });
  } catch (err) {
    loadingEl.textContent = `⚠️ Could not load history: ${err.message}`;
  }
})();

async function deletePaper(paperId, btn) {
  if (!confirm("Delete this paper from history?")) return;
  btn.disabled = true;
  try {
    const resp = await fetch(`${API_BASE}/papers/${encodeURIComponent(paperId)}`, {
      method: "DELETE",
    });
    if (resp.ok) {
      btn.closest("tr").remove();
      // Show empty state if table is now empty
      if (bodyEl.querySelectorAll("tr").length === 0) {
        tableEl.classList.add("hidden");
        emptyEl.classList.remove("hidden");
      }
    } else {
      alert("Failed to delete paper.");
      btn.disabled = false;
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
    btn.disabled = false;
  }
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

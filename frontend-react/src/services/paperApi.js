/**
 * paperApi.js — API service layer for the IEEE Paper Generator
 * Connects to the FastAPI backend via Vite's proxy (or directly).
 */

import { getStoredAuth } from './authApi';

const API_BASE = '/papers';
const GUEST_SESSION_KEY = 'ieee-guest-session';

export function getGuestSessionId() {
  try {
    let id = sessionStorage.getItem(GUEST_SESSION_KEY);
    if (!id || !/^[A-Za-z0-9_-]{8,64}$/.test(id)) {
      if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
        id = crypto.randomUUID().replace(/[^A-Za-z0-9_-]/g, '');
      } else {
        id = `g_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
      }
      sessionStorage.setItem(GUEST_SESSION_KEY, id);
    }
    return id;
  } catch (_) {
    return 'guest_fallback_session';
  }
}

export function getAuthHeaders() {
  const { token } = getStoredAuth();
  if (token) {
    return { Authorization: `Bearer ${token}` };
  }
  return { 'X-Guest-Session': getGuestSessionId() };
}

export async function downloadPaperFile(url, filename) {
  const res = await fetch(url, {
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    let detail = `Download failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = err.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
}

/**
 * Validate paper input against the backend schema.
 * POST /papers/validate
 * @param {object} payload - ResearchPaperInput fields
 * @returns {Promise<{ok: boolean, data: object, errors: string[]}>}
 */
export async function validatePaper(payload) {
  try {
    const res = await fetch(`${API_BASE}/validate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(payload),
    });

    if (res.ok) {
      const data = await res.json();
      return { ok: true, data, errors: [] };
    }

    // FastAPI validation error (422) or other HTTP error
    if (res.status === 502 || res.status === 503 || res.status === 504) {
      return {
        ok: false, data: null,
        errors: [`Backend unreachable (HTTP ${res.status}). Make sure the FastAPI server is running: cd backend && uvicorn main:app --reload --port 8000`],
      };
    }

    let errorDetail = `Server error ${res.status}`;
    try {
      const err = await res.json();
      if (Array.isArray(err.detail)) {
        // Pydantic validation errors
        const msgs = err.detail.map(e => {
          const field = e.loc?.slice(1).join(' → ') || 'field';
          return `${field}: ${e.msg}`;
        });
        return { ok: false, data: null, errors: msgs };
      }
      errorDetail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
    } catch (_) { /* fallback to status text */ }

    return { ok: false, data: null, errors: [errorDetail] };
  } catch (err) {
    // Network error
    return {
      ok: false,
      data: null,
      errors: [`Network error: ${err.message}. Is the backend running at port 8000?`],
    };
  }
}

/**
 * Stream paper generation via SSE.
 * POST /papers/generate — returns a StreamingResponse of SSE events.
 *
 * @param {object} payload - ResearchPaperInput fields
 * @param {function} onEvent - called with each parsed SSE event object
 * @param {function} onError - called with an error string
 * @param {AbortSignal} [signal] - optional AbortSignal to cancel the stream
 * @returns {Promise<void>}
 */
export async function generatePaperStream(payload, onEvent, onError, signal) {
  try {
    const res = await fetch(`${API_BASE}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(payload),
      signal,
    });

    if (!res.ok) {
      let msg = `Server error ${res.status}`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch (_) {}
      onError(msg);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop(); // keep trailing incomplete line

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const raw = line.slice(6).trim();
          if (!raw) continue;
          try {
            onEvent(JSON.parse(raw));
          } catch (ex) {
            console.warn('SSE parse error:', ex, raw);
          }
        }
      }
    }
  } catch (err) {
    if (err.name === 'AbortError') return;
    onError(`Network error: ${err.message}`);
  }
}

/**
 * Fetch saved paper history from MongoDB (returns [] when DB is unavailable).
 * GET /papers/history
 */
export async function fetchHistory(limit = 50, signal) {
  const res = await fetch(`${API_BASE}/history?limit=${limit}`, {
    headers: { ...getAuthHeaders() },
    signal,
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

/**
 * Delete a paper record by ID.
 * DELETE /papers/{paper_id}
 */
export async function deleteHistoryPaper(paperId) {
  const res = await fetch(`${API_BASE}/${encodeURIComponent(paperId)}`, {
    method: 'DELETE',
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    throw new Error(`Delete failed (HTTP ${res.status})`);
  }
  return res.json();
}

/**
 * Save edited abstract/sections and refresh all export files.
 * PUT /papers/{paper_id}
 */
export async function updatePaperSections(paperId, payload) {
  const res = await fetch(`${API_BASE}/${encodeURIComponent(paperId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Save failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

/**
 * Regenerate a single section via WriterAgent using the stored Fact Sheet.
 * POST /papers/{paper_id}/regenerate-section
 */
export async function regeneratePaperSection(paperId, sectionName) {
  const res = await fetch(`${API_BASE}/${encodeURIComponent(paperId)}/regenerate-section`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ section_name: sectionName }),
  });
  if (!res.ok) {
    let detail = `Regeneration failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export async function uploadPaperFigure(paperId, file, caption, sectionName) {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('caption', caption);
  fd.append('section_name', sectionName);
  const res = await fetch(`${API_BASE}/${encodeURIComponent(paperId)}/figures`, {
    method: 'POST',
    headers: { ...getAuthHeaders() },
    body: fd,
  });
  if (!res.ok) {
    let detail = `Upload failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export async function reorderPaperFigures(paperId, figures) {
  const res = await fetch(`${API_BASE}/${encodeURIComponent(paperId)}/figures/reorder`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ figures }),
  });
  if (!res.ok) {
    let detail = `Reorder failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export async function deletePaperFigure(paperId, figureId) {
  const res = await fetch(
    `${API_BASE}/${encodeURIComponent(paperId)}/figures/${encodeURIComponent(figureId)}`,
    {
      method: 'DELETE',
      headers: { ...getAuthHeaders() },
    },
  );
  if (!res.ok) {
    let detail = `Delete figure failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export async function updatePaperDiagram(paperId, spec) {
  const res = await fetch(
    `${API_BASE}/${encodeURIComponent(paperId)}/diagram`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(spec),
    },
  );
  if (!res.ok) {
    let detail = `Diagram update failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export async function uploadCustomDiagram(paperId, file, caption = '') {
  const fd = new FormData();
  fd.append('file', file);
  if (caption) fd.append('caption', caption);

  const res = await fetch(
    `${API_BASE}/${encodeURIComponent(paperId)}/diagram/upload`,
    {
      method: 'POST',
      headers: { ...getAuthHeaders() },
      body: fd,
    },
  );
  if (!res.ok) {
    let detail = `Custom diagram upload failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export async function paraphraseSentence(paperId, sectionName, sentence) {
  const res = await fetch(
    `${API_BASE}/${encodeURIComponent(paperId)}/paraphrase-sentence`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify({
        section_name: sectionName,
        sentence,
      }),
    },
  );
  if (!res.ok) {
    let detail = `Paraphrase failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

/**
 * Build the JSON payload from form state.
 * Converts technologies string to array, structures team authors, normalizes diagram_types,
 * and nullifies empty optional fields.
 */
export function buildPayload(form) {
  const technologies = (form.technologies || '')
    .split(',')
    .map(t => t.trim())
    .filter(Boolean);

  const rawAuthors = Array.isArray(form.authors) ? form.authors : [];
  const cleanedAuthors = rawAuthors
    .map(a => ({
      name:        a?.name?.trim() || null,
      department:  a?.department?.trim() || null,
      institution: a?.institution?.trim() || null,
      city:        a?.city?.trim() || null,
      country:     a?.country?.trim() || null,
      email:       a?.email?.trim() || null,
    }))
    .filter(a => a.name || a.department || a.institution || a.city || a.country || a.email);

  const authorNames = cleanedAuthors.map(a => a.name).filter(Boolean);
  const authorAffiliations = Array.from(
    new Set(
      cleanedAuthors
        .map(a => [a.department, a.institution, a.city, a.country].filter(Boolean).join(', '))
        .filter(Boolean),
    ),
  );

  const diagramTypes = Array.isArray(form.diagram_types)
    ? form.diagram_types.filter(Boolean)
    : (form.diagram_type ? [form.diagram_type] : ['architecture']);

  const domain = form.research_domain?.trim();
  const baseDesc = (form.description || '').trim();
  const description = (
    domain && baseDesc && !baseDesc.toLowerCase().includes(domain.toLowerCase())
      ? `${baseDesc} (Research domain: ${domain})`
      : (form.description || '')
  );

  return {
    title:             form.title,
    problem_statement: form.problem_statement,
    description,
    technologies,
    methodology:       form.methodology,
    dataset:             form.dataset?.trim() || null,
    results:             form.results?.trim() || null,
    target_venue:        form.target_venue?.trim() || null,
    authors:             cleanedAuthors.length ? cleanedAuthors : null,
    author_names:        authorNames.length ? authorNames.join(', ') : (form.author_names?.trim() || null),
    affiliation:         authorAffiliations.length ? authorAffiliations.join('; ') : (form.affiliation?.trim() || null),
    hardware_components: form.hardware_components?.trim() || null,
    key_parameters:      form.key_parameters?.trim() || null,
    num_experiments:     form.num_experiments?.trim() || null,
    evaluation_metrics:  form.evaluation_metrics?.trim() || null,
    tool_versions:       form.tool_versions?.trim() || null,
    limitations:         form.limitations?.trim() || null,
    future_work:         form.future_work?.trim() || null,
    diagram_types:       diagramTypes,
    diagram_type:        diagramTypes[0] || 'architecture',
  };
}

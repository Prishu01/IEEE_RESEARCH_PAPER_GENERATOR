import { useState, useEffect } from 'react';
import { RefreshCw, RotateCcw, Save, AlertTriangle, CheckCircle, Info, XCircle } from 'lucide-react';
import { updatePaperSections, regeneratePaperSection } from '../services/paperApi';

function normSec(name = '') {
  return name.replace(/^(?:[IVXLCDM]+\.\s*)+/i, '').trim().toLowerCase();
}

export default function SectionEditor({ paper, onDraftChange, onPaperSaved }) {
  const [abstractText, setAbstractText] = useState(paper?.abstract || '');
  const [sections, setSections] = useState(paper?.sections || []);
  const [saving, setSaving] = useState(false);
  const [regenTarget, setRegenTarget] = useState('');
  const [statusMsg, setStatusMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  useEffect(() => {
    setAbstractText(paper?.abstract || '');
    setSections(paper?.sections || []);
  }, [paper?.paper_id, paper?.abstract, paper?.sections]);

  if (!paper) return null;

  const warnings = paper?.reviewer_report?.warnings || [];
  const getWarningsForSection = (sectionName) => {
    const key = normSec(sectionName);
    return warnings.filter((w) => {
      if (w.section) {
        return normSec(w.section) === key || w.section.toLowerCase() === sectionName.toLowerCase();
      }
      return sectionName !== 'Abstract' && w.message.toLowerCase().includes(sectionName.toLowerCase());
    });
  };

  // Persist last generated snapshot to localStorage so Undo works across reloads
  const storageKey = `ieee_undo_${paper.paper_id}`;
  const getUndoBaseline = () => {
    if (paper.original_sections?.length || paper.original_abstract !== undefined) {
      return {
        abstract: paper.original_abstract ?? paper.abstract,
        sections: paper.original_sections ?? paper.sections,
      };
    }
    try {
      const cached = localStorage.getItem(storageKey);
      if (cached) return JSON.parse(cached);
    } catch (_) {}
    return null;
  };

  useEffect(() => {
    if (!paper?.paper_id) return;
    try {
      const existing = localStorage.getItem(storageKey);
      if (!existing && (paper.original_sections || paper.sections)) {
        localStorage.setItem(storageKey, JSON.stringify({
          abstract: paper.original_abstract ?? paper.abstract,
          sections: paper.original_sections ?? paper.sections,
        }));
      }
    } catch (_) {}
  }, [paper?.paper_id]); // eslint-disable-line react-hooks/exhaustive-deps

  const pushLiveDraft = (nextAbs, nextSecs) => {
    if (onDraftChange) {
      onDraftChange({
        ...paper,
        abstract: nextAbs,
        sections: nextSecs,
      });
    }
  };

  const handleAbstractEdit = (val) => {
    setAbstractText(val);
    setStatusMsg('');
    pushLiveDraft(val, sections);
  };

  const handleSectionEdit = (idx, val) => {
    const next = sections.map((s, i) => (
      i === idx ? { ...s, content: val, user_edited: true } : s
    ));
    setSections(next);
    setStatusMsg('');
    pushLiveDraft(abstractText, next);
  };

  const handleUndoSection = (secName) => {
    const base = getUndoBaseline();
    if (!base) return;
    setErrorMsg('');
    if (secName === 'Abstract') {
      const restored = base.abstract || '';
      setAbstractText(restored);
      pushLiveDraft(restored, sections);
      setStatusMsg('Reverted Abstract to last generated version. Click Save Edits to update exports.');
      return;
    }
    const orig = (base.sections || []).find((s) => normSec(s.section_name) === normSec(secName));
    if (!orig) return;
    const next = sections.map((s) => (
      normSec(s.section_name) === normSec(secName)
        ? { ...orig, user_edited: false }
        : s
    ));
    setSections(next);
    pushLiveDraft(abstractText, next);
    setStatusMsg(`Reverted "${secName}" to last generated version. Click Save Edits to update exports.`);
  };

  const handleSave = async () => {
    setSaving(true);
    setErrorMsg('');
    setStatusMsg('');
    try {
      const editedNames = sections.filter((s) => s.user_edited).map((s) => s.section_name);
      if (abstractText !== (paper.original_abstract ?? paper.abstract)) {
        editedNames.push('Abstract');
      }
      const updated = await updatePaperSections(paper.paper_id, {
        abstract: abstractText,
        sections,
        edited_sections: editedNames,
      });
      if (onPaperSaved) onPaperSaved(updated);
      setStatusMsg('Saved edits cleanly — citations aligned, reviewer re-run, and all exports updated.');
    } catch (err) {
      setErrorMsg(err.message || 'Failed to save edits.');
    } finally {
      setSaving(false);
    }
  };

  const handleRegenerate = async (sectionName) => {
    setRegenTarget(sectionName);
    setErrorMsg('');
    setStatusMsg('');
    try {
      const updated = await regeneratePaperSection(paper.paper_id, sectionName);
      if (onPaperSaved) onPaperSaved(updated);
      try {
        localStorage.setItem(storageKey, JSON.stringify({
          abstract: updated.original_abstract ?? updated.abstract,
          sections: updated.original_sections ?? updated.sections,
        }));
      } catch (_) {}
      setStatusMsg(`Regenerated "${sectionName}" using the approved Fact Sheet and updated exports.`);
    } catch (err) {
      setErrorMsg(err.message || `Failed to regenerate "${sectionName}".`);
    } finally {
      setRegenTarget('');
    }
  };

  const renderSectionWarnings = (secName) => {
    const items = getWarningsForSection(secName);
    if (!items.length) return null;
    return (
      <div style={{ marginTop: 8, display: 'flex', flexDirection: 'column', gap: 4 }}>
        {items.map((w, i) => (
          <div key={i} className={`review-warning-item ${w.severity}`} style={{ margin: 0, fontSize: '0.78rem' }}>
            {w.severity === 'error'
              ? <XCircle size={13} style={{ flexShrink: 0, marginTop: 2 }} />
              : w.severity === 'warning'
                ? <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 2 }} />
                : <Info size={13} style={{ flexShrink: 0, marginTop: 2 }} />
            }
            <span>{w.message}</span>
          </div>
        ))}
      </div>
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {paper.storage_mode !== 'mongodb' && (
        <div
          style={{
            padding: '10px 14px',
            borderRadius: 'var(--radius)',
            background: '#fffbeb',
            border: '1px solid #fcd34d',
            color: '#92400e',
            fontSize: '0.8rem',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <span>
            <strong>Temporary storage (MongoDB unavailable):</strong> your edits are kept in server memory for up to 24 hours and backed up in browser localStorage. Download exports before closing.
          </span>
        </div>
      )}

      {errorMsg && <div className="error-banner" role="alert">{errorMsg}</div>}
      {statusMsg && (
        <div className="success-banner" role="status">
          <CheckCircle size={15} style={{ flexShrink: 0 }} />
          <span>{statusMsg}</span>
        </div>
      )}

      {/* Abstract Editor */}
      <div style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius)', padding: 14, background: '#fff' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
          <strong style={{ fontSize: '0.9rem' }}>Abstract</strong>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            ({abstractText.trim() ? abstractText.trim().split(/\s+/).length : 0} words)
          </span>
          <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="btn btn-ghost"
              style={{ padding: '4px 10px', fontSize: '0.75rem' }}
              onClick={() => handleUndoSection('Abstract')}
              disabled={saving || !!regenTarget}
            >
              <RotateCcw size={12} /> Undo
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              style={{ padding: '4px 10px', fontSize: '0.75rem' }}
              onClick={() => handleRegenerate('Abstract')}
              disabled={saving || !!regenTarget}
            >
              <RefreshCw size={12} /> {regenTarget === 'Abstract' ? 'Regenerating…' : 'Regenerate this section'}
            </button>
          </div>
        </div>
        <textarea
          aria-label="Edit Abstract"
          className="form-textarea"
          rows={4}
          value={abstractText}
          onChange={(e) => handleAbstractEdit(e.target.value)}
        />
        {renderSectionWarnings('Abstract')}
      </div>

      {/* Body Section Editors */}
      {sections.map((sec, idx) => (
        <div
          key={sec.section_name}
          style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius)', padding: 14, background: '#fff' }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
            <strong style={{ fontSize: '0.9rem' }}>{sec.section_name}</strong>
            {sec.user_edited && (
              <span style={{
                fontSize: '0.7rem', fontWeight: 600, padding: '2px 8px',
                borderRadius: 999, background: '#dbeafe', color: '#1d4ed8',
              }}>
                User edited (kept as typed)
              </span>
            )}
            <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
              <button
                type="button"
                className="btn btn-ghost"
                style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                onClick={() => handleUndoSection(sec.section_name)}
                disabled={saving || !!regenTarget}
              >
                <RotateCcw size={12} /> Undo
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                onClick={() => handleRegenerate(sec.section_name)}
                disabled={saving || !!regenTarget}
              >
                <RefreshCw size={12} />
                {regenTarget === sec.section_name ? 'Regenerating…' : 'Regenerate this section'}
              </button>
            </div>
          </div>
          <textarea
            aria-label={`Edit ${sec.section_name}`}
            className="form-textarea"
            rows={5}
            value={sec.content}
            onChange={(e) => handleSectionEdit(idx, e.target.value)}
          />
          {renderSectionWarnings(sec.section_name)}
        </div>
      ))}

      {/* References view (auto-managed) */}
      <div style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius)', padding: 14, background: 'var(--page-bg)' }}>
        <div style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: 6 }}>
          References ({paper.references?.length || 0} cited — renumbered automatically in order of appearance on Save)
        </div>
        <ol className="paper-ref-list" style={{ margin: 0, paddingLeft: 18 }}>
          {(paper.references || []).map((r) => (
            <li key={r.ref_number} style={{ fontSize: '0.78rem', marginBottom: 4 }}>
              <strong>[{r.ref_number}]</strong> {(r.authors || []).slice(0, 4).join(', ')} — "{r.title}" ({r.year || 'n.d.'})
            </li>
          ))}
        </ol>
      </div>

      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
        <button
          type="button"
          className="btn btn-primary"
          onClick={handleSave}
          disabled={saving || !!regenTarget}
        >
          <Save size={15} />
          {saving ? 'Saving & Re-exporting…' : 'Save Edits & Update Exports'}
        </button>
      </div>
    </div>
  );
}

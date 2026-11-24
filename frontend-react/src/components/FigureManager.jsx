import { useState } from 'react';
import { ArrowDown, ArrowUp, ImagePlus, Trash2 } from 'lucide-react';
import {
  deletePaperFigure,
  reorderPaperFigures,
  uploadPaperFigure,
} from '../services/paperApi';

export default function FigureManager({ paper, onPaperUpdated }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [caption, setCaption] = useState('');
  const [sectionName, setSectionName] = useState(
    paper?.sections?.[0]?.section_name || 'V. Results and Discussion',
  );
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  if (!paper) return null;

  const figures = paper.figures?.length
    ? paper.figures
    : (paper.figure ? [paper.figure] : []);
  const sectionChoices = (paper.sections || []).map((s) => s.section_name);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setErrorMsg('Select a PNG or JPG image first.');
      return;
    }
    if (selectedFile.size > 5 * 1024 * 1024) {
      setErrorMsg('Image exceeds 5 MB limit.');
      return;
    }
    if (figures.length >= 10) {
      setErrorMsg('Maximum 10 figures allowed per paper.');
      return;
    }

    setBusy(true);
    setErrorMsg('');
    try {
      const updated = await uploadPaperFigure(
        paper.paper_id,
        selectedFile,
        caption.trim() || 'Uploaded experimental figure',
        sectionName,
      );
      setSelectedFile(null);
      setCaption('');
      if (onPaperUpdated) onPaperUpdated(updated);
    } catch (err) {
      setErrorMsg(err.message || 'Image upload failed.');
    } finally {
      setBusy(false);
    }
  };

  const pushReorder = async (nextList) => {
    setBusy(true);
    setErrorMsg('');
    try {
      const payload = nextList.map((f) => ({
        id: f.id,
        caption: f.caption,
        section_name: f.section_name,
      }));
      const updated = await reorderPaperFigures(paper.paper_id, payload);
      if (onPaperUpdated) onPaperUpdated(updated);
    } catch (err) {
      setErrorMsg(err.message || 'Failed to reorder figures.');
    } finally {
      setBusy(false);
    }
  };

  const handleMove = (idx, delta) => {
    const target = idx + delta;
    if (target < 0 || target >= figures.length) return;
    const copy = [...figures];
    const [item] = copy.splice(idx, 1);
    copy.splice(target, 0, item);
    pushReorder(copy);
  };

  const handleFieldUpdate = (idx, field, val) => {
    const copy = figures.map((f, i) => (i === idx ? { ...f, [field]: val } : f));
    pushReorder(copy);
  };

  const handleRemove = async (figureId) => {
    setBusy(true);
    setErrorMsg('');
    try {
      const updated = await deletePaperFigure(paper.paper_id, figureId);
      if (onPaperUpdated) onPaperUpdated(updated);
    } catch (err) {
      setErrorMsg(err.message || 'Failed to delete figure.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {errorMsg && <div className="error-banner" role="alert">{errorMsg}</div>}

      <form
        onSubmit={handleUpload}
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
          gap: 10,
          alignItems: 'end',
          padding: 12,
          borderRadius: 'var(--radius)',
          border: '1px solid var(--border)',
          background: 'var(--page-bg)',
        }}
      >
        <div>
          <label className="form-label" htmlFor="figure-upload-input">
            Image (PNG / JPG, max 5 MB)
          </label>
          <input
            id="figure-upload-input"
            type="file"
            accept="image/png,image/jpeg"
            className="form-input"
            onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
            disabled={busy || figures.length >= 10}
          />
        </div>
        <div>
          <label className="form-label" htmlFor="figure-caption-input">
            Caption
          </label>
          <input
            id="figure-caption-input"
            type="text"
            className="form-input"
            placeholder="e.g. Validation loss over epochs"
            value={caption}
            onChange={(e) => setCaption(e.target.value)}
            disabled={busy}
          />
        </div>
        <div>
          <label className="form-label" htmlFor="figure-section-select">
            Target Section
          </label>
          <select
            id="figure-section-select"
            className="form-input"
            value={sectionName}
            onChange={(e) => setSectionName(e.target.value)}
            disabled={busy}
          >
            {sectionChoices.map((secName) => (
              <option key={secName} value={secName}>{secName}</option>
            ))}
          </select>
        </div>
        <button
          type="submit"
          className="btn btn-primary"
          disabled={busy || figures.length >= 10}
        >
          <ImagePlus size={14} />
          Add Figure ({figures.length}/10)
        </button>
      </form>

      {figures.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {figures.map((fg, idx) => (
            <div
              key={fg.id}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 12,
                padding: 10,
                borderRadius: 'var(--radius)',
                border: '1px solid var(--border)',
                background: '#fff',
                flexWrap: 'wrap',
              }}
            >
              {(fg.url || fg.image_path) && (
                <img
                  src={fg.url || fg.image_path}
                  alt={fg.caption}
                  style={{ width: 64, height: 48, objectFit: 'contain', border: '1px solid var(--border)', borderRadius: 4 }}
                />
              )}
              <div style={{ flex: 1, minWidth: 180 }}>
                <div style={{ fontSize: '0.82rem', fontWeight: 700 }}>
                  Fig. {fg.figure_number || idx + 1}: {fg.caption}
                  {fg.is_diagram && (
                    <span style={{ marginLeft: 8, fontSize: '0.68rem', color: 'var(--primary)' }}>
                      [Generated Diagram]
                    </span>
                  )}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 2 }}>
                  Section: {fg.section_name || 'III. Methodology'}
                </div>
              </div>
              <select
                aria-label={`Section for Fig. ${fg.figure_number || idx + 1}`}
                className="form-input"
                style={{ width: 'auto', minWidth: 160 }}
                value={fg.section_name || 'III. Methodology'}
                onChange={(e) => handleFieldUpdate(idx, 'section_name', e.target.value)}
                disabled={busy}
              >
                {sectionChoices.map((secName) => (
                  <option key={secName} value={secName}>{secName}</option>
                ))}
              </select>
              <div style={{ display: 'flex', gap: 4 }}>
                <button
                  type="button"
                  className="btn btn-ghost"
                  style={{ padding: '4px 8px' }}
                  onClick={() => handleMove(idx, -1)}
                  disabled={busy || idx === 0}
                  title="Move up"
                >
                  <ArrowUp size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  style={{ padding: '4px 8px' }}
                  onClick={() => handleMove(idx, 1)}
                  disabled={busy || idx === figures.length - 1}
                  title="Move down"
                >
                  <ArrowDown size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  style={{ padding: '4px 8px', color: '#dc2626' }}
                  onClick={() => handleRemove(fg.id)}
                  disabled={busy}
                  title="Remove figure"
                >
                  <Trash2 size={13} />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

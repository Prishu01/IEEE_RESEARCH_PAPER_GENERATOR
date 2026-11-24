import { useEffect, useState } from 'react';
import { GitBranch, Plus, RefreshCw, Trash2, Upload } from 'lucide-react';
import { updatePaperDiagram, uploadCustomDiagram } from '../services/paperApi';

const DIAGRAM_TYPES = [
  { value: 'architecture', label: 'System Architecture' },
  { value: 'flowchart', label: 'Process Flowchart' },
  { value: 'data_flow', label: 'Data Flow Diagram' },
  { value: 'sequence', label: 'Sequence Diagram' },
];

export default function DiagramEditor({ paper, onPaperUpdated }) {
  const spec = paper?.diagram_spec;
  const [diagramType, setDiagramType] = useState(spec?.diagram_type || 'architecture');
  const [caption, setCaption] = useState(spec?.caption || 'System architecture diagram');
  const [nodes, setNodes] = useState(spec?.nodes || []);
  const [edges, setEdges] = useState(spec?.edges || []);
  const [customFile, setCustomFile] = useState(null);
  const [customCaption, setCustomCaption] = useState('');
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    const cur = paper?.diagram_spec;
    setDiagramType(cur?.diagram_type || 'architecture');
    setCaption(cur?.caption || paper?.figure?.caption || 'System architecture diagram');
    setNodes(Array.isArray(cur?.nodes) ? cur.nodes.map(n => ({ ...n })) : []);
    setEdges(Array.isArray(cur?.edges) ? cur.edges.map(e => ({ ...e })) : []);
    setErrorMsg('');
    setStatusMsg('');
  }, [paper?.paper_id, paper?.diagram_spec]);

  if (!paper) return null;

  const diagramFig = (paper.figures || []).find(f => f.is_diagram) || paper.figure;

  const updateNode = (idx, field, value) => {
    setNodes(prev => prev.map((n, i) => (i === idx ? { ...n, [field]: value } : n)));
  };

  const addNode = () => {
    if (nodes.length >= 10) return;
    let nextNum = nodes.length + 1;
    const existing = new Set(nodes.map(n => n.id));
    while (existing.has(`n${nextNum}`)) nextNum += 1;
    setNodes(prev => [...prev, { id: `n${nextNum}`, label: `Step ${nextNum}` }]);
  };

  const removeNode = (idx) => {
    if (nodes.length <= 1) return;
    const removedId = nodes[idx]?.id;
    setNodes(prev => prev.filter((_, i) => i !== idx));
    if (removedId) {
      setEdges(prev => prev.filter(e => e.from !== removedId && e.to !== removedId));
    }
  };

  const updateEdge = (idx, field, value) => {
    setEdges(prev => prev.map((e, i) => (i === idx ? { ...e, [field]: value } : e)));
  };

  const addEdge = () => {
    if (edges.length >= 14 || nodes.length === 0) return;
    const fromId = nodes[0]?.id || 'n1';
    const toId = nodes[Math.min(1, nodes.length - 1)]?.id || fromId;
    setEdges(prev => [...prev, { from: fromId, to: toId, label: '' }]);
  };

  const removeEdge = (idx) => {
    setEdges(prev => prev.filter((_, i) => i !== idx));
  };

  const handleRerender = async (e) => {
    e.preventDefault();
    setBusy(true);
    setErrorMsg('');
    setStatusMsg('');
    try {
      const updated = await updatePaperDiagram(paper.paper_id, {
        diagram_type: diagramType,
        caption,
        nodes,
        edges,
      });
      if (onPaperUpdated) onPaperUpdated(updated);
      setStatusMsg('Diagram re-rendered and exports updated.');
    } catch (err) {
      setErrorMsg(err.message || 'Failed to re-render diagram.');
    } finally {
      setBusy(false);
    }
  };

  const handleCustomUpload = async (e) => {
    e.preventDefault();
    if (!customFile) {
      setErrorMsg('Choose a PNG or JPG image to replace the diagram.');
      return;
    }
    setBusy(true);
    setErrorMsg('');
    setStatusMsg('');
    try {
      const updated = await uploadCustomDiagram(
        paper.paper_id,
        customFile,
        customCaption || caption,
      );
      setCustomFile(null);
      setCustomCaption('');
      const inputEl = document.getElementById('custom-diagram-input');
      if (inputEl) inputEl.value = '';
      if (onPaperUpdated) onPaperUpdated(updated);
      setStatusMsg('Custom diagram uploaded and embedded in exports.');
    } catch (err) {
      setErrorMsg(err.message || 'Custom diagram upload failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {errorMsg && <div className="error-banner" role="alert">{errorMsg}</div>}
      {statusMsg && (
        <div
          style={{
            padding: '8px 12px',
            borderRadius: 'var(--radius)',
            background: '#ECFDF5',
            border: '1px solid #A7F3D0',
            color: '#065F46',
            fontSize: '0.84rem',
          }}
        >
          {statusMsg}
        </div>
      )}

      {diagramFig?.url && (
        <div
          style={{
            padding: 10,
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius)',
            background: '#fff',
            textAlign: 'center',
          }}
        >
          <img
            src={diagramFig.url}
            alt={diagramFig.caption || 'System diagram'}
            style={{ maxWidth: '100%', maxHeight: 240, objectFit: 'contain' }}
          />
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 6 }}>
            Fig. {diagramFig.figure_number || 1}. {diagramFig.caption}
          </div>
        </div>
      )}

      {nodes.length > 0 ? (
        <form onSubmit={handleRerender} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
              gap: 10,
            }}
          >
            <div>
              <label className="form-label" htmlFor="diagram-type-select">Diagram Type</label>
              <select
                id="diagram-type-select"
                className="form-input"
                value={diagramType}
                onChange={e => setDiagramType(e.target.value)}
                disabled={busy}
              >
                {DIAGRAM_TYPES.map(t => (
                  <option key={t.value} value={t.value}>{t.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="form-label" htmlFor="diagram-caption-input">Figure Caption</label>
              <input
                id="diagram-caption-input"
                type="text"
                className="form-input"
                value={caption}
                onChange={e => setCaption(e.target.value)}
                disabled={busy}
              />
            </div>
          </div>

          {/* Nodes */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <span className="form-label" style={{ marginBottom: 0 }}>
                Nodes ({nodes.length}/10)
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={addNode}
                disabled={busy || nodes.length >= 10}
              >
                <Plus size={13} />
                Add Node
              </button>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {nodes.map((n, idx) => (
                <div
                  key={`${n.id}-${idx}`}
                  style={{ display: 'grid', gridTemplateColumns: '84px 1fr auto', gap: 6, alignItems: 'center' }}
                >
                  <input
                    type="text"
                    className="form-input"
                    value={n.id}
                    aria-label={`Node ${idx + 1} ID`}
                    onChange={e => updateNode(idx, 'id', e.target.value)}
                    disabled={busy}
                  />
                  <input
                    type="text"
                    className="form-input"
                    value={n.label}
                    aria-label={`Node ${idx + 1} label`}
                    onChange={e => updateNode(idx, 'label', e.target.value)}
                    disabled={busy}
                  />
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => removeNode(idx)}
                    disabled={busy || nodes.length <= 1}
                    title="Remove node"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>
          </div>

          {/* Edges */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <span className="form-label" style={{ marginBottom: 0 }}>
                Edges ({edges.length}/14)
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={addEdge}
                disabled={busy || edges.length >= 14 || nodes.length === 0}
              >
                <GitBranch size={13} />
                Add Edge
              </button>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {edges.map((edge, idx) => (
                <div
                  key={idx}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '96px 96px 1fr auto',
                    gap: 6,
                    alignItems: 'center',
                  }}
                >
                  <select
                    className="form-input"
                    value={edge.from}
                    aria-label={`Edge ${idx + 1} from`}
                    onChange={e => updateEdge(idx, 'from', e.target.value)}
                    disabled={busy}
                  >
                    {nodes.map(n => (
                      <option key={n.id} value={n.id}>{n.id}</option>
                    ))}
                  </select>
                  <select
                    className="form-input"
                    value={edge.to}
                    aria-label={`Edge ${idx + 1} to`}
                    onChange={e => updateEdge(idx, 'to', e.target.value)}
                    disabled={busy}
                  >
                    {nodes.map(n => (
                      <option key={n.id} value={n.id}>{n.id}</option>
                    ))}
                  </select>
                  <input
                    type="text"
                    className="form-input"
                    placeholder="Edge label (optional)"
                    value={edge.label || ''}
                    aria-label={`Edge ${idx + 1} label`}
                    onChange={e => updateEdge(idx, 'label', e.target.value)}
                    disabled={busy}
                  />
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => removeEdge(idx)}
                    disabled={busy}
                    title="Remove edge"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>
          </div>

          <div>
            <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>
              <RefreshCw size={14} />
              {busy ? 'Rendering…' : 'Re-render Diagram'}
            </button>
          </div>
        </form>
      ) : (
        <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
          No editable diagram spec is attached to this paper. You can upload a custom diagram below.
        </div>
      )}

      {/* Custom diagram image upload */}
      <form
        onSubmit={handleCustomUpload}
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
          <label className="form-label" htmlFor="custom-diagram-input">
            Upload Custom Diagram (PNG/JPG)
          </label>
          <input
            id="custom-diagram-input"
            type="file"
            accept=".png,.jpg,.jpeg,image/png,image/jpeg"
            onChange={e => setCustomFile(e.target.files?.[0] || null)}
            disabled={busy}
          />
        </div>
        <div>
          <label className="form-label" htmlFor="custom-diagram-caption">
            Custom Caption (optional)
          </label>
          <input
            id="custom-diagram-caption"
            type="text"
            className="form-input"
            placeholder="System architecture diagram"
            value={customCaption}
            onChange={e => setCustomCaption(e.target.value)}
            disabled={busy}
          />
        </div>
        <button type="submit" className="btn btn-ghost btn-sm" disabled={busy || !customFile}>
          <Upload size={14} />
          Replace Diagram
        </button>
      </form>
    </div>
  );
}

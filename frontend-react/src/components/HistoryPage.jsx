import { useState, useEffect } from 'react';
import { Clock, Trash2, AlertCircle, FileText, Code, Download } from 'lucide-react';
import { fetchHistory, deleteHistoryPaper } from '../services/paperApi';

export default function HistoryPage({ onNewPaper }) {
  const [papers, setPapers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [deletingId, setDeletingId] = useState(null);

  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      setLoading(true);
      setError('');
      try {
        const data = await fetchHistory(50, controller.signal);
        setPapers(data.papers || []);
      } catch (err) {
        if (err.name === 'AbortError') return;
        setError(`Could not load history: ${err.message}`);
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    load();
    return () => controller.abort();
  }, []);

  const handleDelete = async (paperId) => {
    if (!window.confirm('Delete this paper from history?')) return;
    setDeletingId(paperId);
    try {
      await deleteHistoryPaper(paperId);
      setPapers(prev => prev.filter(p => p.paper_id !== paperId));
    } catch (err) {
      setError(err.message);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="card">
      <div className="section-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16 }}>
        <div>
          <div className="section-eyebrow">Archive</div>
          <div className="section-title">Paper History</div>
          <div className="section-desc">
            Previously generated IEEE drafts stored in MongoDB (optional — shows empty when MongoDB is unavailable).
          </div>
        </div>
        {onNewPaper && (
          <button type="button" className="btn btn-primary" onClick={onNewPaper} style={{ flexShrink: 0 }}>
            New Paper
          </button>
        )}
      </div>

      {error && (
        <div className="error-banner" role="alert" style={{ marginBottom: 16 }}>
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>{error}</div>
        </div>
      )}

      {loading ? (
        <div style={{ padding: '32px 0', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Loading saved papers…
        </div>
      ) : papers.length === 0 ? (
        <div className="placeholder-page" style={{ padding: '40px 20px' }}>
          <div className="placeholder-page-icon">
            <Clock size={26} />
          </div>
          <div className="placeholder-page-title">No Saved Papers Yet</div>
          <div className="placeholder-page-desc">
            No history records were found. Generate a paper from New Paper (and connect MongoDB if you want persistent history).
          </div>
        </div>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left', color: 'var(--text-muted)' }}>
                <th style={{ padding: '10px 8px' }}>#</th>
                <th style={{ padding: '10px 8px' }}>Title</th>
                <th style={{ padding: '10px 8px' }}>Created</th>
                <th style={{ padding: '10px 8px' }}>Downloads</th>
                <th style={{ padding: '10px 8px' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {papers.map((p, idx) => {
                const created = p.created_at ? new Date(p.created_at).toLocaleString() : '—';
                const docxUrl = p.paper?.docx_url || `/papers/download/${p.paper_id}/docx`;
                const latexUrl = p.paper?.latex_url || `/papers/download/${p.paper_id}/latex`;
                const pdfUrl = p.paper?.pdf_url || `/papers/download/${p.paper_id}/pdf`;

                return (
                  <tr key={p.paper_id} style={{ borderBottom: '1px solid var(--border)' }}>
                    <td style={{ padding: '12px 8px', color: 'var(--text-muted)' }}>{idx + 1}</td>
                    <td style={{ padding: '12px 8px', fontWeight: 600, color: 'var(--text)' }}>
                      {p.title || 'Untitled Paper'}
                    </td>
                    <td style={{ padding: '12px 8px', color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
                      {created}
                    </td>
                    <td style={{ padding: '12px 8px' }}>
                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                        <a href={docxUrl} download className="btn-secondary-inline" style={{ display: 'inline-flex', alignItems: 'center', gap: 4, padding: '4px 10px', border: '1px solid var(--border)', borderRadius: 6, textDecoration: 'none', color: 'var(--text)', fontSize: '0.78rem' }}>
                          <FileText size={13} /> DOCX
                        </a>
                        <a href={latexUrl} download className="btn-secondary-inline" style={{ display: 'inline-flex', alignItems: 'center', gap: 4, padding: '4px 10px', border: '1px solid var(--border)', borderRadius: 6, textDecoration: 'none', color: 'var(--text)', fontSize: '0.78rem' }}>
                          <Code size={13} /> LaTeX
                        </a>
                        <a href={pdfUrl} download className="btn-secondary-inline" style={{ display: 'inline-flex', alignItems: 'center', gap: 4, padding: '4px 10px', border: '1px solid var(--border)', borderRadius: 6, textDecoration: 'none', color: 'var(--text)', fontSize: '0.78rem' }}>
                          <Download size={13} /> PDF
                        </a>
                      </div>
                    </td>
                    <td style={{ padding: '12px 8px' }}>
                      <button
                        type="button"
                        disabled={deletingId === p.paper_id}
                        onClick={() => handleDelete(p.paper_id)}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 4,
                          padding: '5px 10px',
                          fontSize: '0.78rem',
                          color: '#dc2626',
                          background: '#fef2f2',
                          border: '1px solid #fca5a5',
                          borderRadius: 6,
                          cursor: 'pointer',
                        }}
                      >
                        <Trash2 size={13} /> Delete
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

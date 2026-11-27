import { useState, useEffect } from 'react';
import { Clock, Trash2, AlertCircle, FileText, Code, Download, Search } from 'lucide-react';
import { fetchHistory, deleteHistoryPaper } from '../services/paperApi';

export default function HistoryPage({ onNewPaper }) {
  const [papers, setPapers] = useState([]);
  const [search, setSearch] = useState('');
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

  const filteredPapers = papers.filter(p => (
    !search.trim() || (p.title || '').toLowerCase().includes(search.trim().toLowerCase())
  ));

  return (
    <div className="card">
      <div className="section-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16 }}>
        <div>
          <div className="section-eyebrow">Archive</div>
          <div className="section-title">Paper History</div>
          <div className="section-desc">
            Previously generated IEEE drafts stored in MongoDB (shows empty when MongoDB is unavailable).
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

      {!loading && papers.length > 0 && (
        <div className="history-toolbar">
          <div className="history-search-wrap">
            <Search size={15} className="history-search-icon" />
            <input
              type="text"
              className="form-input history-search-input"
              placeholder="Search saved papers by title…"
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
          </div>
          <span className="form-hint" style={{ fontWeight: 600 }}>
            Showing {filteredPapers.length} of {papers.length} paper{papers.length === 1 ? '' : 's'}
          </span>
        </div>
      )}

      {loading ? (
        <div style={{ padding: '32px 0', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Loading saved papers…
        </div>
      ) : filteredPapers.length === 0 ? (
        <div className="placeholder-page" style={{ padding: '40px 20px' }}>
          <div className="placeholder-page-icon">
            <Clock size={26} />
          </div>
          <div className="placeholder-page-title">
            {papers.length === 0 ? 'No Saved Papers Yet' : 'No Matching Papers'}
          </div>
          <div className="placeholder-page-desc">
            {papers.length === 0
              ? 'No history records were found. Generate a paper from New Paper (and connect MongoDB for persistent history).'
              : 'Try a different search keyword.'}
          </div>
        </div>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          <table className="history-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Title</th>
                <th>Created</th>
                <th>Downloads</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredPapers.map((p, idx) => {
                const created = p.created_at ? new Date(p.created_at).toLocaleString() : '—';
                const docxUrl = p.paper?.docx_url || `/papers/download/${p.paper_id}/docx`;
                const latexUrl = p.paper?.latex_url || `/papers/download/${p.paper_id}/latex`;
                const pdfUrl = p.paper?.pdf_url || `/papers/download/${p.paper_id}/pdf`;

                return (
                  <tr key={p.paper_id}>
                    <td style={{ color: 'var(--text-muted)' }}>{idx + 1}</td>
                    <td style={{ fontWeight: 600, color: 'var(--text)' }}>
                      {p.title || 'Untitled Paper'}
                    </td>
                    <td style={{ color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
                      {created}
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                        <a href={docxUrl} download className="history-dl-btn">
                          <FileText size={13} /> DOCX
                        </a>
                        <a href={latexUrl} download className="history-dl-btn">
                          <Code size={13} /> LaTeX
                        </a>
                        <a href={pdfUrl} download className="history-dl-btn">
                          <Download size={13} /> PDF
                        </a>
                      </div>
                    </td>
                    <td>
                      <button
                        type="button"
                        disabled={deletingId === p.paper_id}
                        onClick={() => handleDelete(p.paper_id)}
                        className="btn btn-danger btn-sm"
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

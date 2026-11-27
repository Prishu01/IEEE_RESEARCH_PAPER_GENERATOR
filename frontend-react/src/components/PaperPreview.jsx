import { useState } from 'react';
import { FileText, AlertTriangle, CheckCircle, XCircle, Trash2 } from 'lucide-react';

function PlaceholderView() {
  return (
    <div className="paper-preview-placeholder">
      <div className="paper-placeholder-icon">
        <FileText size={28} />
      </div>
      <div className="paper-placeholder-title">Paper Preview</div>
      <div className="paper-placeholder-desc">
        Fill in the project details and click <strong>Generate Research Paper</strong> to
        see your IEEE-formatted draft appear here.
      </div>
    </div>
  );
}

function renderFormattedSectionBody(content) {
  const blocks = (content || '').split(/\n{2,}/).map(b => b.trim()).filter(Boolean);
  return blocks.map((blk, i) => {
    if (/^#{2,4}\s+/.test(blk)) {
      return (
        <div key={i} className="paper-subsection-heading">
          {blk.replace(/^#{2,4}\s+/, '')}
        </div>
      );
    }
    if ((blk.startsWith('$$') && blk.endsWith('$$')) || blk.startsWith('\\begin{equation')) {
      const cleaned = blk.replace(/^\$\$|\$\$$/g, '').trim();
      return (
        <div key={i} className="paper-equation-box">
          {cleaned}
        </div>
      );
    }
    return <p key={i} className="paper-section-text" style={{ marginBottom: 8 }}>{blk}</p>;
  });
}

function PaperDoc({ paper }) {
  const { title, abstract, index_terms, sections, references, reviewer_report, figure, figures } = paper;
  const [hiddenIds, setHiddenIds] = useState({});

  const figList = (figures && figures.length > 0)
    ? figures
    : (figure && (figure.url || figure.image_path) ? [figure] : []);

  const abstractWords = (abstract || '').trim() ? abstract.trim().split(/\s+/).length : 0;
  const bodySectionsCount = (sections || []).filter(
    sec => !['title', 'abstract', 'index terms', 'references'].includes(sec.section_name.toLowerCase())
  ).length;

  return (
    <div className="paper-doc paper-sheet">
      <div className="paper-meta-bar">
        <span className="paper-meta-chip">{abstractWords}w abstract</span>
        <span className="paper-meta-chip">{bodySectionsCount} sections</span>
        <span className="paper-meta-chip">{references?.length || 0} references</span>
        <span className="paper-meta-chip">{figList.length} figures</span>
        <span className={`paper-meta-chip${paper.storage_mode === 'mongodb' ? ' mongo' : ''}`}>
          {paper.storage_mode === 'mongodb' ? 'Saved in MongoDB' : 'Session draft'}
        </span>
      </div>

      {/* Title block */}
      <div className="paper-doc-title">{title}</div>
      {paper.author_names && (
        <div className="paper-doc-authors">{paper.author_names}</div>
      )}
      {paper.affiliation && (
        <div className="paper-doc-affiliation">{paper.affiliation}</div>
      )}
      <hr className="paper-doc-divider" />

      {/* Abstract */}
      {abstract && (
        <>
          <div className="paper-section-heading">Abstract</div>
          <p className="paper-section-text">{abstract}</p>
        </>
      )}

      {/* Index Terms */}
      {index_terms?.length > 0 && (
        <p className="paper-index-terms" style={{ marginTop: 12 }}>
          <strong>Index Terms — </strong>
          {index_terms.join(', ')}
        </p>
      )}

      <hr className="paper-doc-divider" />

      {/* Figures (Diagram + Uploaded Images) */}
      {figList
        .filter((fg) => (fg.url || fg.image_path) && !hiddenIds[fg.id])
        .map((fg, i) => {
          const figNum = fg.figure_number || i + 1;
          return (
            <div
              key={fg.id || i}
              id={i === 0 ? 'diagram-container' : `figure-container-${figNum}`}
              style={{
                textAlign: 'center',
                margin: '16px 0 20px',
                padding: '14px',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius)',
                background: '#fff',
              }}
            >
              <div className="paper-section-heading" style={{ marginBottom: 10 }}>
                {fg.is_diagram ? `System Architecture (Fig. ${figNum})` : `Figure (Fig. ${figNum})`}
              </div>
              <img
                id={i === 0 ? 'diagram-img' : `figure-img-${figNum}`}
                src={fg.url || fg.image_path}
                alt={fg.caption || `Figure ${figNum}`}
                style={{ maxWidth: '100%', height: 'auto', borderRadius: 6 }}
              />
              <p
                id={i === 0 ? 'diagram-caption' : `figure-caption-${figNum}`}
                style={{
                  fontSize: '0.82rem',
                  fontWeight: 500,
                  color: 'var(--text-secondary)',
                  marginTop: 8,
                  marginBottom: 10,
                }}
              >
                Fig. {figNum}. {fg.caption || 'System Architecture and Workflow Overview'}
              </p>
              <button
                type="button"
                id={i === 0 ? 'remove-diagram-btn' : undefined}
                onClick={() => setHiddenIds((prev) => ({ ...prev, [fg.id]: true }))}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '6px 12px',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  color: '#dc2626',
                  background: '#fef2f2',
                  border: '1px solid #fca5a5',
                  borderRadius: 'var(--radius)',
                  cursor: 'pointer',
                }}
              >
                <Trash2 size={13} />
                Hide from preview
              </button>
            </div>
          );
        })}

      {/* Body Sections */}
      {(sections || [])
        .filter(sec => !['title', 'abstract', 'index terms'].includes(sec.section_name.toLowerCase()))
        .map((sec, idx) => {
          const cleanName = sec.section_name.replace(/^(?:[IVXLCDM]+\.\s*)+/i, '').trim();
          return (
            <div key={idx} style={{ marginBottom: 16 }}>
              <div className="paper-section-heading">
                {`${romanOrNum(idx)}. ${cleanName.toUpperCase()}`}
                {sec.is_placeholder && (
                  <span className="paper-placeholder-badge">
                    <AlertTriangle size={9} />
                    Placeholder
                  </span>
                )}
              </div>
              {renderFormattedSectionBody(sec.content)}
            </div>
          );
        })}

      {/* References */}
      {references?.length > 0 && (
        <>
          <div className="paper-section-heading">References</div>
          <ol className="paper-ref-list">
            {references.map(ref => {
              const authors = (ref.authors || []).slice(0, 5).join(', ');
              const etAl = (ref.authors || []).length > 5 ? ' et al.' : '';
              const year = ref.year || 'n.d.';
              const venue = ref.venue ? `, ${ref.venue}` : '';
              const doi = ref.doi ? ` doi: ${ref.doi}` : (ref.url ? ` ${ref.url}` : '');
              return (
                <li key={ref.ref_number} className="paper-ref-item">
                  <span className="paper-ref-num">[{ref.ref_number}]</span>
                  <span>
                    {authors}{etAl}, "{ref.title}"{venue}, {year}.{doi}
                  </span>
                </li>
              );
            })}
          </ol>
        </>
      )}

      {/* Reviewer Report */}
      {reviewer_report && (
        <>
          <hr className="paper-doc-divider" />
          <div className="paper-section-heading">Reviewer Report</div>
          <div className="paper-reviewer-report">
            {reviewer_report.passed ? (
              <div className="review-passed-banner">
                <CheckCircle size={16} />
                Review passed — paper is consistent and complete.
              </div>
            ) : (
              <div className="review-failed-banner">
                <XCircle size={16} />
                Review found issues — check before submitting.
              </div>
            )}
            {(reviewer_report.warnings || []).map((w, i) => (
              <div key={i} className={`review-warning-item ${w.severity}`}>
                {w.severity === 'error' ? '❌' : w.severity === 'warning' ? '⚠️' : 'ℹ️'}
                {w.message}
              </div>
            ))}
            {(!reviewer_report.warnings || reviewer_report.warnings.length === 0) && (
              <div style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>No warnings.</div>
            )}
          </div>
        </>
      )}
    </div>
  );
}

// Returns roman numeral for section number
function romanOrNum(i) {
  const nums = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'];
  return nums[i] || i + 1;
}

export default function PaperPreview({ paper }) {
  return (
    <div className="paper-preview">
      {paper ? <PaperDoc key={paper.paper_id || paper.title} paper={paper} /> : <PlaceholderView />}
    </div>
  );
}

import { FileText, AlertTriangle, CheckCircle, XCircle } from 'lucide-react';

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

function PaperDoc({ paper }) {
  const { title, abstract, index_terms, sections, references, reviewer_report } = paper;

  return (
    <div className="paper-doc">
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

      {/* Body Sections */}
      {(sections || []).map((sec, i) => {
        const skip = ['title', 'abstract', 'index terms'].includes(sec.section_name.toLowerCase());
        if (skip) return null;
        return (
          <div key={i} style={{ marginBottom: 16 }}>
            <div className="paper-section-heading">
              {`${romanOrNum(i)} . ${sec.section_name.toUpperCase()}`}
              {sec.is_placeholder && (
                <span className="paper-placeholder-badge">
                  <AlertTriangle size={9} />
                  Placeholder
                </span>
              )}
            </div>
            <p className="paper-section-text">{sec.content}</p>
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
      {paper ? <PaperDoc paper={paper} /> : <PlaceholderView />}
    </div>
  );
}

import { useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, Sparkles } from 'lucide-react';
import { paraphraseSentence } from '../services/paperApi';

const DEFAULT_DISCLAIMER =
  'Basic internal similarity check. It does not replace a dedicated plagiarism checker and gives no guarantee of originality.';

export default function SimilarityReport({ paper, onPaperUpdated }) {
  const [paraphrasingKey, setParaphrasingKey] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  if (!paper?.similarity_report) return null;

  const report = paper.similarity_report;
  const sections = report.sections || [];
  const flaggedList = report.flagged_sentences || [];
  const similarTopicList = report.similar_topic_sentences || [];

  const handleParaphrase = async (item, idx) => {
    const key = `${item.section_name}::${idx}`;
    setParaphrasingKey(key);
    setErrorMsg('');
    setStatusMsg('');
    try {
      const updated = await paraphraseSentence(
        paper.paper_id,
        item.section_name,
        item.sentence,
      );
      if (onPaperUpdated) onPaperUpdated(updated);
      setStatusMsg(`Paraphrased sentence in "${item.section_name}" and re-checked similarity.`);
    } catch (err) {
      setErrorMsg(err.message || 'Failed to paraphrase sentence.');
    } finally {
      setParaphrasingKey('');
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Mandatory honest disclaimer */}
      <div
        role="note"
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          gap: 10,
          padding: '10px 14px',
          borderRadius: 'var(--radius)',
          background: '#FEF3C7',
          border: '1px solid #FCD34D',
          color: '#92400E',
          fontSize: '0.84rem',
          lineHeight: 1.45,
        }}
      >
        <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>{report.disclaimer || DEFAULT_DISCLAIMER}</div>
      </div>

      {/* Method used & summary status */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 10,
          fontSize: '0.83rem',
          color: 'var(--text-secondary)',
        }}
      >
        <div>
          <strong>Method used:</strong> {report.method_used}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontWeight: 600, flexWrap: 'wrap' }}>
          {report.total_flagged > 0 ? (
            <span style={{ color: '#B45309', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <AlertTriangle size={15} />
              {report.total_flagged} high-overlap sentence(s)
            </span>
          ) : (
            <span style={{ color: 'var(--success)', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <CheckCircle2 size={15} />
              0 high-overlap sentences detected
            </span>
          )}
          {(report.total_similar_topic || 0) > 0 && (
            <span style={{ color: '#1D4ED8', fontWeight: 500 }}>
              • {report.total_similar_topic} similar-topic (info)
            </span>
          )}
        </div>
      </div>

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

      {/* Per-section breakdown */}
      {sections.length > 0 && (
        <div
          style={{
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius)',
            overflow: 'hidden',
          }}
        >
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
            <thead>
              <tr style={{ background: 'var(--page-bg)', textAlign: 'left', color: 'var(--text-muted)' }}>
                <th style={{ padding: '8px 10px' }}>Section</th>
                <th style={{ padding: '8px 10px' }}>Sentences</th>
                <th style={{ padding: '8px 10px' }}>High Overlap</th>
                <th style={{ padding: '8px 10px' }}>Similar Topic</th>
                <th style={{ padding: '8px 10px' }}>Max 6-gram</th>
                <th style={{ padding: '8px 10px' }}>Max Topic Similarity</th>
              </tr>
            </thead>
            <tbody>
              {sections.map((sec) => (
                <tr key={sec.section_name} style={{ borderTop: '1px solid var(--border)' }}>
                  <td style={{ padding: '7px 10px', fontWeight: 600 }}>{sec.section_name}</td>
                  <td style={{ padding: '7px 10px' }}>{sec.total_sentences}</td>
                  <td
                    style={{
                      padding: '7px 10px',
                      fontWeight: sec.flagged_count > 0 ? 700 : 400,
                      color: sec.flagged_count > 0 ? '#B45309' : 'inherit',
                    }}
                  >
                    {sec.flagged_count}
                  </td>
                  <td style={{ padding: '7px 10px', color: (sec.similar_topic_count || 0) > 0 ? '#1D4ED8' : 'inherit' }}>
                    {sec.similar_topic_count || 0}
                  </td>
                  <td style={{ padding: '7px 10px' }}>{Math.round((sec.max_ngram_overlap || 0) * 100)}%</td>
                  <td style={{ padding: '7px 10px' }}>{(sec.max_semantic_score || 0).toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Tier 1: High overlap sentences with paraphrase trigger */}
      {flaggedList.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>High Overlap — Paraphrase Recommended</div>
          {flaggedList.map((item, idx) => {
            const key = `${item.section_name}::${idx}`;
            const isBusy = paraphrasingKey === key;
            return (
              <div
                key={key}
                style={{
                  padding: 12,
                  borderRadius: 'var(--radius)',
                  border: '1px solid #FCD34D',
                  background: '#FFFBEB',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#92400E' }}>
                    {item.section_name}
                  </span>
                  <span style={{ fontSize: '0.76rem', color: '#78350F' }}>
                    {item.reason}
                  </span>
                </div>
                <div style={{ fontSize: '0.85rem', color: 'var(--text-primary)' }}>
                  “{item.sentence}”
                </div>
                {item.matched_ref_title && (
                  <div style={{ fontSize: '0.77rem', color: 'var(--text-muted)' }}>
                    Closest reference: {item.matched_ref_number ? `[${item.matched_ref_number}] ` : ''}{item.matched_ref_title}
                  </div>
                )}
                <div>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={!!paraphrasingKey}
                    onClick={() => handleParaphrase(item, idx)}
                  >
                    <Sparkles size={13} />
                    {isBusy ? 'Paraphrasing…' : 'Paraphrase this sentence'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Tier 2: Similar topic sentences (informational only, no paraphrase action) */}
      {similarTopicList.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontSize: '0.84rem', fontWeight: 600, color: '#1E3A8A' }}>
            Similar Topic — Informational Only
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            These sentences share domain topics or technical terminology with retrieved abstracts and are not flagged as copied wording.
          </div>
          {similarTopicList.map((item, idx) => (
            <div
              key={`${item.section_name}::topic::${idx}`}
              style={{
                padding: 12,
                borderRadius: 'var(--radius)',
                border: '1px solid #BFDBFE',
                background: '#EFF6FF',
                display: 'flex',
                flexDirection: 'column',
                gap: 6,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#1E40AF' }}>
                  {item.section_name}
                </span>
                <span style={{ fontSize: '0.76rem', color: '#1D4ED8' }}>
                  {item.reason}
                </span>
              </div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-primary)' }}>
                “{item.sentence}”
              </div>
              {item.matched_ref_title && (
                <div style={{ fontSize: '0.77rem', color: 'var(--text-muted)' }}>
                  Closest reference: {item.matched_ref_number ? `[${item.matched_ref_number}] ` : ''}{item.matched_ref_title}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

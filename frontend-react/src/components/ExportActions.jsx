import { useState } from 'react';
import { Download, FileText, Code, BookOpen, AlertCircle } from 'lucide-react';
import { downloadPaperFile } from '../services/paperApi';

const EXPORT_BUTTONS = [
  {
    id: 'docx',
    label: 'Download DOCX',
    sublabel: 'Word document',
    icon: FileText,
    iconBg: '#dbeafe',
    iconColor: '#1d4ed8',
    urlKey: 'docx_url',
    mimeType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    filename: 'paper.docx',
  },
  {
    id: 'pdf',
    label: 'Download PDF',
    sublabel: 'PDF format',
    icon: Download,
    iconBg: '#fee2e2',
    iconColor: '#b91c1c',
    urlKey: 'pdf_url',
    mimeType: 'application/pdf',
    filename: 'paper.pdf',
  },
  {
    id: 'latex',
    label: 'Download LaTeX',
    sublabel: 'IEEEtran .zip',
    icon: Code,
    iconBg: '#ede9fe',
    iconColor: '#6d28d9',
    urlKey: 'latex_url',
    mimeType: 'application/zip',
    filename: 'paper_latex.zip',
  },
  {
    id: 'markdown',
    label: 'Download Markdown',
    sublabel: 'IEEE .md draft',
    icon: BookOpen,
    iconBg: '#d1fae5',
    iconColor: '#065f46',
    urlKey: 'markdown_url',
    mimeType: 'text/markdown',
    filename: 'paper.md',
  },
];

export default function ExportActions({ paper }) {
  const [downloadingId, setDownloadingId] = useState('');
  const [downloadError, setDownloadError] = useState('');

  const handleDownload = async (id, url, filename) => {
    setDownloadError('');
    setDownloadingId(id);
    try {
      await downloadPaperFile(url, filename);
    } catch (err) {
      setDownloadError(err.message || 'Download failed.');
    } finally {
      setDownloadingId('');
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div className="export-grid">
      {EXPORT_BUTTONS.map(btn => {
        const Icon = btn.icon;
        const url = btn.urlKey && paper?.[btn.urlKey]
          ? paper[btn.urlKey]
          : null;

        const isAvailable = !!url;
        const isDisabled = !isAvailable;
        const isBusy = downloadingId === btn.id;
        const sublabel = isBusy
          ? 'Preparing download…'
          : btn.id === 'pdf' && paper
            ? (paper.pdf_method === 'pdflatex' ? 'Compiled via pdflatex (LaTeX)' : 'Built via ReportLab fallback')
            : btn.sublabel;

        if (isAvailable) {
          return (
            <button
              key={btn.id}
              type="button"
              disabled={isBusy}
              onClick={() => handleDownload(btn.id, url, btn.filename)}
              className="export-btn-card"
              aria-label={btn.label}
            >
              <div
                className="export-btn-icon"
                style={{ background: btn.iconBg, color: btn.iconColor }}
              >
                <Icon size={20} />
              </div>
              <div className="export-btn-label">{btn.label}</div>
              <div className="export-btn-sublabel">{sublabel}</div>
            </button>
          );
        }

        return (
          <div
            key={btn.id}
            className={`export-btn-card${isDisabled ? ' disabled' : ''}`}
            aria-disabled="true"
            title="Generate a paper first"
          >
            <div
              className="export-btn-icon"
              style={{ background: btn.iconBg, color: btn.iconColor, opacity: 0.6 }}
            >
              <Icon size={20} />
            </div>
            <div className="export-btn-label">{btn.label}</div>
            <div className="export-btn-sublabel">{sublabel}</div>
          </div>
        );
      })}
      </div>
      {downloadError && (
        <div className="error-banner" role="alert" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <AlertCircle size={15} style={{ flexShrink: 0 }} />
          <span>{downloadError}</span>
        </div>
      )}
      {paper && paper.pdf_method !== 'pdflatex' && paper.pdf_fallback_reason && (
        <div
          role="status"
          style={{
            padding: '8px 12px',
            borderRadius: 'var(--radius)',
            background: '#FEF3C7',
            border: '1px solid #FCD34D',
            color: '#92400E',
            fontSize: '0.82rem',
            lineHeight: 1.45,
          }}
        >
          LaTeX compilation (pdflatex) failed ({paper.pdf_fallback_reason}); using the ReportLab fallback PDF instead.
        </div>
      )}
    </div>
  );
}

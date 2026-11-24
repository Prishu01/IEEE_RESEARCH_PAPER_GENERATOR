import { Download, FileText, Code, BookOpen, ExternalLink } from 'lucide-react';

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
    comingSoon: true,
  },
  {
    id: 'latex',
    label: 'Download LaTeX',
    sublabel: 'IEEEtran .tex',
    icon: Code,
    iconBg: '#ede9fe',
    iconColor: '#6d28d9',
    urlKey: 'latex_url',
    mimeType: 'application/x-tex',
    filename: 'paper.tex',
  },
  {
    id: 'citations',
    label: 'View Citations',
    sublabel: 'Reference list',
    icon: BookOpen,
    iconBg: '#d1fae5',
    iconColor: '#065f46',
    urlKey: null,
    comingSoon: true,
  },
];

export default function ExportActions({ paper }) {
  const API_BASE = 'http://127.0.0.1:8000';

  return (
    <div className="export-grid">
      {EXPORT_BUTTONS.map(btn => {
        const Icon = btn.icon;
        const url = btn.urlKey && paper?.[btn.urlKey]
          ? `${API_BASE}${paper[btn.urlKey]}`
          : null;

        const isAvailable = !!url && !btn.comingSoon;
        const isDisabled = btn.comingSoon || (!paper && !btn.comingSoon);

        if (isAvailable) {
          return (
            <a
              key={btn.id}
              href={url}
              download={btn.filename}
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
              <div className="export-btn-sublabel">{btn.sublabel}</div>
            </a>
          );
        }

        return (
          <div
            key={btn.id}
            className={`export-btn-card${isDisabled ? ' disabled' : ''}`}
            aria-disabled="true"
            title={btn.comingSoon ? 'Coming soon' : 'Generate a paper first'}
          >
            <div
              className="export-btn-icon"
              style={{ background: btn.iconBg, color: btn.iconColor, opacity: 0.6 }}
            >
              <Icon size={20} />
            </div>
            <div className="export-btn-label">{btn.label}</div>
            {btn.comingSoon
              ? <span className="coming-soon-chip">Coming Soon</span>
              : <div className="export-btn-sublabel">{btn.sublabel}</div>
            }
          </div>
        );
      })}
    </div>
  );
}

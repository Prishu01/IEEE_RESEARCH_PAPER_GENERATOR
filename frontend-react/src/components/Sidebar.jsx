import { FileText, Plus, Clock, BookOpen, Settings, Layers } from 'lucide-react';

const NAV_ITEMS = [
  { id: 'generate',  label: 'New Paper', icon: Plus,     badge: null },
  { id: 'history',   label: 'History',   icon: Clock,    badge: null },
  { id: 'papers',    label: 'My Papers', icon: BookOpen, badge: null },
  { id: 'templates', label: 'Templates', icon: Layers,   badge: 'Soon' },
  { id: 'settings',  label: 'Settings',  icon: Settings, badge: null },
];

const IEEE_FEATURES = [
  'Structured Sections',
  'Citation Verification',
  'IEEE Template',
  'DOCX / LaTeX Export',
];

export default function Sidebar({ activePage, onNavigate }) {
  return (
    <aside className="sidebar">
      {/* Logo */}
      <div className="sidebar-logo">
        <div className="sidebar-logo-icon">
          <FileText size={18} color="#fff" />
        </div>
        <div>
          <div className="sidebar-logo-name">IEEE Paper Generator</div>
          <div className="sidebar-logo-sub">Multi-Agent AI Pipeline</div>
        </div>
      </div>

      {/* Navigation */}
      <div className="sidebar-section-label">Workspace</div>
      <nav className="sidebar-nav">
        {NAV_ITEMS.map(({ id, label, icon: Icon, badge }) => (
          <button
            key={id}
            className={`sidebar-nav-item${activePage === id ? ' active' : ''}`}
            onClick={() => onNavigate(id)}
          >
            <Icon size={16} />
            {label}
            {badge && <span className="sidebar-nav-badge">{badge}</span>}
          </button>
        ))}
      </nav>

      <div className="sidebar-spacer" />

      {/* IEEE Info Card */}
      <div className="sidebar-info-card">
        <div className="sidebar-info-card-title">IEEE Format</div>
        {IEEE_FEATURES.map(f => (
          <div className="sidebar-info-feature" key={f}>
            <span className="sidebar-info-dot" />
            {f}
          </div>
        ))}
      </div>
    </aside>
  );
}

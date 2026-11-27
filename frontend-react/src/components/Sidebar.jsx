import { Plus, Clock, BookOpen, Settings, Layers, LogOut, X } from 'lucide-react';
import BrandLogo from './BrandLogo';

const NAV_ITEMS = [
  { id: 'generate',  label: 'New Paper', icon: Plus,     badge: null },
  { id: 'history',   label: 'History',   icon: Clock,    badge: null },
  { id: 'papers',    label: 'My Papers', icon: BookOpen, badge: null },
  { id: 'templates', label: 'Templates', icon: Layers,   badge: 'Soon' },
  { id: 'settings',  label: 'Settings',  icon: Settings, badge: null },
];

export default function Sidebar({
  activePage,
  onNavigate,
  isOpen = false,
  onClose,
  user = null,
  onSignOut,
}) {
  const handleNavClick = (id) => {
    onNavigate(id);
    if (onClose) onClose();
  };

  const handleSignOutClick = () => {
    if (onClose) onClose();
    onSignOut?.();
  };

  return (
    <>
      {isOpen && (
        <div
          className="sidebar-backdrop"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside className={`sidebar${isOpen ? ' open' : ''}`}>
        {/* Logo */}
        <div className="sidebar-logo">
          <BrandLogo size={38} />
          <div style={{ flex: 1 }}>
            <div className="sidebar-logo-name">IEEE Paper Generator</div>
            <div className="sidebar-logo-sub">Multi-Agent AI Pipeline</div>
          </div>
          {onClose && (
            <button
              type="button"
              className="sidebar-close-btn"
              onClick={onClose}
              aria-label="Close navigation menu"
            >
              <X size={16} />
            </button>
          )}
        </div>

        {/* Navigation */}
        <div className="sidebar-section-label">Workspace</div>
        <nav className="sidebar-nav">
          {NAV_ITEMS.map(({ id, label, icon: Icon, badge }) => (
            <button
              key={id}
              type="button"
              className={`sidebar-nav-item${activePage === id ? ' active' : ''}`}
              onClick={() => handleNavClick(id)}
            >
              <Icon size={16} />
              {label}
              {badge && <span className="sidebar-nav-badge">{badge}</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-spacer" />

        <div className="sidebar-art-wrap" aria-hidden="true">
          <img
            src="/sidebar-illustration.png"
            alt=""
            className="sidebar-art-img"
          />
        </div>

        {user && onSignOut && (
          <div className="sidebar-footer">
            <button
              type="button"
              className="sidebar-signout-btn"
              onClick={handleSignOutClick}
              aria-label="Sign out"
            >
              <LogOut size={16} />
              <span>Sign Out</span>
            </button>
          </div>
        )}
      </aside>
    </>
  );
}

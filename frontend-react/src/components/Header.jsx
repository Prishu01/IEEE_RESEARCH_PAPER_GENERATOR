import { LogIn, Menu, Moon, Sun } from 'lucide-react';

function getInitials(name) {
  const parts = String(name || '').trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return 'U';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

export default function Header({
  onToggleSidebar,
  theme = 'light',
  onToggleTheme,
  user = null,
  onOpenAuth,
}) {
  const isDark = theme === 'dark';

  return (
    <header className="header">
      <button
        type="button"
        className="mobile-menu-btn"
        onClick={onToggleSidebar}
        aria-label="Toggle navigation menu"
      >
        <Menu size={18} />
      </button>

      <div className="header-titles">
        <div className="header-title">IEEE Research Paper Generator</div>
        <div className="header-subtitle">Structured academic drafting with verified literature citations</div>
      </div>

      <button
        type="button"
        className="theme-toggle-btn"
        onClick={onToggleTheme}
        aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
        aria-pressed={isDark}
      >
        {isDark ? <Sun size={15} /> : <Moon size={15} />}
        <span>{isDark ? 'Light' : 'Dark'}</span>
      </button>

      {user ? (
        <div className="header-profile">
          <div className="header-user-info" style={{ textAlign: 'right' }}>
            <div className="header-user-name">{user.full_name}</div>
            <div className="header-user-role">{user.affiliation || 'Researcher'}</div>
          </div>
          <div className="header-avatar" title={user.email}>
            {getInitials(user.full_name)}
          </div>
        </div>
      ) : (
        <button
          type="button"
          className="btn btn-primary btn-sm"
          onClick={() => onOpenAuth?.('signin')}
        >
          <LogIn size={14} />
          <span>Sign In</span>
        </button>
      )}
    </header>
  );
}

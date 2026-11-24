import { Zap } from 'lucide-react';

export default function Header() {
  return (
    <header className="header">
      <div className="header-titles">
        <div className="header-title">Multi-Agent IEEE Research Paper Generator</div>
        <div className="header-subtitle">Turn your project idea into a structured academic paper.</div>
      </div>

      <div className="header-workspace-badge">
        <span className="header-workspace-dot" />
        Research Workspace
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <div className="header-user-info" style={{ textAlign: 'right' }}>
          <div className="header-user-name">Rishu Pandey</div>
          <div className="header-user-role">Researcher</div>
        </div>
        <div className="header-avatar">RP</div>
      </div>
    </header>
  );
}

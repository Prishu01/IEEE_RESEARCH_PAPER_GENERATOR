import { BookOpen, Layers, Settings } from 'lucide-react';

const PAGE_META = {
  papers: {
    icon: BookOpen,
    title: 'My Papers',
    desc: 'Your previously generated papers will appear here once MongoDB history is connected. Generate your first paper from the New Paper page.',
  },
  templates: {
    icon: Layers,
    title: 'Templates',
    desc: 'Pre-filled project templates for common IEEE research domains (Computer Vision, NLP, IoT, etc.) are coming in a future release.',
  },
  settings: {
    icon: Settings,
    title: 'Settings',
    desc: 'Workspace settings — LLM provider, API keys, export preferences, and theme options — are coming in a future release.',
  },
};

export default function PlaceholderPage({ page }) {
  const meta = PAGE_META[page] || PAGE_META.settings;
  const Icon = meta.icon;

  return (
    <div className="placeholder-page">
      <div className="placeholder-page-icon">
        <Icon size={28} />
      </div>
      <div className="placeholder-page-title">{meta.title}</div>
      <div className="placeholder-page-desc">{meta.desc}</div>
      <span className="placeholder-page-badge">🚧 Coming Soon</span>
    </div>
  );
}

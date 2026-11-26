import { ShieldAlert } from 'lucide-react';

export default function DisclosureBanner() {
  return (
    <div
      role="region"
      aria-label="AI Draft and Privacy Notice"
      style={{
        display: 'flex',
        alignItems: 'flex-start',
        gap: 12,
        padding: '12px 16px',
        borderRadius: 'var(--radius-lg, 10px)',
        background: '#EFF6FF',
        border: '1px solid #BFDBFE',
        color: '#1E3A8A',
        fontSize: '0.84rem',
        lineHeight: 1.5,
      }}
    >
      <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2, color: '#1D4ED8' }} />
      <div>
        <strong>Important Notice — AI-Assisted Draft:</strong>{' '}
        This tool produces an AI-assisted draft grounded in the inputs and references retrieved for your topic.
        Any <code>[TO BE FILLED: ...]</code> markers require your own verified project data, experiments, and
        measurements before submission. You are solely responsible for reviewing the paper&apos;s accuracy and
        disclosing AI assistance where your target venue or publisher requires it. Submitted project details are
        transmitted to third-party LLM providers (such as Groq, Google Gemini, or OpenAI) and academic paper-search
        APIs (Semantic Scholar, arXiv, CrossRef, OpenAlex); all API keys remain strictly server-side.
      </div>
    </div>
  );
}

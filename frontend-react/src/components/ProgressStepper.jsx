import { Check, X, Loader2 } from 'lucide-react';

const STEPS = [
  { id: 'input',      label: 'Input',      sub: 'Project details' },
  { id: 'planning',   label: 'Planner',    sub: 'IEEE outline' },
  { id: 'literature', label: 'Literature', sub: 'Citations' },
  { id: 'writing',    label: 'Writer',     sub: 'Draft sections' },
  { id: 'diagram',    label: 'Diagram',    sub: 'Architecture' },
  { id: 'formatting', label: 'Formatter',  sub: 'DOCX, LaTeX & PDF' },
  { id: 'reviewing',  label: 'Review',     sub: 'QA check' },
];

/**
 * stageStatuses: { [stageId]: 'idle' | 'running' | 'completed' | 'error' }
 */
export default function ProgressStepper({ stageStatuses = {}, currentStage = 'input' }) {
  const getStepClass = (stepId) => {
    const status = stageStatuses[stepId];
    if (status === 'completed') return 'completed';
    if (status === 'running')   return 'running';
    if (status === 'error')     return 'error';
    if (stepId === 'input' && currentStage === 'input') return 'active';
    return '';
  };

  const renderIcon = (stepId, idx) => {
    const status = stageStatuses[stepId];
    if (status === 'completed') return <Check size={14} strokeWidth={3} />;
    if (status === 'error')     return <X size={14} strokeWidth={3} />;
    if (status === 'running')   return <Loader2 size={14} className="spin-icon" />;
    return <span style={{ fontSize: '0.75rem', fontWeight: 700 }}>{idx + 1}</span>;
  };

  return (
    <div style={{ margin: '8px 0' }}>
      <style>{`.spin-icon { animation: spin 0.65s linear infinite; }`}</style>
      <div className="stepper">
        {STEPS.map((step, idx) => {
          const cls = getStepClass(step.id);
          return (
            <div key={step.id} className={`stepper-step${cls ? ' ' + cls : ''}`}>
              <div className="stepper-circle">
                {renderIcon(step.id, idx)}
              </div>
              <div className="stepper-label">{step.label}</div>
              <div className="stepper-sublabel">{step.sub}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

import { Brain, Search, PenTool, GitBranch, Layout, ShieldCheck } from 'lucide-react';

const AGENTS = [
  {
    id: 'planner',
    type: 'planner',
    stage: 'planning',
    name: 'Planner Agent',
    icon: Brain,
    desc: [
      'Converts project input into an IEEE paper outline.',
      'Generates 5–8 targeted academic search queries.',
      'Flags missing information for review.',
    ],
  },
  {
    id: 'literature',
    type: 'literature',
    stage: 'literature',
    name: 'Literature Agent',
    icon: Search,
    desc: [
      'Queries arXiv, Semantic Scholar, CrossRef, and OpenAlex concurrently.',
      'Deduplicates results and returns ≤15 verified references.',
    ],
  },
  {
    id: 'writer',
    type: 'writer',
    stage: 'writing',
    name: 'Writer Agent',
    icon: PenTool,
    desc: [
      'Drafts each IEEE section using verified sources only.',
      'Uses [n] citation markers tied to real retrieved papers.',
      'Cites Fig. 1 in Methodology without fabricating metrics.',
    ],
  },
  {
    id: 'diagram',
    type: 'diagram',
    stage: 'diagram',
    name: 'Diagram Agent',
    icon: GitBranch,
    desc: [
      'Generates JSON architecture graph (≤10 nodes, ≤14 edges).',
      'Renders 300 DPI column-width Fig. 1 PNG via Graphviz.',
    ],
  },
  {
    id: 'formatter',
    type: 'formatter',
    stage: 'formatting',
    name: 'Formatter Agent',
    icon: Layout,
    desc: [
      'Builds IEEE-compliant .docx and .pdf with Fig. 1 embedded.',
      'Packages IEEEtran .tex and figures/ into a .zip bundle.',
    ],
  },
  {
    id: 'reviewer',
    type: 'reviewer',
    stage: 'reviewing',
    name: 'Reviewer Agent',
    icon: ShieldCheck,
    desc: [
      'Checks citation marker consistency ([n] vs References list).',
      'Validates section completeness and word-count thresholds.',
      'Returns PASS / FAIL with itemised warnings.',
    ],
  },
];

function getStatus(stage, stageStatuses) {
  const s = stageStatuses[stage];
  if (s === 'completed') return 'done';
  if (s === 'running')   return 'running';
  if (s === 'error')     return 'error';
  return 'idle';
}

function StatusBadge({ status }) {
  const labels = { idle: 'Waiting', running: 'Running', done: 'Done', error: 'Error' };
  return (
    <span className={`agent-status-badge ${status}`}>
      <span className="agent-status-dot" />
      {labels[status] || 'Waiting'}
    </span>
  );
}

export default function AgentWorkflow({ stageStatuses = {} }) {
  return (
    <div className="agents-grid">
      {AGENTS.map(agent => {
        const status = getStatus(agent.stage, stageStatuses);
        const Icon = agent.icon;
        return (
          <div key={agent.id} className={`agent-card ${agent.type}`}>
            <div className="agent-icon-wrap">
              <Icon size={20} />
            </div>
            <div className="agent-name">{agent.name}</div>
            <div className="agent-desc">
              {agent.desc.map((d, i) => (
                <div key={i} style={{ marginBottom: i < agent.desc.length - 1 ? 4 : 0 }}>
                  {d}
                </div>
              ))}
            </div>
            <StatusBadge status={status} />
          </div>
        );
      })}
    </div>
  );
}

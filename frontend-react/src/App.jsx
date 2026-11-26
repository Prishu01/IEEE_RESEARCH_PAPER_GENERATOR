import { useState, useCallback, useRef, useEffect } from 'react';
import './App.css';

import Sidebar from './components/Sidebar';
import Header from './components/Header';
import DisclosureBanner from './components/DisclosureBanner';
import ProjectForm from './components/ProjectForm';
import ProgressStepper from './components/ProgressStepper';
import AgentWorkflow from './components/AgentWorkflow';
import PaperPreview from './components/PaperPreview';
import SectionEditor from './components/SectionEditor';
import FigureManager from './components/FigureManager';
import DiagramEditor from './components/DiagramEditor';
import SimilarityReport from './components/SimilarityReport';
import ExportActions from './components/ExportActions';
import HistoryPage from './components/HistoryPage';
import PlaceholderPage from './components/PlaceholderPage';

import { generatePaperStream } from './services/paperApi';
import { AlertCircle, Clock, Terminal } from 'lucide-react';

// ── Stage → status map helpers ────────────────────────────────────────────────

const INITIAL_STATUSES = {
  input: 'active',
  planning: 'idle',
  literature: 'idle',
  writing: 'idle',
  diagram: 'idle',
  formatting: 'idle',
  reviewing: 'idle',
};

// Maps backend stage names to our step IDs
const STAGE_MAP = {
  planning:   'planning',
  literature: 'literature',
  writing:    'writing',
  diagram:    'diagram',
  formatting: 'formatting',
  reviewing:  'reviewing',
};

// ── Generate page ─────────────────────────────────────────────────────────────

function GeneratePage() {
  const [stageStatuses, setStageStatuses] = useState(INITIAL_STATUSES);
  const [isGenerating, setIsGenerating] = useState(false);
  const [paper, setPaper] = useState(null);
  const [logEntries, setLogEntries] = useState([]);
  const [pipelineError, setPipelineError] = useState('');
  const [currentStage, setCurrentStage] = useState('input');
  const logRef = useRef(null);
  const abortRef = useRef(null);
  const lastPayloadRef = useRef(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const addLog = useCallback((msg, type = '') => {
    setLogEntries(prev => [
      ...prev,
      { msg, type, time: new Date().toLocaleTimeString() },
    ]);
    // Scroll log to bottom
    setTimeout(() => {
      if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
    }, 50);
  }, []);

  const handleEvent = useCallback((event) => {
    const { stage, status, data } = event;

    if (stage === 'error') {
      const msg = data?.message || 'Unknown pipeline error';
      addLog(msg, 'error');
      setPipelineError(msg);
      // Mark any running step as error
      setStageStatuses(prev => {
        const next = { ...prev };
        Object.keys(next).forEach(k => {
          if (next[k] === 'running') next[k] = 'error';
        });
        return next;
      });
      setIsGenerating(false);
      return;
    }

    if (stage === 'done' && status === 'completed') {
      addLog('Pipeline complete — paper ready.', 'success');
      setPaper(data);
      setStageStatuses(prev => ({
        ...prev,
        reviewing: 'completed',
      }));
      setIsGenerating(false);
      return;
    }

    const stepId = STAGE_MAP[stage];
    if (!stepId) return;

    if (status === 'started') {
      setCurrentStage(stepId);
      setStageStatuses(prev => ({ ...prev, [stepId]: 'running' }));
      addLog(`${capitalize(stage)} started…`, 'info');
    } else if (status === 'completed') {
      setStageStatuses(prev => ({ ...prev, [stepId]: 'completed' }));
      addLog(buildCompletedMsg(stage, data), 'success');
    }
  }, [addLog]);

  const handleGenerateStart = useCallback(async (payload) => {
    lastPayloadRef.current = payload;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    // Reset state
    setIsGenerating(true);
    setPipelineError('');
    setPaper(null);
    setLogEntries([]);
    setCurrentStage('planning');
    setStageStatuses({
      input: 'completed',
      planning: 'idle',
      literature: 'idle',
      writing: 'idle',
      diagram: 'idle',
      formatting: 'idle',
      reviewing: 'idle',
    });

    addLog('Starting generation pipeline…');

    await generatePaperStream(
      payload,
      handleEvent,
      (errMsg) => {
        addLog(errMsg, 'error');
        setPipelineError(errMsg);
        setStageStatuses(prev => {
          const next = { ...prev };
          Object.keys(next).forEach(k => {
            if (next[k] === 'running') next[k] = 'error';
          });
          return next;
        });
        setIsGenerating(false);
      },
      controller.signal,
    );
  }, [handleEvent, addLog]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
      <DisclosureBanner />

      {/* ── Project Details Form ─────────────────────────────────────── */}
      <div className="card">
        <div className="section-header">
          <div className="section-eyebrow">Step 1</div>
          <div className="section-title">Project Details</div>
          <div className="section-desc">
            Provide your research information. All required fields must be filled in.
            The more detail you provide, the better the generated paper.
          </div>
        </div>
        <ProjectForm
          onGenerateStart={handleGenerateStart}
          disabled={isGenerating}
        />
      </div>

      {/* ── Generation Pipeline ──────────────────────────────────────── */}
      <div className="card card-sm">
        <div className="card-title">
          <Clock size={16} color="var(--primary)" />
          Generation Pipeline
        </div>
        <ProgressStepper
          stageStatuses={stageStatuses}
          currentStage={currentStage}
        />

        {/* Pipeline error */}
        {pipelineError && (
          <div
            className="error-banner"
            style={{ marginTop: 16, display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}
            role="alert"
          >
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
              <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
              <div><strong>Pipeline error:</strong> {pipelineError}</div>
            </div>
            {lastPayloadRef.current && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => handleGenerateStart(lastPayloadRef.current)}
                disabled={isGenerating}
              >
                Retry
              </button>
            )}
          </div>
        )}

        {/* Stage log */}
        {logEntries.length > 0 && (
          <div style={{ marginTop: 16 }}>
            <div
              style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8 }}
            >
              <Terminal size={13} color="var(--text-muted)" />
              <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)' }}>
                Pipeline Log
              </span>
            </div>
            <div className="stage-log-wrap" ref={logRef}>
              {logEntries.map((entry, i) => (
                <div key={i} className="stage-log-entry">
                  <span className="stage-log-time">{entry.time}</span>
                  <span className={`stage-log-msg${entry.type ? ' ' + entry.type : ''}`}>
                    {entry.msg}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* ── AI Agent Workflow ────────────────────────────────────────── */}
      <div className="card card-sm">
        <div className="card-title">
          AI Agent Workflow
          <span style={{
            marginLeft: 'auto',
            fontSize: '0.68rem',
            fontWeight: 600,
            color: 'var(--text-muted)',
            background: 'var(--page-bg)',
            padding: '3px 10px',
            borderRadius: 999,
          }}>
            6-agent pipeline
          </span>
        </div>
        <AgentWorkflow stageStatuses={stageStatuses} />
      </div>

      {/* ── Section Editor ───────────────────────────────────────────── */}
      {paper && (
        <div className="card card-sm">
          <div className="card-title">
            Section Editor
            <span style={{
              marginLeft: 'auto',
              fontSize: '0.7rem',
              color: 'var(--text-muted)',
              fontWeight: 600,
            }}>
              User edits are single source of truth
            </span>
          </div>
          <SectionEditor
            paper={paper}
            onDraftChange={setPaper}
            onPaperSaved={setPaper}
          />
        </div>
      )}

      {/* ── Figures & Uploaded Images ────────────────────────────────── */}
      {paper && (
        <div className="card card-sm">
          <div className="card-title">Figures & Uploaded Images</div>
          <FigureManager paper={paper} onPaperUpdated={setPaper} />
        </div>
      )}

      {/* ── Diagram Editor ───────────────────────────────────────────── */}
      {paper && (
        <div className="card card-sm">
          <div className="card-title">System Diagram Editor</div>
          <DiagramEditor paper={paper} onPaperUpdated={setPaper} />
        </div>
      )}

      {/* ── Similarity Check Report ──────────────────────────────────── */}
      {paper?.similarity_report && (
        <div className="card card-sm">
          <div className="card-title">Internal Similarity Check</div>
          <SimilarityReport paper={paper} onPaperUpdated={setPaper} />
        </div>
      )}

      {/* ── Paper Preview ────────────────────────────────────────────── */}
      <div className="card card-sm">
        <div
          className="card-title"
          style={{ marginBottom: paper ? 20 : 0 }}
        >
          Paper Preview
          {paper && (
            <span style={{
              marginLeft: 'auto',
              fontSize: '0.7rem',
              color: 'var(--success)',
              fontWeight: 600,
            }}>
              ✓ Generated
            </span>
          )}
        </div>
        <PaperPreview paper={paper} />
      </div>

      {/* ── Export Actions ───────────────────────────────────────────── */}
      <div className="card card-sm">
        <div className="card-title">Export</div>
        <ExportActions paper={paper} />
      </div>

    </div>
  );
}

// ── Root App ──────────────────────────────────────────────────────────────────

function pageFromPathname(pathname) {
  if (pathname === '/history' || pathname === '/history.html') return 'history';
  return 'generate';
}

export default function App() {
  const [activePage, setActivePage] = useState(() => pageFromPathname(window.location.pathname));

  useEffect(() => {
    const onPopState = () => {
      setActivePage(pageFromPathname(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = useCallback((page) => {
    setActivePage(page);
    if (page === 'history' && window.location.pathname !== '/history') {
      window.history.pushState({}, '', '/history');
    } else if (page === 'generate' && window.location.pathname !== '/') {
      window.history.pushState({}, '', '/');
    }
  }, []);

  const renderPage = () => {
    if (activePage === 'generate') return <GeneratePage />;
    if (activePage === 'history') return <HistoryPage onNewPaper={() => navigate('generate')} />;
    return <PlaceholderPage page={activePage} />;
  };

  return (
    <div className="app-shell">
      <Sidebar activePage={activePage} onNavigate={navigate} />
      <div className="main-area">
        <Header />
        <main className="main-content" id="main-content">
          {renderPage()}
        </main>
      </div>
    </div>
  );
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function capitalize(s) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function buildCompletedMsg(stage, data) {
  switch (stage) {
    case 'planning':
      return `Planning — ${data?.sections?.length || 0} sections, ${data?.search_queries?.length || 0} queries. Terms: ${(data?.index_terms || []).join(', ') || '—'}`;
    case 'literature':
      return `Literature — ${data?.paper_count || 0} references retrieved.`;
    case 'writing':
      return `Writing — ${data?.sections_drafted || 0} sections drafted (${data?.abstract_word_count || 0}-word abstract).`;
    case 'diagram':
      return `Diagram — ${data?.caption || (data?.skipped ? 'Skipped' : 'Architecture rendered')}.`;
    case 'formatting':
      return `Formatting — DOCX + LaTeX + PDF files saved.`;
    case 'reviewing':
      return `Review — ${data?.passed ? 'PASSED ✓' : 'ISSUES FOUND ✗'} (${data?.warning_count || 0} notice(s)).`;
    default:
      return `${capitalize(stage)} completed.`;
  }
}

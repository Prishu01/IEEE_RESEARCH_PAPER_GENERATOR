import { useState, useCallback, useRef, useEffect } from 'react';
import './App.css';

import Sidebar from './components/Sidebar';
import Header from './components/Header';
import ProjectForm from './components/ProjectForm';
import PaperPreview from './components/PaperPreview';
import SectionEditor from './components/SectionEditor';
import FigureManager from './components/FigureManager';
import DiagramEditor from './components/DiagramEditor';
import SimilarityReport from './components/SimilarityReport';
import ExportActions from './components/ExportActions';
import HistoryPage from './components/HistoryPage';
import PlaceholderPage from './components/PlaceholderPage';
import AuthPage from './components/AuthPage';

import { generatePaperStream, uploadPaperFigure } from './services/paperApi';
import {
  clearStoredAuth,
  fetchCurrentUser,
  getStoredAuth,
  saveStoredAuth,
  signOut,
} from './services/authApi';
import { AlertCircle, CheckCircle2, Clock, Edit3, Eye, Image as ImageIcon, ShieldCheck } from 'lucide-react';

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

const STAGE_LABELS = [
  { id: 'planning', label: 'Planning structure' },
  { id: 'literature', label: 'Searching literature' },
  { id: 'writing', label: 'Drafting sections' },
  { id: 'diagram', label: 'Rendering diagrams' },
  { id: 'formatting', label: 'Formatting IEEE manuscript' },
  { id: 'reviewing', label: 'Running quality review' },
];

// ── Generate page ─────────────────────────────────────────────────────────────

function GeneratePage() {
  const [stageStatuses, setStageStatuses] = useState(INITIAL_STATUSES);
  const [hasStarted, setHasStarted] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [paper, setPaper] = useState(null);
  const [pipelineError, setPipelineError] = useState('');
  const [currentStage, setCurrentStage] = useState('input');
  const [statusMessage, setStatusMessage] = useState('Ready to generate');
  const [studioTab, setStudioTab] = useState('preview');
  const [uploadingImages, setUploadingImages] = useState(false);
  const abortRef = useRef(null);
  const lastPayloadRef = useRef(null);
  const queuedImagesRef = useRef([]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleEvent = useCallback(async (event) => {
    const { stage, status, data } = event;

    if (stage === 'error') {
      const msg = data?.message || 'Unknown pipeline error';
      setPipelineError(msg);
      setStatusMessage('Generation failed');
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
      let latestPaper = data;
      setStageStatuses(prev => ({
        ...prev,
        reviewing: 'completed',
      }));

      const queued = queuedImagesRef.current || [];
      if (queued.length > 0 && latestPaper?.paper_id) {
        setUploadingImages(true);
        setStatusMessage(`Uploading queued figures (${queued.length})…`);
        for (const item of queued) {
          try {
            latestPaper = await uploadPaperFigure(
              latestPaper.paper_id,
              item.file,
              item.caption || 'Uploaded experimental figure',
              item.sectionName || 'V. Results and Discussion',
            );
          } catch (uploadErr) {
            setPipelineError(`Figure upload failed (${item.file.name}): ${uploadErr.message}`);
          }
        }
        queuedImagesRef.current = [];
        setUploadingImages(false);
      }

      setPaper(latestPaper);
      setStatusMessage('Generation complete');
      setIsGenerating(false);
      return;
    }

    const stepId = STAGE_MAP[stage];
    if (!stepId) return;
    const stepLabel = STAGE_LABELS.find(s => s.id === stepId)?.label || capitalize(stage);

    if (status === 'started') {
      setCurrentStage(stepId);
      setStageStatuses(prev => ({ ...prev, [stepId]: 'running' }));
      setStatusMessage(`${stepLabel}…`);
    } else if (status === 'completed') {
      setStageStatuses(prev => ({ ...prev, [stepId]: 'completed' }));
    }
  }, []);

  const handleGenerateStart = useCallback(async (payload, queuedImages = []) => {
    lastPayloadRef.current = payload;
    queuedImagesRef.current = Array.isArray(queuedImages) ? queuedImages : [];
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    // Reset state
    setHasStarted(true);
    setStudioTab('preview');
    setIsGenerating(true);
    window.scrollTo({ top: 0, behavior: 'smooth' });
    setUploadingImages(false);
    setPipelineError('');
    setPaper(null);
    setCurrentStage('planning');
    setStatusMessage('Starting generation…');
    setStageStatuses({
      input: 'completed',
      planning: 'idle',
      literature: 'idle',
      writing: 'idle',
      diagram: 'idle',
      formatting: 'idle',
      reviewing: 'idle',
    });

    await generatePaperStream(
      payload,
      handleEvent,
      (errMsg) => {
        setPipelineError(errMsg);
        setStatusMessage('Generation failed');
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
  }, [handleEvent]);

  const completedStages = STAGE_LABELS.filter(s => stageStatuses[s.id] === 'completed').length;
  const runningStages = STAGE_LABELS.filter(s => stageStatuses[s.id] === 'running').length;
  const progressPercent = (paper && !isGenerating && !uploadingImages)
    ? 100
    : (isGenerating || uploadingImages)
      ? Math.min(99, Math.round(((completedStages + runningStages * 0.5) / STAGE_LABELS.length) * 100))
      : 0;
  const barStateClass = pipelineError
    ? 'error'
    : progressPercent === 100
      ? 'completed'
      : (isGenerating || uploadingImages)
        ? 'running'
        : '';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* ── Generation Progress & Paper Preview on top after Generate ─── */}
      {hasStarted && (
        <>
          <div className="card card-sm">
            <div className="loading-bar-header">
              <div className="card-title" style={{ marginBottom: 0 }}>
                <Clock size={16} color="var(--primary)" />
                Generation Progress
              </div>
              <span className="loading-bar-percent">{progressPercent}%</span>
            </div>

            <div
              className="loading-bar-track"
              role="progressbar"
              aria-label="Generation progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progressPercent}
            >
              <div
                className={`loading-bar-fill${barStateClass ? ` ${barStateClass}` : ''}`}
                style={{ width: `${progressPercent}%` }}
              />
            </div>

            <div className="loading-bar-status">{statusMessage}</div>

            {/* Pipeline error */}
            {pipelineError && (
              <div
                className="error-banner"
                style={{ marginTop: 14, display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}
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
                    onClick={() => handleGenerateStart(lastPayloadRef.current, queuedImagesRef.current)}
                    disabled={isGenerating}
                  >
                    Retry
                  </button>
                )}
              </div>
            )}
          </div>

          {paper ? (
            <div className="card card-sm">
              <div className="card-title" style={{ marginBottom: 14 }}>
                Paper Studio
                <span style={{
                  marginLeft: 'auto',
                  fontSize: '0.72rem',
                  color: 'var(--success)',
                  fontWeight: 600,
                }}>
                  ✓ Generated
                </span>
              </div>

              <div className="studio-tabs" role="tablist" aria-label="Paper Studio views">
                <button
                  type="button"
                  role="tab"
                  aria-selected={studioTab === 'preview'}
                  className={`studio-tab-btn${studioTab === 'preview' ? ' active' : ''}`}
                  onClick={() => setStudioTab('preview')}
                >
                  <Eye size={15} />
                  Preview &amp; Export
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={studioTab === 'editor'}
                  className={`studio-tab-btn${studioTab === 'editor' ? ' active' : ''}`}
                  onClick={() => setStudioTab('editor')}
                >
                  <Edit3 size={15} />
                  Edit Sections
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={studioTab === 'figures'}
                  className={`studio-tab-btn${studioTab === 'figures' ? ' active' : ''}`}
                  onClick={() => setStudioTab('figures')}
                >
                  <ImageIcon size={15} />
                  Figures &amp; Diagrams
                  <span className="studio-badge">
                    {paper.figures?.length || (paper.figure ? 1 : 0)}
                  </span>
                </button>
                {paper.similarity_report && (
                  <button
                    type="button"
                    role="tab"
                    aria-selected={studioTab === 'similarity'}
                    className={`studio-tab-btn${studioTab === 'similarity' ? ' active' : ''}`}
                    onClick={() => setStudioTab('similarity')}
                  >
                    <ShieldCheck size={15} />
                    Similarity Check
                    <span className={`studio-badge${paper.similarity_report.total_flagged > 0 ? ' warn' : ''}`}>
                      {paper.similarity_report.total_flagged ?? 0}
                    </span>
                  </button>
                )}
              </div>

              {studioTab === 'preview' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                  <ExportActions paper={paper} />
                  <PaperPreview paper={paper} />
                </div>
              )}

              {studioTab === 'editor' && (
                <div>
                  <div className="form-hint" style={{ marginBottom: 12 }}>
                    User edits are single source of truth across DOCX, LaTeX, PDF, and Markdown exports.
                  </div>
                  <SectionEditor
                    paper={paper}
                    onDraftChange={setPaper}
                    onPaperSaved={setPaper}
                  />
                </div>
              )}

              {studioTab === 'figures' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
                  <FigureManager paper={paper} onPaperUpdated={setPaper} />
                  <hr className="paper-doc-divider" />
                  <DiagramEditor paper={paper} onPaperUpdated={setPaper} />
                </div>
              )}

              {studioTab === 'similarity' && paper.similarity_report && (
                <SimilarityReport paper={paper} onPaperUpdated={setPaper} />
              )}
            </div>
          ) : (
            <div className="card card-sm">
              <div className="card-title" style={{ marginBottom: 8 }}>
                Paper Preview
              </div>
              {isGenerating || uploadingImages ? (
                <div style={{ padding: '24px 12px', color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
                  Generating your IEEE paper preview…
                </div>
              ) : (
                <PaperPreview paper={null} />
              )}
            </div>
          )}
        </>
      )}

      {/* ── Project Details 4-Step Wizard ────────────────────────────── */}
      <div className="card">
        <div className="section-header">
          <div className="section-eyebrow">Create Manuscript</div>
          <div className="section-title">New IEEE Research Paper</div>
          <div className="section-desc">
            Complete the four-step workflow to draft, ground, format, and export your paper.
          </div>
        </div>
        <ProjectForm
          onGenerateStart={handleGenerateStart}
          disabled={isGenerating || uploadingImages}
        />
      </div>

    </div>
  );
}

// ── Root App ──────────────────────────────────────────────────────────────────

function pageFromPathname(pathname) {
  if (pathname === '/signin' || pathname === '/signup') return 'auth';
  if (pathname === '/history' || pathname === '/history.html') return 'history';
  return 'generate';
}

function authModeFromPath(pathname) {
  return pathname === '/signup' ? 'signup' : 'signin';
}

export default function App() {
  const [activePage, setActivePage] = useState(() => pageFromPathname(window.location.pathname));
  const [authMode, setAuthMode] = useState(() => authModeFromPath(window.location.pathname));
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [theme, setTheme] = useState(() => (
    localStorage.getItem('ieee-theme') === 'dark' ? 'dark' : 'light'
  ));
  const [authToken, setAuthToken] = useState(() => getStoredAuth().token);
  const [authUser, setAuthUser] = useState(() => getStoredAuth().user);
  const [guestMode, setGuestMode] = useState(() => sessionStorage.getItem('ieee-guest-mode') === '1');
  const [welcomeToast, setWelcomeToast] = useState('');
  const welcomeTimerRef = useRef(null);

  useEffect(() => () => {
    if (welcomeTimerRef.current) clearTimeout(welcomeTimerRef.current);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('ieee-theme', theme);
  }, [theme]);

  useEffect(() => {
    const token = getStoredAuth().token;
    if (!token) return;
    fetchCurrentUser(token)
      .then(({ user }) => {
        setAuthUser(user);
        saveStoredAuth(token, user);
      })
      .catch(() => {
        clearStoredAuth();
        setAuthToken('');
        setAuthUser(null);
      });
  }, []);

  useEffect(() => {
    const onPopState = () => {
      const path = window.location.pathname;
      setActivePage(pageFromPathname(path));
      if (path === '/signin' || path === '/signup') {
        setAuthMode(authModeFromPath(path));
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useEffect(() => {
    if (!sidebarOpen) return undefined;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKeyDown = (e) => {
      if (e.key === 'Escape') setSidebarOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [sidebarOpen]);

  const navigate = useCallback((page) => {
    setActivePage(page);
    if (page === 'history' && window.location.pathname !== '/history') {
      window.history.pushState({}, '', '/history');
    } else if (page === 'generate' && window.location.pathname !== '/') {
      window.history.pushState({}, '', '/');
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((t) => (t === 'dark' ? 'light' : 'dark'));
  }, []);

  const handleAuthSuccess = useCallback((token, user) => {
    saveStoredAuth(token, user);
    sessionStorage.removeItem('ieee-guest-mode');
    sessionStorage.removeItem('ieee-guest-session');
    setAuthToken(token);
    setAuthUser(user);
    setGuestMode(false);
    navigate('generate');

    setWelcomeToast(`Welcome, ${user?.full_name || 'Researcher'}!`);
    if (welcomeTimerRef.current) clearTimeout(welcomeTimerRef.current);
    welcomeTimerRef.current = setTimeout(() => {
      setWelcomeToast('');
    }, 3200);
  }, [navigate]);

  const handleContinueGuest = useCallback(() => {
    sessionStorage.setItem('ieee-guest-mode', '1');
    setGuestMode(true);
    navigate('generate');
  }, [navigate]);

  const handleOpenAuth = useCallback((mode = 'signin') => {
    const nextPath = mode === 'signup' ? '/signup' : '/signin';
    setAuthMode(mode);
    setActivePage('auth');
    if (window.location.pathname !== nextPath) {
      window.history.pushState({}, '', nextPath);
    }
  }, []);

  const handleSignOut = useCallback(async () => {
    await signOut(authToken);
    sessionStorage.removeItem('ieee-guest-mode');
    sessionStorage.removeItem('ieee-guest-session');
    setSidebarOpen(false);
    setAuthToken('');
    setAuthUser(null);
    setGuestMode(false);
    setAuthMode('signin');
    setActivePage('auth');
    if (window.location.pathname !== '/signin') {
      window.history.pushState({}, '', '/signin');
    }
  }, [authToken]);

  if ((!authUser && !guestMode) || activePage === 'auth') {
    return (
      <AuthPage
        initialMode={authMode}
        theme={theme}
        onToggleTheme={toggleTheme}
        onAuthSuccess={handleAuthSuccess}
        onContinueGuest={handleContinueGuest}
      />
    );
  }

  const sessionKey = authUser?.user_id || 'guest';

  const renderPage = () => {
    if (activePage === 'generate') return <GeneratePage key={sessionKey} />;
    if (activePage === 'history') {
      return (
        <HistoryPage
          key={sessionKey}
          user={authUser}
          onNewPaper={() => navigate('generate')}
          onOpenAuth={handleOpenAuth}
        />
      );
    }
    return <PlaceholderPage page={activePage} />;
  };

  return (
    <div className="app-shell">
      {welcomeToast && (
        <div className="welcome-toast" role="status" aria-live="polite">
          <CheckCircle2 size={17} />
          <span>{welcomeToast}</span>
        </div>
      )}
      <Sidebar
        activePage={activePage}
        onNavigate={navigate}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        user={authUser}
        onSignOut={handleSignOut}
      />
      <div className="main-area">
        <Header
          onToggleSidebar={() => setSidebarOpen(o => !o)}
          theme={theme}
          onToggleTheme={toggleTheme}
          user={authUser}
          onOpenAuth={handleOpenAuth}
        />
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

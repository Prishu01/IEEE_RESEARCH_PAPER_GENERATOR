import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle,
  ImagePlus,
  Plus,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { validatePaper, buildPayload } from '../services/paperApi';

const MAX_TEAM_MEMBERS = 10;
const MAX_QUEUED_IMAGES = 10;
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;

const WIZARD_STEPS = [
  { id: 'idea', label: 'Research Idea', sub: 'Title, problem & domain' },
  { id: 'authors', label: 'Authors & Resources', sub: 'Team, data & images' },
  { id: 'methodology', label: 'Methodology', sub: 'Algorithms, metrics & diagrams' },
  { id: 'review', label: 'Review & Generate', sub: 'Venue & final check' },
];

const createEmptyAuthor = () => ({
  name: '',
  department: '',
  institution: '',
  city: '',
  country: '',
  email: '',
});

const AUTHOR_FIELDS = [
  { key: 'name', label: 'Full Name', placeholder: 'e.g. Ananya Kulkarni', type: 'text' },
  { key: 'department', label: 'Department', placeholder: 'e.g. Dept. of Computer Science', type: 'text' },
  { key: 'institution', label: 'Institution / College / University', placeholder: 'e.g. XYZ Institute of Technology', type: 'text' },
  { key: 'city', label: 'City', placeholder: 'e.g. Pune', type: 'text' },
  { key: 'country', label: 'Country', placeholder: 'e.g. India', type: 'text' },
  { key: 'email', label: 'Email Address', placeholder: 'e.g. author@university.edu', type: 'email' },
];

const DIAGRAM_OPTIONS = [
  { value: 'architecture', label: 'System Architecture', desc: 'Components & interconnections' },
  { value: 'flowchart', label: 'Process Flowchart', desc: 'Steps & conditional checks' },
  { value: 'data_flow', label: 'Data Flow Diagram', desc: 'Sources, transforms & stores' },
  { value: 'sequence', label: 'Sequence Diagram', desc: 'Ordered step interactions' },
];

const TARGET_SECTION_OPTIONS = [
  'III. Methodology',
  'IV. Implementation',
  'V. Results and Discussion',
];

const buildInitialForm = () => ({
  title: '',
  research_domain: '',
  problem_statement: '',
  description: '',
  technologies: '',
  methodology: '',
  dataset: '',
  results: '',
  target_venue: '',
  authors: [createEmptyAuthor()],
  hardware_components: '',
  key_parameters: '',
  num_experiments: '',
  evaluation_metrics: '',
  tool_versions: '',
  limitations: '',
  future_work: '',
  diagram_types: ['architecture'],
});

const REQUIRED = ['title', 'problem_statement', 'description', 'technologies', 'methodology'];
const STEP_REQUIRED_KEYS = {
  0: ['title', 'problem_statement', 'description'],
  1: [],
  2: ['technologies', 'methodology'],
  3: [],
};

const STEP_1_FIELDS = [
  {
    key: 'title',
    label: 'Paper / Project Title',
    type: 'input',
    required: true,
    placeholder: 'e.g. Automated Plant Disease Detection Using Deep Learning',
    hint: '5–300 characters',
    maxLength: 300,
    span: 1,
  },
  {
    key: 'research_domain',
    label: 'Research Domain',
    type: 'input',
    required: false,
    placeholder: 'e.g. Computer Vision, Smart Agriculture, Healthcare IoT',
    hint: 'Primary IEEE field or domain',
    span: 1,
  },
  {
    key: 'problem_statement',
    label: 'Problem Statement',
    type: 'textarea',
    required: true,
    rows: 3,
    placeholder: 'Describe the core problem your research addresses. What gap does it fill?',
    hint: 'Minimum 20 characters',
    span: 2,
  },
  {
    key: 'description',
    label: 'Project Description',
    type: 'textarea',
    required: true,
    rows: 4,
    placeholder: 'Background, motivation, objectives, and scope of your research…',
    hint: 'Minimum 20 characters',
    span: 2,
  },
];

const STEP_2_RESOURCE_FIELDS = [
  {
    key: 'dataset',
    label: 'Dataset',
    type: 'input',
    required: false,
    placeholder: 'e.g. PlantVillage dataset — 54,305 images, 38 disease classes',
    span: 2,
  },
  {
    key: 'hardware_components',
    label: 'Hardware / Components Used',
    type: 'input',
    required: false,
    placeholder: 'e.g. Arduino Uno, ESP32-S3, NVIDIA RTX 3060, DHT22 sensor',
    hint: 'Specific boards, sensors, or compute hardware',
    span: 1,
  },
  {
    key: 'tool_versions',
    label: 'Tools / Software Versions',
    type: 'input',
    required: false,
    placeholder: 'e.g. Python 3.10, PyTorch 2.2, FastAPI 0.115',
    hint: 'Exact library or runtime versions used',
    span: 1,
  },
];

const STEP_3_FIELDS = [
  {
    key: 'technologies',
    label: 'Technologies / Frameworks / Algorithms',
    type: 'input',
    required: true,
    placeholder: 'Python, TensorFlow, ResNet-50, Random Forest',
    hint: 'Comma-separated — each entry becomes an array element',
    span: 2,
  },
  {
    key: 'methodology',
    label: 'Methodology',
    type: 'textarea',
    required: true,
    rows: 4,
    placeholder: 'Describe your experimental design, model architecture, training procedure, and evaluation metrics…',
    hint: 'Minimum 20 characters',
    span: 2,
  },
  {
    key: 'key_parameters',
    label: 'Key Parameters / Settings',
    type: 'input',
    required: false,
    placeholder: 'e.g. chunk size 500 chars, overlap 50, top-k=5, 360 Hz sampling',
    hint: 'Hyperparameters, chunk sizes, sampling rates, thresholds',
    span: 1,
  },
  {
    key: 'num_experiments',
    label: 'Number of Experiments or Runs',
    type: 'input',
    required: false,
    placeholder: 'e.g. 5-fold cross-validation, 10 runs, 50 trials',
    hint: 'Experimental runs, folds, or sample counts',
    span: 1,
  },
  {
    key: 'evaluation_metrics',
    label: 'Evaluation Metrics',
    type: 'input',
    required: false,
    placeholder: 'e.g. Accuracy, F1-score, Precision, Recall, Latency (ms)',
    hint: 'Metrics measured or planned for evaluation',
    span: 1,
  },
  {
    key: 'results',
    label: 'Results / Findings',
    type: 'textarea',
    required: false,
    rows: 2,
    placeholder: 'Key results (accuracy, F1-score, etc.). Leave blank → placeholder in draft.',
    span: 1,
  },
  {
    key: 'limitations',
    label: 'Limitations',
    type: 'textarea',
    required: false,
    rows: 2,
    placeholder: 'Known scope boundaries, hardware constraints, or dataset limits…',
    span: 1,
  },
  {
    key: 'future_work',
    label: 'Future Work',
    type: 'textarea',
    required: false,
    rows: 2,
    placeholder: 'Planned extensions, ablations, or deployment goals…',
    span: 1,
  },
];

const VENUE_FIELD = {
  key: 'target_venue',
  label: 'Target Venue',
  type: 'input',
  required: false,
  placeholder: 'e.g. IEEE ICASSP 2027, IEEE Access',
  hint: 'Target conference or journal (optional)',
  span: 2,
};

export default function ProjectForm({ onSubmitSuccess, onGenerateStart, disabled }) {
  const [step, setStep] = useState(0);
  const [form, setForm] = useState(buildInitialForm);
  const [touched, setTouched] = useState({});
  const [queuedImages, setQueuedImages] = useState([]);
  const [imageError, setImageError] = useState('');
  const [loading, setLoading] = useState(false);
  const [apiErrors, setApiErrors] = useState([]);
  const [successMsg, setSuccessMsg] = useState('');
  const previewUrlsRef = useRef([]);

  useEffect(() => {
    return () => {
      previewUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
    };
  }, []);

  const clearFeedback = () => {
    if (apiErrors.length) setApiErrors([]);
    if (successMsg) setSuccessMsg('');
  };

  const handleChange = (key, value) => {
    setForm((f) => ({ ...f, [key]: value }));
    setTouched((t) => ({ ...t, [key]: true }));
    clearFeedback();
  };

  const handleTeamSizeChange = (rawCount) => {
    const parsed = parseInt(rawCount, 10);
    if (Number.isNaN(parsed)) return;
    const targetCount = Math.max(1, Math.min(MAX_TEAM_MEMBERS, parsed));
    setForm((f) => {
      const cur = f.authors;
      if (targetCount === cur.length) return f;
      if (targetCount < cur.length) {
        return { ...f, authors: cur.slice(0, targetCount) };
      }
      const added = Array.from({ length: targetCount - cur.length }, () => createEmptyAuthor());
      return { ...f, authors: [...cur, ...added] };
    });
    clearFeedback();
  };

  const handleAuthorFieldChange = (authorIndex, fieldKey, value) => {
    setForm((f) => ({
      ...f,
      authors: f.authors.map((member, idx) => (
        idx === authorIndex ? { ...member, [fieldKey]: value } : member
      )),
    }));
    clearFeedback();
  };

  const handleAddAuthor = () => {
    setForm((f) => (
      f.authors.length >= MAX_TEAM_MEMBERS
        ? f
        : { ...f, authors: [...f.authors, createEmptyAuthor()] }
    ));
    clearFeedback();
  };

  const handleRemoveAuthor = (authorIndex) => {
    setForm((f) => {
      if (f.authors.length <= 1) return f;
      return { ...f, authors: f.authors.filter((_, idx) => idx !== authorIndex) };
    });
    clearFeedback();
  };

  const handleToggleDiagramType = (diagramValue) => {
    setForm((f) => {
      const exists = f.diagram_types.includes(diagramValue);
      const next = exists
        ? f.diagram_types.filter((v) => v !== diagramValue)
        : [...f.diagram_types, diagramValue];
      return { ...f, diagram_types: next };
    });
    clearFeedback();
  };

  const handleAddImages = (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = '';
    if (!files.length) return;

    setImageError('');
    const nextEntries = [];
    const errors = [];

    for (const file of files) {
      if (queuedImages.length + nextEntries.length >= MAX_QUEUED_IMAGES) {
        errors.push(`Maximum ${MAX_QUEUED_IMAGES} images allowed per paper.`);
        break;
      }
      if (!['image/png', 'image/jpeg'].includes(file.type)) {
        errors.push(`${file.name}: only PNG or JPG images are supported.`);
        continue;
      }
      if (file.size > MAX_IMAGE_BYTES) {
        errors.push(`${file.name}: exceeds 5 MB size limit.`);
        continue;
      }
      const previewUrl = URL.createObjectURL(file);
      previewUrlsRef.current.push(previewUrl);
      nextEntries.push({
        id: `${file.name}_${file.size}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        file,
        previewUrl,
        caption: file.name.replace(/\.[^/.]+$/, '').replace(/[_-]+/g, ' '),
        sectionName: 'V. Results and Discussion',
      });
    }

    if (errors.length) {
      setImageError(errors.join(' '));
    }
    if (nextEntries.length) {
      setQueuedImages((prev) => [...prev, ...nextEntries]);
    }
  };

  const handleUpdateQueuedImage = (imgId, field, value) => {
    setQueuedImages((prev) => prev.map((item) => (
      item.id === imgId ? { ...item, [field]: value } : item
    )));
  };

  const handleRemoveQueuedImage = (imgId) => {
    setQueuedImages((prev) => {
      const target = prev.find((item) => item.id === imgId);
      if (target?.previewUrl) {
        URL.revokeObjectURL(target.previewUrl);
        previewUrlsRef.current = previewUrlsRef.current.filter((u) => u !== target.previewUrl);
      }
      return prev.filter((item) => item.id !== imgId);
    });
    setImageError('');
  };

  const validateKey = (key) => {
    const val = form[key]?.trim() || '';
    if (REQUIRED.includes(key) && !val) return 'This field is required.';
    if (key === 'title' && val && val.length < 5) return 'Must be at least 5 characters.';
    if (['problem_statement', 'description', 'methodology'].includes(key) && val && val.length < 20) {
      return 'Must be at least 20 characters.';
    }
    return null;
  };

  const getFieldError = (key) => (touched[key] ? validateKey(key) : null);

  const isStepValid = (stepIndex) => {
    const keys = STEP_REQUIRED_KEYS[stepIndex] || [];
    return keys.every((k) => validateKey(k) === null);
  };

  const isFormValid = () => REQUIRED.every((k) => validateKey(k) === null);

  const touchStepFields = (stepIndex) => {
    const keys = STEP_REQUIRED_KEYS[stepIndex] || [];
    if (!keys.length) return;
    setTouched((prev) => {
      const next = { ...prev };
      keys.forEach((k) => { next[k] = true; });
      return next;
    });
  };

  const handleNextStep = () => {
    touchStepFields(step);
    if (!isStepValid(step)) {
      setApiErrors(['Please complete the highlighted required fields before continuing.']);
      return;
    }
    clearFeedback();
    setStep((s) => Math.min(WIZARD_STEPS.length - 1, s + 1));
  };

  const handleStepNav = (targetStep) => {
    if (targetStep <= step) {
      clearFeedback();
      setStep(targetStep);
      return;
    }
    for (let s = step; s < targetStep; s += 1) {
      touchStepFields(s);
      if (!isStepValid(s)) {
        setStep(s);
        setApiErrors(['Please complete the required fields in this step before continuing.']);
        return;
      }
    }
    clearFeedback();
    setStep(targetStep);
  };

  const handleReset = () => {
    previewUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
    previewUrlsRef.current = [];
    setQueuedImages([]);
    setImageError('');
    setForm(buildInitialForm());
    setTouched({});
    setApiErrors([]);
    setSuccessMsg('');
    setStep(0);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    const allTouched = {};
    REQUIRED.forEach((k) => { allTouched[k] = true; });
    setTouched((prev) => ({ ...prev, ...allTouched }));

    if (!isFormValid()) {
      const badStep = [0, 2].find((s) => !isStepValid(s));
      if (badStep !== undefined) setStep(badStep);
      setApiErrors(['Please fix the highlighted fields before submitting.']);
      return;
    }

    setLoading(true);
    setApiErrors([]);
    setSuccessMsg('');

    const payload = buildPayload(form);
    const result = await validatePaper(payload);

    if (!result.ok) {
      setApiErrors(result.errors);
      setLoading(false);
      return;
    }

    setSuccessMsg('Input validated — starting paper generation…');
    setLoading(false);

    if (onSubmitSuccess) onSubmitSuccess(payload, queuedImages);
    if (onGenerateStart) onGenerateStart(payload, queuedImages);
  };

  const renderStandardField = (def) => {
    const fieldErr = getFieldError(def.key);
    const hasError = !!fieldErr;
    const className = `form-${def.type === 'textarea' ? 'textarea' : 'input'}${hasError ? ' error' : ''}`;

    return (
      <div
        key={def.key}
        className={`form-field${def.span === 2 ? ' span-2' : ''}`}
      >
        <label className="form-label" htmlFor={`field-${def.key}`}>
          {def.label}
          {def.required
            ? <span className="form-label-required">*</span>
            : <span className="form-label-optional">(optional)</span>
          }
        </label>

        {def.type === 'textarea' ? (
          <textarea
            id={`field-${def.key}`}
            className={className}
            rows={def.rows || 3}
            placeholder={def.placeholder}
            value={form[def.key]}
            onChange={(e) => handleChange(def.key, e.target.value)}
            onBlur={() => setTouched((t) => ({ ...t, [def.key]: true }))}
            required={def.required}
            aria-invalid={hasError}
            aria-describedby={`hint-${def.key}`}
            disabled={disabled}
          />
        ) : (
          <input
            id={`field-${def.key}`}
            type="text"
            className={className}
            placeholder={def.placeholder}
            value={form[def.key]}
            maxLength={def.maxLength}
            onChange={(e) => handleChange(def.key, e.target.value)}
            onBlur={() => setTouched((t) => ({ ...t, [def.key]: true }))}
            required={def.required}
            aria-invalid={hasError}
            aria-describedby={`hint-${def.key}`}
            disabled={disabled}
          />
        )}

        {def.key === 'title' && form.title && (
          <div className="form-char-count">
            {form.title.length} / {def.maxLength}
          </div>
        )}

        {hasError
          ? <div id={`hint-${def.key}`} className="form-error-msg" role="alert">{fieldErr}</div>
          : def.hint && <div id={`hint-${def.key}`} className="form-hint">{def.hint}</div>
        }
      </div>
    );
  };

  const nonEmptyAuthors = form.authors.filter((a) => (
    a.name.trim() || a.department.trim() || a.institution.trim() || a.email.trim()
  ));

  return (
    <form onSubmit={handleSubmit} noValidate>
      {apiErrors.length > 0 && (
        <div className="error-banner" role="alert">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            {apiErrors.map((e, i) => <div key={i}>{e}</div>)}
          </div>
        </div>
      )}

      {successMsg && (
        <div className="success-banner" role="status">
          <CheckCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>{successMsg}</div>
        </div>
      )}

      <div className="form-hint" style={{ marginBottom: 14, color: 'var(--text-secondary)' }}>
        The more real details you give, the fewer placeholders you get.
      </div>

      {/* 4-Step Wizard Navigation */}
      <nav className="wizard-nav" aria-label="Research paper creation steps">
        {WIZARD_STEPS.map((ws, idx) => {
          const isActive = step === idx;
          const isDone = idx < step && isStepValid(idx);
          return (
            <button
              key={ws.id}
              type="button"
              className={`wizard-step-btn${isActive ? ' active' : ''}${isDone ? ' completed' : ''}`}
              onClick={() => handleStepNav(idx)}
              aria-current={isActive ? 'step' : undefined}
              disabled={disabled}
            >
              <span className="wizard-step-num">{isDone ? '✓' : idx + 1}</span>
              <span className="wizard-step-meta">
                <span className="wizard-step-label">{ws.label}</span>
                <span className="wizard-step-sub">{ws.sub}</span>
              </span>
            </button>
          );
        })}
      </nav>

      {/* Step 1: Research Idea */}
      {step === 0 && (
        <div className="wizard-panel">
          <div className="wizard-panel-head">
            <div className="wizard-panel-title">1. Research Idea</div>
            <div className="wizard-panel-desc">
              Define the core topic, problem statement, research scope, and domain.
            </div>
          </div>
          <div className="form-grid">
            {STEP_1_FIELDS.map(renderStandardField)}
          </div>
        </div>
      )}

      {/* Step 2: Authors & Resources */}
      {step === 1 && (
        <div className="wizard-panel">
          <div className="wizard-panel-head">
            <div className="wizard-panel-title">2. Authors &amp; Resources</div>
            <div className="wizard-panel-desc">
              Add team members, datasets, hardware/software details, and optional figures to embed.
            </div>
          </div>

          <div className="form-grid">
            <div className="form-field span-2 team-section" aria-label="Team member information">
              <div className="team-header">
                <div>
                  <div className="form-label">
                    Team Member Information
                    <span className="form-label-optional">(optional)</span>
                  </div>
                  <div className="form-hint">
                    Specify team size to generate individual author blocks for single- or multi-author papers.
                  </div>
                </div>

                <div className="team-count-controls">
                  <label className="form-label" htmlFor="field-team-size" style={{ marginRight: 4 }}>
                    Number of Team Members
                  </label>
                  <input
                    id="field-team-size"
                    type="number"
                    min={1}
                    max={MAX_TEAM_MEMBERS}
                    className="form-input team-count-input"
                    value={form.authors.length}
                    onChange={(e) => handleTeamSizeChange(e.target.value)}
                    disabled={disabled}
                  />
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleAddAuthor}
                    disabled={disabled || form.authors.length >= MAX_TEAM_MEMBERS}
                  >
                    <Plus size={14} />
                    Add Author
                  </button>
                </div>
              </div>

              <div className="author-cards">
                {form.authors.map((author, idx) => (
                  <div key={idx} className="author-card" data-testid={`author-card-${idx + 1}`}>
                    <div className="author-card-header">
                      <span className="author-card-title">Author {idx + 1}</span>
                      {form.authors.length > 1 && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm author-remove-btn"
                          onClick={() => handleRemoveAuthor(idx)}
                          disabled={disabled}
                          aria-label={`Remove Author ${idx + 1}`}
                        >
                          <Trash2 size={13} />
                          Remove
                        </button>
                      )}
                    </div>

                    <div className="author-card-grid">
                      {AUTHOR_FIELDS.map((af) => {
                        const inputId = `author-${idx}-${af.key}`;
                        return (
                          <div key={af.key} className="form-field">
                            <label className="form-label author-sub-label" htmlFor={inputId}>
                              {af.label}
                              <span className="form-label-optional">(optional)</span>
                            </label>
                            <input
                              id={inputId}
                              type={af.type}
                              className="form-input"
                              placeholder={af.placeholder}
                              value={author[af.key]}
                              onChange={(e) => handleAuthorFieldChange(idx, af.key, e.target.value)}
                              disabled={disabled}
                            />
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {STEP_2_RESOURCE_FIELDS.map(renderStandardField)}

            <div className="form-field span-2 image-upload-box">
              <div>
                <label className="form-label" htmlFor="wizard-image-upload">
                  Image Uploads <span className="form-label-optional">(optional — PNG or JPG, multiple allowed)</span>
                </label>
                <div className="form-hint">
                  Queued images are uploaded automatically after draft generation and placed in your selected sections.
                </div>
              </div>

              <div className="image-dropzone">
                <span className="form-hint">
                  {queuedImages.length} / {MAX_QUEUED_IMAGES} images selected (max 5 MB each)
                </span>
                <label className="btn btn-secondary btn-sm" htmlFor="wizard-image-upload" style={{ cursor: 'pointer' }}>
                  <ImagePlus size={14} />
                  Select Images
                  <input
                    id="wizard-image-upload"
                    type="file"
                    accept="image/png,image/jpeg"
                    multiple
                    onChange={handleAddImages}
                    disabled={disabled || queuedImages.length >= MAX_QUEUED_IMAGES}
                    style={{ display: 'none' }}
                  />
                </label>
              </div>

              {imageError && <div className="form-error-msg" role="alert">{imageError}</div>}

              {queuedImages.length > 0 && (
                <div className="queued-images-list">
                  {queuedImages.map((item) => (
                    <div key={item.id} className="queued-image-row">
                      <img src={item.previewUrl} alt={item.caption} className="queued-image-thumb" />
                      <div className="queued-image-fields">
                        <input
                          type="text"
                          className="form-input"
                          placeholder="Figure caption"
                          aria-label={`Caption for ${item.file.name}`}
                          value={item.caption}
                          onChange={(e) => handleUpdateQueuedImage(item.id, 'caption', e.target.value)}
                          disabled={disabled}
                        />
                        <select
                          className="form-input"
                          aria-label={`Target section for ${item.file.name}`}
                          value={item.sectionName}
                          onChange={(e) => handleUpdateQueuedImage(item.id, 'sectionName', e.target.value)}
                          disabled={disabled}
                        >
                          {TARGET_SECTION_OPTIONS.map((sec) => (
                            <option key={sec} value={sec}>{sec}</option>
                          ))}
                        </select>
                      </div>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm author-remove-btn"
                        onClick={() => handleRemoveQueuedImage(item.id)}
                        disabled={disabled}
                        aria-label={`Remove ${item.file.name}`}
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Step 3: Methodology */}
      {step === 2 && (
        <div className="wizard-panel">
          <div className="wizard-panel-head">
            <div className="wizard-panel-title">3. Methodology &amp; Experimental Setup</div>
            <div className="wizard-panel-desc">
              Specify technologies, workflow methodology, parameters, metrics, and diagram types.
            </div>
          </div>

          <div className="form-grid">
            {STEP_3_FIELDS.map(renderStandardField)}

            <div className="form-field span-2 diagram-multiselect">
              <div className="diagram-multiselect-top">
                <div>
                  <span className="form-label">
                    Diagram Types <span className="form-label-optional">(optional — select one or more)</span>
                  </span>
                  <div className="form-hint">
                    Select any combination of IEEE grayscale diagrams to generate in Methodology.
                  </div>
                </div>
                {form.diagram_types.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => {
                      setForm((f) => ({ ...f, diagram_types: [] }));
                      clearFeedback();
                    }}
                    disabled={disabled}
                  >
                    Clear selection
                  </button>
                )}
              </div>

              <div className="diagram-option-grid" role="group" aria-label="Diagram Types">
                {DIAGRAM_OPTIONS.map((opt) => {
                  const selected = form.diagram_types.includes(opt.value);
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      id={`diagram-opt-${opt.value}`}
                      role="checkbox"
                      aria-checked={selected}
                      className={`diagram-option-btn${selected ? ' selected' : ''}`}
                      onClick={() => handleToggleDiagramType(opt.value)}
                      disabled={disabled}
                    >
                      <span className="diagram-check-indicator" aria-hidden="true">
                        {selected ? '✓' : ''}
                      </span>
                      <span className="diagram-option-text">
                        <span className="diagram-option-label">{opt.label}</span>
                        <span className="diagram-option-desc">{opt.desc}</span>
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="diagram-selected-chips" aria-live="polite">
                {form.diagram_types.length === 0 ? (
                  <span className="form-hint">No diagram types selected — diagram generation will be skipped.</span>
                ) : (
                  form.diagram_types.map((val) => {
                    const match = DIAGRAM_OPTIONS.find((o) => o.value === val);
                    return (
                      <span key={val} className="diagram-chip">
                        {match ? match.label : val}
                        <button
                          type="button"
                          className="diagram-chip-remove"
                          onClick={() => handleToggleDiagramType(val)}
                          disabled={disabled}
                          aria-label={`Remove ${match ? match.label : val}`}
                        >
                          <X size={12} />
                        </button>
                      </span>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Step 4: Review & Generate */}
      {step === 3 && (
        <div className="wizard-panel">
          <div className="wizard-panel-head">
            <div className="wizard-panel-title">4. Review &amp; Generate</div>
            <div className="wizard-panel-desc">
              Review your grounded inputs, specify an optional target venue, and submit to generate your IEEE paper.
            </div>
          </div>

          <div className="review-grid">
            <div className="review-card">
              <div className="review-card-head">
                <span className="review-card-title">Research Idea</span>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setStep(0)} disabled={disabled}>
                  Edit
                </button>
              </div>
              <div className="review-dl">
                <div className="review-row">
                  <span className="review-dt">Title</span>
                  <span className="review-dd">{form.title || '—'}</span>
                </div>
                {form.research_domain && (
                  <div className="review-row">
                    <span className="review-dt">Domain</span>
                    <span className="review-dd">{form.research_domain}</span>
                  </div>
                )}
                <div className="review-row">
                  <span className="review-dt">Problem Statement</span>
                  <span className="review-dd">{form.problem_statement || '—'}</span>
                </div>
              </div>
            </div>

            <div className="review-card">
              <div className="review-card-head">
                <span className="review-card-title">Authors &amp; Resources</span>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setStep(1)} disabled={disabled}>
                  Edit
                </button>
              </div>
              <div className="review-dl">
                <div className="review-row">
                  <span className="review-dt">Authors ({nonEmptyAuthors.length})</span>
                  <span className="review-dd">
                    {nonEmptyAuthors.length
                      ? nonEmptyAuthors.map((a, i) => a.name || a.email || `Author ${i + 1}`).join(', ')
                      : 'Anonymous (no author entered)'}
                  </span>
                </div>
                <div className="review-row">
                  <span className="review-dt">Dataset / Hardware / Tools</span>
                  <span className="review-dd">
                    {[form.dataset, form.hardware_components, form.tool_versions].filter(Boolean).join(' · ') || 'None specified'}
                  </span>
                </div>
                <div className="review-row">
                  <span className="review-dt">Queued Image Uploads</span>
                  <span className="review-dd">
                    {queuedImages.length ? `${queuedImages.length} image(s) ready` : 'None'}
                  </span>
                </div>
              </div>
            </div>

            <div className="review-card" style={{ gridColumn: '1 / -1' }}>
              <div className="review-card-head">
                <span className="review-card-title">Methodology &amp; Selected Diagrams</span>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setStep(2)} disabled={disabled}>
                  Edit
                </button>
              </div>
              <div className="review-dl">
                <div className="review-row">
                  <span className="review-dt">Technologies</span>
                  <span className="review-dd">{form.technologies || '—'}</span>
                </div>
                <div className="review-row">
                  <span className="review-dt">Selected Diagrams ({form.diagram_types.length})</span>
                  <span className="review-dd">
                    {form.diagram_types.length
                      ? form.diagram_types
                        .map((v) => DIAGRAM_OPTIONS.find((o) => o.value === v)?.label || v)
                        .join(', ')
                      : 'None selected (diagram step skipped)'}
                  </span>
                </div>
                {form.evaluation_metrics && (
                  <div className="review-row">
                    <span className="review-dt">Evaluation Metrics</span>
                    <span className="review-dd">{form.evaluation_metrics}</span>
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="form-grid">
            {renderStandardField(VENUE_FIELD)}
          </div>
        </div>
      )}

      {/* Wizard Footer Controls */}
      <div className="wizard-footer">
        <div className="wizard-footer-left">
          <button
            type="button"
            className="btn btn-ghost"
            onClick={handleReset}
            disabled={loading || disabled}
          >
            <RotateCcw size={15} />
            Reset
          </button>
          <span className="form-hint" style={{ fontWeight: 600 }}>
            Step {step + 1} of {WIZARD_STEPS.length}
          </span>
        </div>

        <div className="wizard-footer-right">
          {step > 0 && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => {
                clearFeedback();
                setStep((s) => Math.max(0, s - 1));
              }}
              disabled={loading || disabled}
            >
              <ArrowLeft size={15} />
              Back
            </button>
          )}

          {step < WIZARD_STEPS.length - 1 ? (
            <button
              type="button"
              id="wizard-next-btn"
              className="btn btn-primary"
              onClick={handleNextStep}
              disabled={loading || disabled}
            >
              Continue
              <ArrowRight size={15} />
            </button>
          ) : (
            <button
              type="submit"
              id="generate-btn"
              className="btn btn-primary btn-lg"
              disabled={loading || disabled}
            >
              {loading ? (
                <>
                  <span className="spinner" />
                  Validating…
                </>
              ) : (
                <>
                  Generate Research Paper
                  <ArrowRight size={16} />
                </>
              )}
            </button>
          )}
        </div>
      </div>
    </form>
  );
}

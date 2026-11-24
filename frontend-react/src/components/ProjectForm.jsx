import { useState } from 'react';
import { AlertCircle, CheckCircle, RotateCcw, Zap } from 'lucide-react';
import { validatePaper, buildPayload } from '../services/paperApi';

const INITIAL_FORM = {
  title: '',
  problem_statement: '',
  description: '',
  technologies: '',
  methodology: '',
  dataset: '',
  results: '',
  target_venue: '',
  author_names: '',
  affiliation: '',
  hardware_components: '',
  key_parameters: '',
  num_experiments: '',
  evaluation_metrics: '',
  tool_versions: '',
  limitations: '',
  future_work: '',
  diagram_type: 'architecture',
};

const REQUIRED = ['title', 'problem_statement', 'description', 'technologies', 'methodology'];

const FIELD_DEFS = [
  {
    key: 'title',
    label: 'Paper / Project Title',
    type: 'input',
    required: true,
    placeholder: 'e.g. Automated Plant Disease Detection Using Deep Learning',
    hint: '5–300 characters',
    maxLength: 300,
    span: 2,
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
    key: 'dataset',
    label: 'Dataset',
    type: 'input',
    required: false,
    placeholder: 'e.g. PlantVillage dataset — 54,305 images, 38 disease classes',
    span: 1,
  },
  {
    key: 'results',
    label: 'Results / Findings',
    type: 'textarea',
    required: false,
    rows: 3,
    placeholder: 'Key results (accuracy, F1-score, etc.). Leave blank → placeholder in draft.',
    span: 1,
  },
  {
    key: 'author_names',
    label: 'Author Name(s)',
    type: 'input',
    required: false,
    placeholder: 'e.g. Rishu Pandey, Jane Doe',
    span: 1,
  },
  {
    key: 'affiliation',
    label: 'Affiliation',
    type: 'input',
    required: false,
    placeholder: 'e.g. Dept. of Computer Science, XYZ University',
    span: 1,
  },
  {
    key: 'target_venue',
    label: 'Target Venue',
    type: 'input',
    required: false,
    placeholder: 'e.g. IEEE ICASSP 2027, IEEE Access',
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
    span: 2,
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

export default function ProjectForm({ onSubmitSuccess, onGenerateStart, disabled }) {
  const [form, setForm] = useState(INITIAL_FORM);
  const [touched, setTouched] = useState({});
  const [loading, setLoading] = useState(false);
  const [apiErrors, setApiErrors] = useState([]);
  const [successMsg, setSuccessMsg] = useState('');

  const handleChange = (key, value) => {
    setForm(f => ({ ...f, [key]: value }));
    setTouched(t => ({ ...t, [key]: true }));
    if (apiErrors.length) setApiErrors([]);
    if (successMsg) setSuccessMsg('');
  };

  const getFieldError = (key) => {
    if (!touched[key]) return null;
    const val = form[key]?.trim() || '';
    if (REQUIRED.includes(key) && !val) return 'This field is required.';
    if (key === 'title' && val && val.length < 5) return 'Must be at least 5 characters.';
    if (['problem_statement', 'description', 'methodology'].includes(key) && val && val.length < 20)
      return 'Must be at least 20 characters.';
    return null;
  };

  const isFormValid = () => REQUIRED.every(k => (form[k]?.trim() || '').length >= (
    k === 'title' ? 5 : ['problem_statement', 'description', 'methodology'].includes(k) ? 20 : 1
  ));

  const handleReset = () => {
    setForm(INITIAL_FORM);
    setTouched({});
    setApiErrors([]);
    setSuccessMsg('');
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    // Touch all required fields to trigger validation
    const allTouched = {};
    REQUIRED.forEach(k => { allTouched[k] = true; });
    setTouched(prev => ({ ...prev, ...allTouched }));

    if (!isFormValid()) {
      setApiErrors(['Please fix the highlighted fields before submitting.']);
      return;
    }

    setLoading(true);
    setApiErrors([]);
    setSuccessMsg('');

    const payload = buildPayload(form);

    // Step 1: Validate with backend
    const result = await validatePaper(payload);

    if (!result.ok) {
      setApiErrors(result.errors);
      setLoading(false);
      return;
    }

    // Validation succeeded — notify parent to start generation pipeline
    setSuccessMsg('Input validated ✓ — Starting generation pipeline…');
    setLoading(false);

    if (onSubmitSuccess) onSubmitSuccess(payload);
    if (onGenerateStart) onGenerateStart(payload);
  };

  return (
    <form onSubmit={handleSubmit} noValidate>
      {/* Error banner */}
      {apiErrors.length > 0 && (
        <div className="error-banner" role="alert">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            {apiErrors.map((e, i) => <div key={i}>{e}</div>)}
          </div>
        </div>
      )}

      {/* Success banner */}
      {successMsg && (
        <div className="success-banner" role="status">
          <CheckCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>{successMsg}</div>
        </div>
      )}

      <div className="form-hint" style={{ marginBottom: 14, color: 'var(--text-secondary)' }}>
        The more real details you give, the fewer placeholders you get.
      </div>

      <div className="form-grid">
        {FIELD_DEFS.map(def => {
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
                  onChange={e => handleChange(def.key, e.target.value)}
                  onBlur={() => setTouched(t => ({ ...t, [def.key]: true }))}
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
                  onChange={e => handleChange(def.key, e.target.value)}
                  onBlur={() => setTouched(t => ({ ...t, [def.key]: true }))}
                  required={def.required}
                  aria-invalid={hasError}
                  aria-describedby={`hint-${def.key}`}
                  disabled={disabled}
                />
              )}

              {/* Character count for title */}
              {def.key === 'title' && form.title && (
                <div className="form-char-count">
                  {form.title.length} / {def.maxLength}
                </div>
              )}

              {/* Hint or error */}
              {hasError
                ? <div id={`hint-${def.key}`} className="form-error-msg" role="alert">{fieldErr}</div>
                : def.hint && <div id={`hint-${def.key}`} className="form-hint">{def.hint}</div>
              }
            </div>
          );
        })}

        <div className="form-field">
          <label className="form-label" htmlFor="field-diagram_type">
            Diagram Type <span className="form-label-optional">(optional)</span>
          </label>
          <select
            id="field-diagram_type"
            className="form-input"
            value={form.diagram_type || 'architecture'}
            onChange={e => handleChange('diagram_type', e.target.value)}
            disabled={disabled}
          >
            <option value="architecture">System Architecture</option>
            <option value="flowchart">Process Flowchart</option>
            <option value="data_flow">Data Flow Diagram</option>
            <option value="sequence">Sequence Diagram</option>
          </select>
          <div className="form-hint">
            IEEE grayscale block diagram style generated in Methodology
          </div>
        </div>
      </div>

      {/* Actions */}
      <div className="form-actions">
        <button
          type="button"
          className="btn btn-ghost"
          onClick={handleReset}
          disabled={loading || disabled}
        >
          <RotateCcw size={15} />
          Reset
        </button>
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
              <Zap size={16} />
              Generate Research Paper
            </>
          )}
        </button>
      </div>
    </form>
  );
}

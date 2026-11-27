import { useEffect, useRef, useState } from 'react';
import { AlertCircle, ArrowRight, Eye, EyeOff, Moon, Sun } from 'lucide-react';
import BrandLogo from './BrandLogo';
import { signIn, signUp } from '../services/authApi';

const SPARK_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315];

export default function AuthPage({
  initialMode = 'signin',
  theme = 'light',
  onToggleTheme,
  onAuthSuccess,
  onContinueGuest,
}) {
  const [mode, setMode] = useState(initialMode === 'signup' ? 'signup' : 'signin');
  const [fullName, setFullName] = useState('');
  const [affiliation, setAffiliation] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [touched, setTouched] = useState({});
  const [submitted, setSubmitted] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [successState, setSuccessState] = useState(null);
  const successTimerRef = useRef(null);

  useEffect(() => () => {
    if (successTimerRef.current) clearTimeout(successTimerRef.current);
  }, []);

  const isSignUp = mode === 'signup';
  const isDark = theme === 'dark';

  const switchMode = (nextMode) => {
    setMode(nextMode);
    setTouched({});
    setSubmitted(false);
    setErrorMsg('');
  };

  const getFieldError = (field) => {
    if (field === 'fullName' && isSignUp && fullName.trim().length < 2) {
      return 'Full name must be at least 2 characters.';
    }
    if (field === 'email' && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      return 'Enter a valid email address.';
    }
    if (field === 'password') {
      if (isSignUp && password.length < 6) return 'Password must be at least 6 characters.';
      if (!isSignUp && !password) return 'Password is required.';
    }
    if (field === 'confirmPassword' && isSignUp && confirmPassword !== password) {
      return 'Passwords do not match.';
    }
    return '';
  };

  const showErrorFor = (field) => (submitted || touched[field] ? getFieldError(field) : '');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitted(true);
    setErrorMsg('');

    const fieldsToCheck = isSignUp
      ? ['fullName', 'email', 'password', 'confirmPassword']
      : ['email', 'password'];
    if (fieldsToCheck.some((f) => Boolean(getFieldError(f)))) return;

    setSubmitting(true);
    try {
      const data = isSignUp
        ? await signUp({
            full_name: fullName.trim(),
            email: email.trim(),
            password,
            affiliation: affiliation.trim(),
          })
        : await signIn({
            email: email.trim(),
            password,
          });
      setSuccessState({
        name: data.user?.full_name || 'Researcher',
        isSignUp,
      });
      successTimerRef.current = setTimeout(() => {
        onAuthSuccess?.(data.token, data.user);
      }, 950);
    } catch (err) {
      setErrorMsg(err.message || 'Unable to authenticate.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="auth-topbar">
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
      </div>

      <div className="auth-shell">
        <section className="auth-brand-panel" aria-label="Workspace overview">
          <div className="auth-brand-mark">
            <BrandLogo size={52} />
            <div>
              <div className="auth-brand-eyebrow">Academic Research Studio</div>
              <div className="auth-brand-name">IEEE Paper Generator</div>
            </div>
          </div>

          <div className="auth-brand-art">
            <img
              src="/sidebar-illustration.png"
              alt="Research manuscript illustration"
              className="auth-brand-art-img"
            />
          </div>
        </section>

        <section className="auth-form-panel">
          {successState && (
            <div className="auth-success-overlay" role="status" aria-live="polite">
              <div className="auth-success-badge">
                <span className="auth-success-ring" aria-hidden="true" />
                {SPARK_ANGLES.map((deg, idx) => (
                  <span
                    key={deg}
                    className={`auth-spark${idx % 2 === 1 ? ' alt' : ''}`}
                    style={{ '--angle': `${deg}deg` }}
                    aria-hidden="true"
                  />
                ))}
                <svg className="auth-check-svg" viewBox="0 0 36 36" fill="none" aria-hidden="true">
                  <path
                    className="auth-check-path"
                    d="M9.5 18.5L15.5 24.5L26.5 12.5"
                    stroke="currentColor"
                    strokeWidth="3.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
              <h3 className="auth-success-title">
                {successState.isSignUp ? 'Account created!' : 'Signed in!'}
              </h3>
              <p className="auth-success-sub">
                Welcome, {successState.name}. Opening workspace…
              </p>
            </div>
          )}

          <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
            <button
              type="button"
              role="tab"
              aria-selected={!isSignUp}
              className={`auth-tab-btn${!isSignUp ? ' active' : ''}`}
              onClick={() => switchMode('signin')}
            >
              Sign In
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isSignUp}
              className={`auth-tab-btn${isSignUp ? ' active' : ''}`}
              onClick={() => switchMode('signup')}
            >
              Sign Up
            </button>
          </div>

          <div className="auth-form-header">
            <h2 className="auth-form-title">
              {isSignUp ? 'Create your researcher account' : 'Welcome back'}
            </h2>
            <p className="auth-form-subtitle">
              {isSignUp
                ? 'Set up your profile to access paper drafting and saved history.'
                : 'Sign in with your email and password to continue.'}
            </p>
          </div>

          {errorMsg && (
            <div className="error-banner" role="alert" style={{ marginBottom: 16 }}>
              <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
              <div>{errorMsg}</div>
            </div>
          )}

          <form onSubmit={handleSubmit} noValidate className="auth-form-fields">
            {isSignUp && (
              <div className="auth-field-row">
                <div className="form-field">
                  <label className="form-label" htmlFor="auth-fullname">
                    Full Name <span className="form-label-required">*</span>
                  </label>
                  <input
                    id="auth-fullname"
                    type="text"
                    className={`form-input${showErrorFor('fullName') ? ' error' : ''}`}
                    placeholder="e.g. Dr. Asha Nair"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    onBlur={() => setTouched((t) => ({ ...t, fullName: true }))}
                    disabled={submitting}
                    autoComplete="name"
                  />
                  {showErrorFor('fullName') && (
                    <div className="form-error-msg" role="alert">{showErrorFor('fullName')}</div>
                  )}
                </div>

                <div className="form-field">
                  <label className="form-label" htmlFor="auth-affiliation">
                    Affiliation <span className="form-label-optional">(Optional)</span>
                  </label>
                  <input
                    id="auth-affiliation"
                    type="text"
                    className="form-input"
                    placeholder="e.g. CSE, NIT"
                    value={affiliation}
                    onChange={(e) => setAffiliation(e.target.value)}
                    disabled={submitting}
                    autoComplete="organization"
                  />
                </div>
              </div>
            )}

            <div className="form-field">
              <label className="form-label" htmlFor="auth-email">
                Email Address <span className="form-label-required">*</span>
              </label>
              <input
                id="auth-email"
                type="email"
                className={`form-input${showErrorFor('email') ? ' error' : ''}`}
                placeholder="researcher@university.edu"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                onBlur={() => setTouched((t) => ({ ...t, email: true }))}
                disabled={submitting}
                autoComplete="email"
              />
              {showErrorFor('email') && (
                <div className="form-error-msg" role="alert">{showErrorFor('email')}</div>
              )}
            </div>

            <div className={isSignUp ? 'auth-field-row' : undefined}>
              <div className="form-field">
                <label className="form-label" htmlFor="auth-password">
                  Password <span className="form-label-required">*</span>
                </label>
                <div className="auth-password-wrap">
                  <input
                    id="auth-password"
                    type={showPassword ? 'text' : 'password'}
                    className={`form-input${showErrorFor('password') ? ' error' : ''}`}
                    placeholder={isSignUp ? 'Min 6 chars' : 'Enter your password'}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    onBlur={() => setTouched((t) => ({ ...t, password: true }))}
                    disabled={submitting}
                    autoComplete={isSignUp ? 'new-password' : 'current-password'}
                  />
                  <button
                    type="button"
                    className="auth-eye-btn"
                    onClick={() => setShowPassword((s) => !s)}
                    aria-label={showPassword ? 'Hide password' : 'Show password'}
                  >
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
                {showErrorFor('password') && (
                  <div className="form-error-msg" role="alert">{showErrorFor('password')}</div>
                )}
              </div>

              {isSignUp && (
                <div className="form-field">
                  <label className="form-label" htmlFor="auth-confirm-password">
                    Confirm Password <span className="form-label-required">*</span>
                  </label>
                  <input
                    id="auth-confirm-password"
                    type={showPassword ? 'text' : 'password'}
                    className={`form-input${showErrorFor('confirmPassword') ? ' error' : ''}`}
                    placeholder="Re-enter password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    onBlur={() => setTouched((t) => ({ ...t, confirmPassword: true }))}
                    disabled={submitting}
                    autoComplete="new-password"
                  />
                  {showErrorFor('confirmPassword') && (
                    <div className="form-error-msg" role="alert">{showErrorFor('confirmPassword')}</div>
                  )}
                </div>
              )}
            </div>

            <button
              type="submit"
              className="btn btn-primary btn-lg w-full"
              disabled={submitting}
              style={{ marginTop: 4 }}
            >
              {submitting
                ? (isSignUp ? 'Creating account…' : 'Signing in…')
                : (isSignUp ? 'Create Account' : 'Sign In')}
              <ArrowRight size={16} />
            </button>
          </form>

          <div className="auth-footer-switch">
            <span>
              {isSignUp ? 'Already have an account?' : 'New to IEEE Paper Generator?'}
            </span>
            <button
              type="button"
              className="auth-link-btn"
              onClick={() => switchMode(isSignUp ? 'signin' : 'signup')}
            >
              {isSignUp ? 'Sign In' : 'Sign Up'}
            </button>
          </div>

          {onContinueGuest && (
            <button
              type="button"
              className="btn btn-ghost w-full auth-guest-btn"
              onClick={onContinueGuest}
            >
              Continue as Guest
            </button>
          )}
        </section>
      </div>
    </div>
  );
}

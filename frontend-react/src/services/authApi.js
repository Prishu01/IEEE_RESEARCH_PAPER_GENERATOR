/**
 * authApi.js — Client authentication service & session storage helpers.
 */

const AUTH_BASE = '/api/auth';
const TOKEN_KEY = 'ieee-auth-token';
const USER_KEY = 'ieee-auth-user';

async function parseError(res) {
  let detail = `Authentication error (${res.status})`;
  try {
    const body = await res.json();
    if (Array.isArray(body?.detail)) {
      detail = body.detail.map((e) => e.msg || String(e)).join(' ');
    } else if (typeof body?.detail === 'string') {
      detail = body.detail;
    }
  } catch (_) {
    /* ignore non-JSON body */
  }
  return detail;
}

export function getStoredAuth() {
  try {
    const token = localStorage.getItem(TOKEN_KEY) || '';
    const rawUser = localStorage.getItem(USER_KEY);
    const user = rawUser ? JSON.parse(rawUser) : null;
    if (token && user && user.email) return { token, user };
  } catch (_) {
    /* corrupted storage */
  }
  return { token: '', user: null };
}

export function saveStoredAuth(token, user) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearStoredAuth() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

export async function signUp({ full_name, email, password, affiliation = '' }) {
  const res = await fetch(`${AUTH_BASE}/signup`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ full_name, email, password, affiliation }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function signIn({ email, password }) {
  const res = await fetch(`${AUTH_BASE}/signin`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchCurrentUser(token) {
  const res = await fetch(`${AUTH_BASE}/me`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function signOut(token) {
  try {
    await fetch(`${AUTH_BASE}/signout`, {
      method: 'POST',
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
  } catch (_) {
    /* client state always clears */
  } finally {
    clearStoredAuth();
  }
}

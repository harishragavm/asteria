/**
 * ASTERIA Authentication Service Layer
 * Prepared for seamless integration with Python FastAPI backend.
 *
 * Security compliance:
 * - Passwords are NEVER stored in localStorage or sessionStorage.
 * - Google OAuth client credentials are kept secure and validated.
 * - Distinguishes live FastAPI endpoints from development preview mode.
 */

import { apiRequest, getStoredToken, setStoredToken, isBackendConfigured } from './apiClient';

const PREVIEW_USER_KEY = 'asteria_preview_user';

/**
 * Helper to get preview user metadata (no credentials stored).
 */
function getPreviewUser() {
  try {
    const raw = localStorage.getItem(PREVIEW_USER_KEY) || sessionStorage.getItem(PREVIEW_USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

/**
 * Helper to save sanitized user metadata.
 */
function savePreviewUser(user, rememberMe = false) {
  const sanitized = {
    id: user.id || 'usr_' + Math.random().toString(36).substring(2, 9),
    name: user.name || 'Editorial Member',
    email: user.email,
    role: user.role || 'Member',
    authProvider: user.authProvider || 'email',
    createdAt: user.createdAt || new Date().toISOString()
  };
  const targetStorage = rememberMe ? localStorage : sessionStorage;
  targetStorage.setItem(PREVIEW_USER_KEY, JSON.stringify(sanitized));
  return sanitized;
}

function clearPreviewUser() {
  localStorage.removeItem(PREVIEW_USER_KEY);
  sessionStorage.removeItem(PREVIEW_USER_KEY);
}

/**
 * 1. Log in with email and password.
 * @param {string} email
 * @param {string} password
 * @param {boolean} rememberMe
 */
export async function loginWithEmail(email, password, rememberMe = false) {
  if (!email || !password) {
    return { success: false, error: 'Both email and password are required.' };
  }

  // 1A. LIVE BACKEND MODE (FastAPI)
  if (isBackendConfigured()) {
    const res = await apiRequest('/api/v1/auth/login', {
      method: 'POST',
      body: { username: email, password: password }
    });

    if (res.error) {
      return { success: false, error: res.error };
    }

    const { access_token, user } = res.data;
    setStoredToken(access_token, rememberMe);
    savePreviewUser(user, rememberMe);
    return { success: true, user, isPreview: false };
  }

  // 1B. PREVIEW ARCHITECTURE MODE (FastAPI is not yet deployed)
  // Transparent mock simulation that clearly signals preview status to the UI.
  // Validate basic format:
  if (!email.includes('@') || !email.includes('.')) {
    return { success: false, error: 'Please enter a valid email address.' };
  }
  if (password.length < 8) {
    return { success: false, error: 'Password must be at least 8 characters in length.' };
  }

  // Simulate network latency (400ms)
  await new Promise((r) => setTimeout(r, 400));

  const previewToken = 'ast_preview_jwt_' + Math.random().toString(36).substring(2, 12);
  setStoredToken(previewToken, rememberMe);

  // Derive human-readable name from email handle if none stored
  const emailPrefix = email.split('@')[0];
  const formattedName = emailPrefix
    .replace(/[._-]/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());

  const user = savePreviewUser(
    {
      name: formattedName || 'Member',
      email: email.toLowerCase().trim(),
      role: 'Member',
      authProvider: 'email'
    },
    rememberMe
  );

  return {
    success: true,
    user,
    token: previewToken,
    isPreview: true,
    note: 'Active in Frontend Preview Mode. Ready for FastAPI connection.'
  };
}

/**
 * 2. Register a new user account with full name, email, and password.
 * @param {string} name
 * @param {string} email
 * @param {string} password
 */
export async function registerWithEmail(name, email, password) {
  if (!name || !name.trim()) {
    return { success: false, error: 'Full name is required.' };
  }
  if (!email || !email.includes('@')) {
    return { success: false, error: 'Valid email address is required.' };
  }
  if (!password || password.length < 8) {
    return { success: false, error: 'Password must be at least 8 characters.' };
  }

  // 2A. LIVE BACKEND MODE
  if (isBackendConfigured()) {
    const res = await apiRequest('/api/v1/auth/register', {
      method: 'POST',
      body: { name: name.trim(), email: email.toLowerCase().trim(), password }
    });

    if (res.error) {
      return { success: false, error: res.error };
    }

    const { access_token, user } = res.data;
    setStoredToken(access_token, false);
    savePreviewUser(user, false);
    return { success: true, user, isPreview: false };
  }

  // 2B. PREVIEW MODE
  await new Promise((r) => setTimeout(r, 500));

  const previewToken = 'ast_preview_jwt_' + Math.random().toString(36).substring(2, 12);
  setStoredToken(previewToken, false);

  const user = savePreviewUser(
    {
      name: name.trim(),
      email: email.toLowerCase().trim(),
      role: 'Member',
      authProvider: 'email'
    },
    false
  );

  return {
    success: true,
    user,
    token: previewToken,
    isPreview: true
  };
}

/**
 * 3. Google Authentication
 * Adheres strictly to security requirements:
 * - Does not pretend Google OAuth is functional without real client credentials.
 * - Does not expose client secrets.
 * - Informs the user/developer regarding the required FastAPI backend integration endpoint.
 */
export async function loginWithGoogle() {
  const googleClientId = import.meta.env.VITE_GOOGLE_CLIENT_ID;

  if (!googleClientId) {
    return {
      success: false,
      requiresConfiguration: true,
      error: 'Google OAuth is not configured on this environment.',
      details: {
        envVarNeeded: 'VITE_GOOGLE_CLIENT_ID',
        backendEndpoint: '/api/v1/auth/google/callback',
        securityProtocol: 'PKCE or Backend Authorization Code Flow'
      }
    };
  }

  // If client ID is present, initiate real OAuth flow or FastAPI redirect
  if (isBackendConfigured()) {
    window.location.href = `${import.meta.env.VITE_API_BASE_URL}/api/v1/auth/google/login`;
    return { success: true, redirecting: true };
  }

  return {
    success: false,
    error: 'Backend endpoint is required for Google OAuth token exchange.'
  };
}

/**
 * 4. Log out user and destroy session tokens.
 */
export async function logout() {
  if (isBackendConfigured()) {
    try {
      await apiRequest('/api/v1/auth/logout', { method: 'POST', requiresAuth: true });
    } catch (e) {
      console.warn('Backend logout warning:', e);
    }
  }

  setStoredToken(null);
  clearPreviewUser();
  return { success: true };
}

/**
 * 5. Get current authenticated user profile.
 * Preserves existing JWT tokens during transient backend startup/network errors;
 * only clears session credentials when the server explicitly returns 401/403.
 */
export async function getCurrentUser() {
  const token = getStoredToken();
  if (!token) {
    return null;
  }

  if (isBackendConfigured()) {
    const res = await apiRequest('/api/v1/auth/me', { requiresAuth: true });
    if (res.error) {
      if (res.status === 401 || res.status === 403) {
        setStoredToken(null);
        clearPreviewUser();
        return null;
      }
      const connErr = new Error(res.error);
      connErr.status = res.status;
      connErr.code = res.code || null;
      connErr.errorKind = res.errorKind || 'unreachable';
      throw connErr;
    }
    return res.data;
  }

  // In preview mode:
  const user = getPreviewUser();
  if (!user) {
    // Session token existed without user data, clear it
    setStoredToken(null);
    return null;
  }
  return { ...user, isPreview: true };
}

/**
 * 6. Request password reset email.
 * @param {string} email
 */
export async function requestPasswordReset(email) {
  if (!email || !email.includes('@')) {
    return { success: false, error: 'A valid email address is required.' };
  }

  if (isBackendConfigured()) {
    const res = await apiRequest('/api/v1/auth/forgot-password', {
      method: 'POST',
      body: { email: email.toLowerCase().trim() }
    });

    if (res.error) {
      return { success: false, error: res.error };
    }
    return { success: true, message: res.data?.message || 'Password reset link sent.' };
  }

  // Preview simulation
  await new Promise((r) => setTimeout(r, 600));
  return {
    success: true,
    message: `A password reset link has been sent to ${email}.`
  };
}

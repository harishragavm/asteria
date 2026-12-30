/**
 * ASTERIA API Client
 * Clean HTTP abstraction layer prepared for FastAPI backend integration.
 * Adheres to strict frontend security practices.
 */

export function normalizeApiBaseUrl(rawUrl) {
  return String(rawUrl || '').trim().replace(/\/+$/, '');
}

const API_BASE_URL = normalizeApiBaseUrl(
  typeof import.meta !== 'undefined' ? import.meta.env?.VITE_API_BASE_URL : ''
);

export function getApiBaseUrl() {
  return API_BASE_URL;
}

export function buildApiUrl(endpoint) {
  const path = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
  return `${API_BASE_URL}${path}`;
}
const DEFAULT_REQUEST_TIMEOUT_MS = 20000;
const STARTUP_RETRY_DELAYS_MS = [450, 900];

export function classifyApiFailure(status, code = null) {
  if (status === 401 || status === 403) return 'auth_error';
  if (status === 503 || code === 'BACKEND_UNREACHABLE' || code === 'ECONNREFUSED') return 'unreachable';
  if (status === 504 || code === 'BACKEND_TIMEOUT' || code === 'REQUEST_TIMEOUT') return 'timeout';
  if (status === 0) return 'network_error';
  if (status >= 500) return 'server_error';
  if (status >= 400) return 'client_error';
  return 'unknown_error';
}

function shouldRetryStartupRequest(method, status, code) {
  const upper = String(method || 'GET').toUpperCase();
  if (upper !== 'GET' && upper !== 'HEAD') {
    return false;
  }
  return (
    status === 503 &&
    (code === 'BACKEND_UNREACHABLE' || code === 'ECONNREFUSED' || code === 'PROXY_ERROR' || !code)
  );
}

/**
 * Retrieves the current authentication token from storage.
 * Note: Real JWT tokens or preview session identifiers are retrieved here.
 * User passwords are NEVER stored in any browser storage.
 */
export const getStoredToken = () => {
  try {
    return localStorage.getItem('asteria_token') || sessionStorage.getItem('asteria_token') || null;
  } catch (e) {
    console.error('Storage access error:', e);
    return null;
  }
};

/**
 * Persists or clears the authentication token.
 * @param {string|null} token
 * @param {boolean} rememberMe
 */
export const setStoredToken = (token, rememberMe = false) => {
  try {
    if (!token) {
      localStorage.removeItem('asteria_token');
      sessionStorage.removeItem('asteria_token');
      return;
    }
    if (rememberMe) {
      localStorage.setItem('asteria_token', token);
      sessionStorage.removeItem('asteria_token');
    } else {
      sessionStorage.setItem('asteria_token', token);
      localStorage.removeItem('asteria_token');
    }
  } catch (e) {
    console.error('Storage write error:', e);
  }
};

/**
 * Checks whether a live FastAPI backend is configured.
 * Returns true to route API requests through the Vite proxy or API base URL.
 */
export const isBackendConfigured = () => {
  return true;
};

/**
 * Universal fetch wrapper for API calls with automatic headers and error handling.
 */
export async function apiRequest(
  endpoint,
  { method = 'GET', body, headers = {}, requiresAuth = false, timeoutMs = DEFAULT_REQUEST_TIMEOUT_MS, maxStartupRetries = 2 } = {}
) {
  const finalHeaders = {
    'Content-Type': 'application/json',
    Accept: 'application/json',
    ...headers
  };

  if (requiresAuth) {
    const token = getStoredToken();
    if (token) {
      finalHeaders['Authorization'] = `Bearer ${token}`;
    }
  }

  const url = buildApiUrl(endpoint);
  const retryCap = Math.max(0, Math.min(2, Number(maxStartupRetries) || 0));

  for (let attempt = 0; attempt <= retryCap; attempt += 1) {
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId =
      controller && timeoutMs > 0
        ? setTimeout(() => controller.abort(), timeoutMs)
        : null;

    try {
      const response = await fetch(url, {
        method,
        headers: finalHeaders,
        credentials: 'include',
        body: body ? JSON.stringify(body) : undefined,
        signal: controller?.signal
      });

      const isJson = response.headers.get('content-type')?.includes('application/json');
      const data = isJson ? await response.json().catch(() => null) : await response.text().catch(() => '');

      if (!response.ok) {
        const respCode = (isJson && data?.code) || null;
        if (attempt < retryCap && shouldRetryStartupRequest(method, response.status, respCode)) {
          await new Promise((r) => setTimeout(r, STARTUP_RETRY_DELAYS_MS[attempt] || 600));
          continue;
        }
        const errorMsg = (isJson && data?.detail) || data?.message || `Request failed with status ${response.status}`;
        return {
          data: null,
          error: errorMsg,
          status: response.status,
          code: respCode,
          errorKind: classifyApiFailure(response.status, respCode)
        };
      }

      return { data, error: null, status: response.status, code: null, errorKind: null };
    } catch (error) {
      const isTimeout = error?.name === 'AbortError';
      const code = isTimeout ? 'REQUEST_TIMEOUT' : 'NETWORK_ERROR';
      const status = isTimeout ? 504 : 0;

      if (!isTimeout && attempt < retryCap && String(method || 'GET').toUpperCase() === 'GET') {
        await new Promise((r) => setTimeout(r, STARTUP_RETRY_DELAYS_MS[attempt] || 600));
        continue;
      }

      return {
        data: null,
        error: isTimeout
          ? 'Request timed out waiting for the ASTERIA backend.'
          : error?.message || 'Network connection failed. Unable to reach server.',
        status,
        code,
        errorKind: classifyApiFailure(status, code)
      };
    } finally {
      if (timeoutId) {
        clearTimeout(timeoutId);
      }
    }
  }
}

/**
 * Fetches a binary asset (such as a protected concept PNG) using existing Bearer/cookie auth.
 */
export async function apiFetchBlob(endpoint, { headers = {}, requiresAuth = true } = {}) {
  const finalHeaders = {
    ...headers
  };

  if (requiresAuth) {
    const token = getStoredToken();
    if (token) {
      finalHeaders['Authorization'] = `Bearer ${token}`;
    }
  }

  const url = buildApiUrl(endpoint);

  try {
    const response = await fetch(url, {
      method: 'GET',
      headers: finalHeaders,
      credentials: 'include'
    });

    if (!response.ok) {
      const isJson = response.headers.get('content-type')?.includes('application/json');
      const errData = isJson ? await response.json().catch(() => null) : null;
      const errorMsg = errData?.detail || errData?.message || `Asset request failed with status ${response.status}`;
      return { blob: null, error: errorMsg, status: response.status };
    }

    const blob = await response.blob();
    return { blob, error: null, status: response.status };
  } catch (error) {
    return {
      blob: null,
      error: error.message || 'Network connection failed while loading asset.',
      status: 0
    };
  }
}

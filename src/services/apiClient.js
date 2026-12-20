/**
 * ASTERIA API Client
 * Clean HTTP abstraction layer prepared for FastAPI backend integration.
 * Adheres to strict frontend security practices.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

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
export async function apiRequest(endpoint, { method = 'GET', body, headers = {}, requiresAuth = false } = {}) {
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

  const url = `${API_BASE_URL}${endpoint.startsWith('/') ? endpoint : `/${endpoint}`}`;

  try {
    const response = await fetch(url, {
      method,
      headers: finalHeaders,
      credentials: 'include',
      body: body ? JSON.stringify(body) : undefined
    });

    const isJson = response.headers.get('content-type')?.includes('application/json');
    const data = isJson ? await response.json() : await response.text();

    if (!response.ok) {
      const errorMsg = (isJson && data?.detail) || data?.message || `Request failed with status ${response.status}`;
      return { data: null, error: errorMsg, status: response.status };
    }

    return { data, error: null, status: response.status };
  } catch (error) {
    return {
      data: null,
      error: error.message || 'Network connection failed. Unable to reach server.',
      status: 0
    };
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

  const url = `${API_BASE_URL}${endpoint.startsWith('/') ? endpoint : `/${endpoint}`}`;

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

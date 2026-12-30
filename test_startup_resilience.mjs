import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'vite';

function setupStorage(initialToken = 'valid-jwt-token') {
  const store = new Map();
  if (initialToken) store.set('asteria_token', initialToken);
  globalThis.localStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k)
  };
  globalThis.sessionStorage = {
    getItem: () => null,
    setItem: () => {},
    removeItem: () => {}
  };
}

test('apiClient handles transient 503 GET retries, timeouts, and never masks HTTP 500 or clears JWT on 503', async () => {
  const vite = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });

  try {
    const { apiRequest, classifyApiFailure, getStoredToken } = await vite.ssrLoadModule('/src/services/apiClient.js');
    const { getCurrentUser } = await vite.ssrLoadModule('/src/services/authService.js');

    assert.equal(classifyApiFailure(503, 'BACKEND_UNREACHABLE'), 'unreachable');
    assert.equal(classifyApiFailure(504, 'BACKEND_TIMEOUT'), 'timeout');
    assert.equal(classifyApiFailure(500), 'server_error');
    assert.equal(classifyApiFailure(401), 'auth_error');

    // 1. Transient 503 on GET succeeds cleanly after retry
    setupStorage('jwt-keep-me');
    let getAttempts = 0;
    globalThis.fetch = async () => {
      getAttempts += 1;
      const headers = { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) };
      if (getAttempts === 1) {
        return {
          ok: false,
          status: 503,
          headers,
          json: async () => ({ detail: 'ASTERIA backend is unreachable', code: 'BACKEND_UNREACHABLE' })
        };
      }
      return {
        ok: true,
        status: 200,
        headers,
        json: async () => ({ id: 'u1', email: 'user@asteria.test' })
      };
    };

    const user = await getCurrentUser();
    assert.equal(user.id, 'u1');
    assert.equal(getAttempts, 2);
    assert.equal(getStoredToken(), 'jwt-keep-me');

    // 2. Persistent 503 preserves stored JWT instead of silently wiping login credentials
    setupStorage('jwt-keep-me-on-503');
    let attempts503 = 0;
    globalThis.fetch = async () => {
      attempts503 += 1;
      const headers = { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) };
      return {
        ok: false,
        status: 503,
        headers,
        json: async () => ({ detail: 'ASTERIA backend is unreachable', code: 'BACKEND_UNREACHABLE' })
      };
    };
    await assert.rejects(() => getCurrentUser(), (err) => err.errorKind === 'unreachable' && err.status === 503);
    assert.equal(attempts503, 3); // 1 initial + 2 bounded retries max (no infinite loop)
    assert.equal(getStoredToken(), 'jwt-keep-me-on-503');

    // 3. Explicit 401 DOES clear invalid stored JWT cleanly
    globalThis.fetch = async () => ({
      ok: false,
      status: 401,
      headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
      json: async () => ({ detail: 'Session expired' })
    });
    const unauthUser = await getCurrentUser();
    assert.equal(unauthUser, null);
    assert.equal(getStoredToken(), null);

    // 4. POST never retries duplicate mutations and preserves real server HTTP 500 error message
    let postCalls = 0;
    globalThis.fetch = async () => {
      postCalls += 1;
      return {
        ok: false,
        status: 500,
        headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
        json: async () => ({ detail: 'Real backend exception detail' })
      };
    };
    const postRes = await apiRequest('/api/v1/ai/chat', { method: 'POST', body: { message: 'hi' } });
    assert.equal(postCalls, 1);
    assert.equal(postRes.status, 500);
    assert.equal(postRes.errorKind, 'server_error');
    assert.equal(postRes.error, 'Real backend exception detail');

    // 5. Timeout maps to status 504 + errorKind 'timeout' cleanly without retrying AbortError
    globalThis.fetch = async () => {
      const e = new Error('aborted');
      e.name = 'AbortError';
      throw e;
    };
    const timeoutRes = await apiRequest('/api/v1/characters', { timeoutMs: 20 });
    assert.equal(timeoutRes.status, 504);
    assert.equal(timeoutRes.errorKind, 'timeout');
  } finally {
    await vite.close();
  }
});

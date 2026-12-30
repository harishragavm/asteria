/**
 * ASTERIA — Phase 5.0.3 Step 2: Frontend Two-Character Memory Integration Tests
 * Verifies:
 * 1. studioService memory helpers route Two-Character scopes to /api/v1/identity/memory...
 *    and saved companion scopes to /api/v1/companions/{id}/memory...
 * 2. CompanionConversationView enables Remembered Notes in Two-Character Mode cleanly while
 *    keeping unconfigured Default Mode disabled.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { createServer } from 'vite';

test('Two-Character frontend memory routing and Remembered Notes drawer exposure', async () => {
  const vite = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });

  const calls = [];
  globalThis.localStorage = {
    getItem: (k) => (k === 'asteria_token' ? 'tok-503-step2' : null),
    setItem: () => {},
    removeItem: () => {}
  };
  globalThis.sessionStorage = {
    getItem: () => null,
    setItem: () => {},
    removeItem: () => {}
  };
  globalThis.fetch = async (url, opts = {}) => {
    calls.push({ url, method: opts.method || 'GET', body: opts.body || null });
    const headers = { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) };
    return {
      ok: true,
      status: 200,
      headers,
      json: async () => ({
        success: true,
        configured: true,
        memory_owner_id: '__two_character__:female_friend',
        messages: [],
        facts: ['User likes dosa'],
        fact: { id: 4, fact_text: 'User likes pongal' },
        fact_items: [{ id: 4, fact_key: 'pref:dosa', fact_text: 'User likes dosa', tier: 'long_term', category: 'preference' }]
      })
    };
  };

  try {
    const studio = await vite.ssrLoadModule('/src/services/studioService.js');
    const { default: CompanionConversationView } = await vite.ssrLoadModule(
      '/src/components/studio/CompanionConversationView.jsx'
    );
    const { resolveTwoCharacterIdentity } = await vite.ssrLoadModule('/src/utils/twoCharacterIdentity.js');

    await studio.fetchCompanionMemory('__two_character__:female_friend');
    await studio.updateCompanionMemoryFact('__two_character__:female_friend', 4, 'User likes pongal');
    await studio.deleteCompanionMemoryFact('__two_character__:female_friend', 4);
    await studio.clearCompanionMemory('__two_character__:female_friend');
    await studio.fetchCompanionMemory('char_saved_1');

    assert.equal(calls[0].url.endsWith('/api/v1/identity/memory'), true);
    assert.equal(calls[0].method, 'GET');
    assert.equal(calls[1].url.endsWith('/api/v1/identity/memory/facts/4'), true);
    assert.equal(calls[1].method, 'PATCH');
    assert.equal(calls[2].url.endsWith('/api/v1/identity/memory/facts/4'), true);
    assert.equal(calls[2].method, 'DELETE');
    assert.equal(calls[3].url.endsWith('/api/v1/identity/memory'), true);
    assert.equal(calls[3].method, 'DELETE');
    assert.equal(calls[4].url.endsWith('/api/v1/companions/char_saved_1/memory'), true);

    const twoCharHtml = renderToString(
      React.createElement(CompanionConversationView, {
        character: null,
        identityState: resolveTwoCharacterIdentity('male'),
        conversationMode: 'two_character',
        conversationId: 'conv_mem_ui',
        messages: [],
        memoryFacts: ['User likes filter coffee'],
        viewMode: 'voice'
      })
    );
    assert.match(twoCharHtml, /Open Remembered Notes drawer \(1 notes\)/);

    const defaultHtml = renderToString(
      React.createElement(CompanionConversationView, {
        character: null,
        identityState: resolveTwoCharacterIdentity(null),
        conversationMode: 'default',
        conversationId: 'conv_def_ui',
        messages: [],
        viewMode: 'voice'
      })
    );
    assert.doesNotMatch(defaultHtml, /Open Remembered Notes drawer/);
  } finally {
    await vite.close();
  }
});

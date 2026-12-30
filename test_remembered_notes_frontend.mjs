import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { createServer } from 'vite';

import {
  MAX_FACT_EDIT_CHARS,
  createMemorySyncManager,
  formatExpiryBadge,
  formatMemoryCategory,
  formatMemoryErrorMessage,
  partitionMemoryFactItems,
  validateFactEditInput
} from './src/utils/companionMemory.js';

const ROOT_DIR = process.cwd();

function setupBrowserGlobals(fetchImpl) {
  const storage = new Map([['asteria_token', 'test-jwt-token']]);
  globalThis.localStorage = {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k)
  };
  globalThis.sessionStorage = {
    getItem: () => null,
    setItem: () => {},
    removeItem: () => {}
  };
  globalThis.fetch = fetchImpl;
}

test('companionMemory utilities: partition, expiry, categories, and edit validation', () => {
  const nowMs = 1_700_000_000_000;
  const nowSec = nowMs / 1000;

  const { longTerm, shortTerm, totalCount } = partitionMemoryFactItems(
    [
      {
        id: 1,
        fact_key: 'preferred_name',
        fact_text: 'User prefers to be called Harish',
        tier: 'long_term',
        category: 'identity',
        source: 'extracted',
        expires_at: null
      },
      {
        id: 2,
        fact_key: 'temp:assignment',
        fact_text: 'Current task: Assignment submit pannanum',
        tier: 'short_term',
        category: 'study_work',
        source: 'extracted',
        expires_at: nowSec + 48 * 3600
      },
      {
        id: 3,
        fact_key: 'temp:expired',
        fact_text: 'Expired tired state',
        tier: 'short_term',
        category: 'temporary_context',
        source: 'extracted',
        expires_at: nowSec - 10
      }
    ],
    [],
    nowMs
  );

  assert.equal(totalCount, 2);
  assert.equal(longTerm.length, 1);
  assert.equal(shortTerm.length, 1);
  assert.equal(formatMemoryCategory('identity'), 'Identity');
  assert.equal(formatMemoryCategory('study_work'), 'Study & Work');
  assert.equal(formatExpiryBadge(nowSec + 48 * 3600, nowMs), 'Expires in 2d');
  assert.equal(formatExpiryBadge(nowSec + 5 * 3600, nowMs), 'Expires in 5h');
  assert.equal(formatExpiryBadge(nowSec + 1200, nowMs), 'Expires in 20m');
  assert.equal(formatExpiryBadge(nowSec - 1, nowMs), 'Expired');

  assert.equal(validateFactEditInput('   ').valid, false);
  assert.equal(validateFactEditInput('ok').valid, false);
  assert.equal(validateFactEditInput('a'.repeat(MAX_FACT_EDIT_CHARS + 1)).valid, false);
  assert.deepEqual(validateFactEditInput('  User enjoys   badminton  '), {
    valid: true,
    value: 'User enjoys badminton',
    error: null
  });
  assert.match(formatMemoryErrorMessage('Memory fact rejected by privacy rules'), /privacy/i);
});

test('createMemorySyncManager prevents companion-switch, clear-all, and unmount fetch races', () => {
  const sync = createMemorySyncManager();

  // Companion A starts fetch, user immediately switches to Companion B
  const tokenA = sync.beginFetch('char_a');
  const tokenB = sync.beginFetch('char_b');
  sync.invalidate('char_a');

  assert.equal(sync.isCurrent(tokenA, 'char_b'), false);
  assert.equal(sync.isCurrent(tokenB, 'char_b'), true);

  // Pending fetch starts for B, then user clicks Clear All Memory on B before fetch settles
  const pendingBeforeClear = sync.beginFetch('char_b');
  sync.invalidate('char_b');
  assert.equal(sync.isCurrent(pendingBeforeClear, 'char_b'), false);

  // Unmount invalidates all tokens
  const validToken = sync.beginFetch('char_b');
  assert.equal(sync.isCurrent(validToken, 'char_b'), true);
  sync.dispose();
  assert.equal(sync.isCurrent(validToken, 'char_b'), false);
});

test('studioService memory helpers & Vite SSR rendering (drawer, conversation, DashboardPage, PracticeSessionPage)', async () => {
  const vite = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });

  try {
    const calls = [];
    setupBrowserGlobals(async (url, opts = {}) => {
      calls.push({ url, method: opts.method || 'GET', headers: opts.headers || {}, body: opts.body });
      const headers = { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) };

      if (url.endsWith('/memory') && (!opts.method || opts.method === 'GET')) {
        return {
          ok: true,
          status: 200,
          headers,
          json: async () => ({
            success: true,
            messages: [{ role: 'user', content: 'Hi' }],
            facts: ["User's favorite sport is cricket"],
            fact_items: [
              {
                id: 11,
                fact_key: 'favorite:sport',
                fact_text: "User's favorite sport is cricket",
                tier: 'long_term',
                category: 'preference',
                source: 'extracted',
                expires_at: null,
                updated_at: 1700000000
              }
            ]
          })
        };
      }

      if (url.endsWith('/memory/facts/11') && opts.method === 'PATCH') {
        const parsed = JSON.parse(opts.body);
        if (parsed.fact_text.includes('@')) {
          return {
            ok: false,
            status: 400,
            headers,
            json: async () => ({ detail: 'Memory fact rejected by privacy/validation rules (sensitive_email).' })
          };
        }
        return {
          ok: true,
          status: 200,
          headers,
          json: async () => ({
            success: true,
            fact: { id: 11, fact_key: 'favorite:sport', fact_text: parsed.fact_text, tier: 'long_term', source: 'user_edited' },
            facts: [parsed.fact_text],
            fact_items: [{ id: 11, fact_key: 'favorite:sport', fact_text: parsed.fact_text, tier: 'long_term', source: 'user_edited' }]
          })
        };
      }

      if (url.endsWith('/memory/facts/999') && opts.method === 'DELETE') {
        return {
          ok: false,
          status: 404,
          headers,
          json: async () => ({ detail: 'Memory fact not found.' })
        };
      }

      return {
        ok: true,
        status: 200,
        headers,
        json: async () => ({ success: true, messages_deleted: 1, facts_deleted: 1 })
      };
    });

    const {
      fetchCompanionMemory,
      updateCompanionMemoryFact,
      deleteCompanionMemoryFact,
      clearCompanionMemory
    } = await vite.ssrLoadModule('/src/services/studioService.js');

    const memRes = await fetchCompanionMemory('char_1');
    assert.equal(memRes.success, true);
    assert.equal(memRes.factItems.length, 1);
    assert.equal(memRes.factItems[0].id, 11);
    assert.equal(calls[0].headers.Authorization, 'Bearer test-jwt-token');

    const badPatch = await updateCompanionMemoryFact('char_1', 11, 'user@secret.com');
    assert.equal(badPatch.success, false);
    assert.equal(badPatch.status, 400);

    const okPatch = await updateCompanionMemoryFact('char_1', 11, "User's favorite sport is badminton");
    assert.equal(okPatch.success, true);
    assert.equal(okPatch.fact.source, 'user_edited');

    const missingDel = await deleteCompanionMemoryFact('char_1', 999);
    assert.equal(missingDel.success, false);
    assert.equal(missingDel.status, 404);

    const clearRes = await clearCompanionMemory('char_1');
    assert.equal(clearRes.success, true);

    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { MemoryRouter } = await import('react-router-dom');

    const { AuthProvider } = await vite.ssrLoadModule('/src/context/AuthContext.jsx');
    const { default: RememberedNotesDrawer } = await vite.ssrLoadModule('/src/components/studio/RememberedNotesDrawer.jsx');
    const { default: CompanionConversationView } = await vite.ssrLoadModule('/src/components/studio/CompanionConversationView.jsx');
    const { default: DashboardPage } = await vite.ssrLoadModule('/src/pages/DashboardPage.jsx');
    const { default: PracticeSessionPage } = await vite.ssrLoadModule('/src/pages/PracticeSessionPage.jsx');

    const nowSec = Math.floor(Date.now() / 1000);
    const drawerWithItemsHtml = renderToStaticMarkup(
      React.createElement(RememberedNotesDrawer, {
        isOpen: true,
        onClose: () => {},
        characterName: 'Arjun',
        factItems: [
          {
            id: 1,
            fact_key: 'favorite:sport',
            fact_text: "User's favorite sport is badminton",
            tier: 'long_term',
            category: 'preference',
            source: 'user_edited',
            expires_at: null
          },
          {
            id: 2,
            fact_key: 'temp:assignment',
            fact_text: 'Current task: Assignment submit pannanum',
            tier: 'short_term',
            category: 'study_work',
            source: 'extracted',
            expires_at: nowSec + 3 * 86400
          }
        ],
        messagesCount: 2,
        onUpdateFact: async () => ({ success: true }),
        onDeleteFact: async () => ({ success: true }),
        onClearAllMemory: async () => ({ success: true })
      })
    );

    assert.match(drawerWithItemsHtml, /Remembered Notes/);
    assert.match(drawerWithItemsHtml, /Long-Term Memories/);
    assert.match(drawerWithItemsHtml, /Active Temporary Context/);
    assert.match(drawerWithItemsHtml, /User&#x27;s favorite sport is badminton|User's favorite sport is badminton/);
    assert.match(drawerWithItemsHtml, /Edited/);
    assert.match(drawerWithItemsHtml, /Expires in 3d/);
    assert.match(drawerWithItemsHtml, /Clear All Memories/);
    assert.match(drawerWithItemsHtml, /aria-label="Edit note:/);
    assert.match(drawerWithItemsHtml, /aria-label="Delete note:/);

    const drawerEmptyHtml = renderToStaticMarkup(
      React.createElement(RememberedNotesDrawer, {
        isOpen: true,
        onClose: () => {},
        characterName: 'Arjun',
        factItems: [],
        messagesCount: 0,
        memoryError: 'Network error preview'
      })
    );
    assert.match(drawerEmptyHtml, /No remembered notes yet/);
    assert.match(drawerEmptyHtml, /role="alert"/);

    const convoMsgHtml = renderToStaticMarkup(
      React.createElement(CompanionConversationView, {
        character: { id: 'c1', name: 'Arjun', language: 'Thanglish', character_type: '2d', image_url: '/companions/male_friend.png' },
        conversationId: 'conv_1',
        viewMode: 'message',
        memoryFacts: ['User likes cricket'],
        memoryFactItems: [
          { id: 1, fact_key: 'pref:cricket', fact_text: 'User likes cricket', tier: 'long_term', category: 'preference', source: 'extracted' }
        ]
      })
    );
    assert.match(convoMsgHtml, /Remembered .*Notes \(1\)/);
    assert.match(convoMsgHtml, /memory-notes-trigger-label-full/);

    const dashHtml = renderToStaticMarkup(
      React.createElement(
        AuthProvider,
        null,
        React.createElement(MemoryRouter, null, React.createElement(DashboardPage))
      )
    );
    const practiceHtml = renderToStaticMarkup(
      React.createElement(
        AuthProvider,
        null,
        React.createElement(MemoryRouter, null, React.createElement(PracticeSessionPage))
      )
    );
    assert.ok(dashHtml.length > 200);
    assert.ok(practiceHtml.length > 200);

    // Ensure PracticeSessionPage fetch effect does not depend on activeConversationId
    const practiceSrc = await fs.readFile(path.join(ROOT_DIR, 'src/pages/PracticeSessionPage.jsx'), 'utf8');
    assert.doesNotMatch(practiceSrc, /hydrateCompanionMemory[\s\S]{0,200}activeConversationId\]/);
  } finally {
    await vite.close();
  }
});

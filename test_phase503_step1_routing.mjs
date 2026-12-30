/**
 * ASTERIA — Phase 5.0.3 Step 1: Two-Character Default Routing & Speaker Isolation Tests
 * Covers all 6 frontend scenarios:
 * 1. Configured male user + existing saved companions -> default Dashboard launch selects female AI companion.
 * 2. Configured female user + existing saved companions -> default Dashboard launch selects male AI companion.
 * 3. Configured Two-Character Mode + no explicit URL character/session -> Practice Session opens Two-Character Mode.
 * 4. Explicit saved-companion selection still opens that companion.
 * 5. Saved-companion mode does not display the Two-Character user avatar beside it.
 * 6. Unconfigured users retain existing default companion behavior.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { createServer } from 'vite';

let viteServer;
let identityMod;
let CompanionConversationView;
let sendCompanionMessage;

const SAVED_MALE = {
  id: 'char_saved_male_1',
  template_id: 'male_friend',
  name: 'Arjun',
  character_type: '2d',
  companion_category: 'male',
  language: 'English',
  personality: 'Casual buddy',
  image_url: '/companions/male_friend.png'
};

const SAVED_CAT = {
  id: 'char_saved_cat_2',
  template_id: 'cat_friend',
  name: 'Milo',
  character_type: '2d',
  companion_category: 'cat',
  language: 'English',
  personality: 'Witty dry-humor cat',
  image_url: '/companions/cat_friend.png'
};

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  identityMod = await viteServer.ssrLoadModule('/src/utils/twoCharacterIdentity.js');
  ({ default: CompanionConversationView } = await viteServer.ssrLoadModule(
    '/src/components/studio/CompanionConversationView.jsx'
  ));
  ({ sendCompanionMessage } = await viteServer.ssrLoadModule('/src/services/studioService.js'));
});

after(async () => {
  if (viteServer) {
    await viteServer.close();
  }
});

function mountComponent(Component, initialProps) {
  const internals = React.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED;
  const dispatcherTarget = internals.ReactCurrentDispatcher;

  let hookIndex = 0;
  const states = [];
  const refs = [];
  const memos = [];
  const effects = [];
  let currentProps = initialProps;
  let tree = null;
  let mounted = true;

  const areDepsEqual = (a, b) => {
    if (!a || !b || a.length !== b.length) return false;
    return a.every((v, idx) => Object.is(v, b[idx]));
  };

  const dispatcher = {
    useContext(ctx) {
      return ctx?._currentValue ?? null;
    },
    useState(initial) {
      const idx = hookIndex++;
      if (!(idx in states)) {
        states[idx] = typeof initial === 'function' ? initial() : initial;
      }
      const setState = (next) => {
        if (!mounted) return;
        const resolved = typeof next === 'function' ? next(states[idx]) : next;
        if (!Object.is(resolved, states[idx])) {
          states[idx] = resolved;
          render();
        }
      };
      return [states[idx], setState];
    },
    useRef(initial) {
      const idx = hookIndex++;
      if (!(idx in refs)) refs[idx] = { current: initial };
      return refs[idx];
    },
    useCallback(fn, deps) {
      const idx = hookIndex++;
      const prev = memos[idx];
      if (!prev || !deps || !areDepsEqual(prev.deps, deps)) {
        memos[idx] = { value: fn, deps };
      }
      return memos[idx].value;
    },
    useMemo(factory, deps) {
      const idx = hookIndex++;
      const prev = memos[idx];
      if (!prev || !deps || !areDepsEqual(prev.deps, deps)) {
        memos[idx] = { value: factory(), deps };
      }
      return memos[idx].value;
    },
    useEffect(create, deps) {
      const idx = hookIndex++;
      const prev = effects[idx];
      const shouldRun = !prev || !deps || !areDepsEqual(prev.deps, deps);
      effects[idx] = { deps, create, cleanup: prev?.cleanup, shouldRun };
    }
  };

  function flushEffects() {
    for (let i = 0; i < effects.length; i += 1) {
      const item = effects[i];
      if (item && item.shouldRun) {
        item.shouldRun = false;
        if (typeof item.cleanup === 'function') item.cleanup();
        item.cleanup = item.create();
      }
    }
  }

  function render(nextProps = currentProps) {
    if (!mounted) return tree;
    currentProps = nextProps;
    const prevDispatcher = dispatcherTarget.current;
    hookIndex = 0;
    dispatcherTarget.current = dispatcher;
    try {
      tree = Component(currentProps);
    } finally {
      dispatcherTarget.current = prevDispatcher;
    }
    flushEffects();
    return tree;
  }

  function unmount() {
    mounted = false;
    for (const item of effects) {
      if (typeof item?.cleanup === 'function') item.cleanup();
    }
  }

  render(initialProps);
  return { get tree() { return tree; }, rerender: render, unmount };
}

function findElements(node, predicate, acc = []) {
  if (!node || typeof node !== 'object') return acc;
  if (Array.isArray(node)) {
    for (const item of node) findElements(item, predicate, acc);
    return acc;
  }
  if (predicate(node)) acc.push(node);
  if (node.props?.children) findElements(node.props.children, predicate, acc);
  return acc;
}

test('1. Configured male user + existing saved companions -> default Dashboard launch selects Female Friend AI companion', async () => {
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  const savedChars = [SAVED_MALE, SAVED_CAT];

  const defaultTarget = identityMod.resolveDefaultConversationTarget(identity, savedChars);
  assert.equal(defaultTarget.mode, 'two_character');
  assert.equal(defaultTarget.character, null);
  assert.equal(defaultTarget.aiCompanion.template_id, 'female_friend');

  // Even if an auto-populated companion object is passed under conversationMode="two_character", Female Friend wins
  const role = identityMod.resolveAiSpeakerRole(identity, SAVED_MALE, { conversationMode: 'two_character' });
  assert.equal(role.source, 'two_character_pair');
  assert.equal(role.character.template_id, 'female_friend');
  assert.equal(role.voiceProfile.voice_id, 'asteria_female_friend');

  const capturedPayloads = [];
  const view = mountComponent(CompanionConversationView, {
    character: null,
    identityState: identity,
    conversationMode: defaultTarget.mode,
    conversationId: 'conv_step1_m',
    messages: [],
    onMessagesChange: () => {},
    viewMode: 'message',
    chatRequester: async (req) => {
      capturedPayloads.push(req);
      return { success: true, cancelled: false, data: { reply: 'Hi!', language: 'English' } };
    }
  });

  const input = findElements(view.tree, (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input')[0];
  input.props.onChange({ target: { value: 'Hello' } });
  const form = findElements(view.tree, (e) => e.type === 'form' && e.props?.className === 'studio-chat-input-bar')[0];
  await form.props.onSubmit({ preventDefault() {} });

  assert.equal(capturedPayloads.length, 1);
  assert.equal(capturedPayloads[0].character, null);
  assert.equal(capturedPayloads[0].conversationMode, 'two_character');
  view.unmount();
});

test('2. Configured female user + existing saved companions -> default Dashboard launch selects Male Friend AI companion', () => {
  const identity = identityMod.resolveTwoCharacterIdentity('female');
  const savedChars = [SAVED_CAT, SAVED_MALE];

  const defaultTarget = identityMod.resolveDefaultConversationTarget(identity, savedChars);
  assert.equal(defaultTarget.mode, 'two_character');
  assert.equal(defaultTarget.character, null);
  assert.equal(defaultTarget.aiCompanion.template_id, 'male_friend');

  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: defaultTarget.character,
      identityState: identity,
      conversationMode: defaultTarget.mode,
      conversationId: 'conv_step1_f',
      messages: [],
      viewMode: 'voice'
    })
  );
  assert.match(html, /data-two-character="true"/);
  assert.match(html, /You • Female/);
  assert.match(html, /Male Friend/);
  assert.match(html, /\/companions\/female_friend\.png/);
  assert.match(html, /\/companions\/male_friend\.png/);
});

test('3. Configured Two-Character Mode + no explicit URL character/session -> Practice Session opens Two-Character Mode', () => {
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  const savedChars = [SAVED_MALE, SAVED_CAT];

  const target = identityMod.resolvePracticeInitialTarget({
    characters: savedChars,
    requestedId: null,
    identityState: identity,
    navState: null
  });
  assert.equal(target.selectedChar, null);
  assert.equal(target.conversationMode, 'two_character');

  // Verify PracticeSessionPage replaces "ASTERIA (Default Companion)" label cleanly when configured
  const practiceSrc = fs.readFileSync(path.resolve('src/pages/PracticeSessionPage.jsx'), 'utf-8');
  assert.match(practiceSrc, /Two-Character Mode — \$\{identityState\.aiCompanion\.label\} \(AI Speaker\)/);
});

test('4 & 5. Explicit saved-companion selection opens that companion AND hides Two-Character user avatar', () => {
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  const savedChars = [SAVED_MALE, SAVED_CAT];

  const practiceExplicit = identityMod.resolvePracticeInitialTarget({
    characters: savedChars,
    requestedId: SAVED_CAT.id,
    identityState: identity,
    navState: null
  });
  assert.equal(practiceExplicit.selectedChar?.id, SAVED_CAT.id);
  assert.equal(practiceExplicit.conversationMode, 'saved_companion');

  // Saved companion renders alone without placing Male Avatar next to Milo
  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: SAVED_CAT,
      identityState: identity,
      conversationMode: 'saved_companion',
      conversationId: 'conv_step1_cat',
      messages: [],
      viewMode: 'voice'
    })
  );
  assert.match(html, /Milo/);
  assert.match(html, /\/companions\/cat_friend\.png/);
  assert.match(html, /data-two-character="false"/);
  assert.doesNotMatch(html, /data-role="user_avatar"/);
  assert.doesNotMatch(html, /You • Male/);
});

test('6. Unconfigured users retain existing default companion behavior & studioService payload respects conversationMode', async () => {
  const unconfigured = identityMod.resolveTwoCharacterIdentity(null);
  const savedChars = [SAVED_MALE, SAVED_CAT];

  const dashDefaultWithSaved = identityMod.resolveDefaultConversationTarget(unconfigured, savedChars);
  assert.equal(dashDefaultWithSaved.mode, 'saved_companion');
  assert.equal(dashDefaultWithSaved.character?.id, SAVED_MALE.id);

  const dashDefaultEmpty = identityMod.resolveDefaultConversationTarget(unconfigured, []);
  assert.equal(dashDefaultEmpty.mode, 'default');
  assert.equal(dashDefaultEmpty.character, null);

  const practiceUnconfigured = identityMod.resolvePracticeInitialTarget({
    characters: savedChars,
    requestedId: null,
    identityState: unconfigured,
    navState: null
  });
  assert.equal(practiceUnconfigured.selectedChar?.id, SAVED_MALE.id);
  assert.equal(practiceUnconfigured.conversationMode, 'saved_companion');

  const fetchCalls = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    fetchCalls.push({ url, body: JSON.parse(init.body) });
    return {
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: async () => JSON.stringify({ success: true, reply: 'Ok!' })
    };
  };

  try {
    await sendCompanionMessage({
      message: 'Hi',
      character: SAVED_MALE,
      conversationMode: 'two_character'
    });
    assert.equal(fetchCalls[0].body.conversation_mode, 'two_character');
    assert.equal(fetchCalls[0].body.character_id, undefined);

    await sendCompanionMessage({
      message: 'Hi Milo',
      character: SAVED_CAT,
      conversationMode: 'saved_companion'
    });
    assert.equal(fetchCalls[1].body.conversation_mode, 'saved_companion');
    assert.equal(fetchCalls[1].body.character_id, SAVED_CAT.id);
  } finally {
    globalThis.fetch = origFetch;
  }
});

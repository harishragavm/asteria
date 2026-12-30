/**
 * ASTERIA — Phase 5.1: Cinematic Two-Character Experience Tests
 * Verifies:
 * 1. Five visually distinct scenarios & per-user scenario persistence.
 * 2. Both male -> Female Friend and female -> Male Friend roles render cleanly in Cinematic Mode
 *    with strict user-avatar non-speaker isolation.
 * 3. Five-card ScenarioSelectorOverlay switches environments cleanly without resetting
 *    conversation history, memory trigger, or AI speaker identity.
 * 4. Floating dialogue bubbles render real user/AI turns only (no fabricated example bubbles),
 *    and the text composer / Text Mode toggle work cleanly in Cinematic Mode.
 * 5. Saved Companion Mode remains isolated and unchanged even if cinematicExperience is passed.
 * 6. CSS prefers-reduced-motion disables ambient animations cleanly.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { createServer } from 'vite';

let viteServer;
let scenarioMod;
let identityMod;
let CompanionConversationView;
let CinematicScenarioStage;
let ScenarioSelectorOverlay;
let CharacterViewer2D;

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  scenarioMod = await viteServer.ssrLoadModule('/src/utils/cinematicScenarios.js');
  identityMod = await viteServer.ssrLoadModule('/src/utils/twoCharacterIdentity.js');
  ({ default: CompanionConversationView } = await viteServer.ssrLoadModule(
    '/src/components/studio/CompanionConversationView.jsx'
  ));
  ({ default: CinematicScenarioStage } = await viteServer.ssrLoadModule(
    '/src/components/studio/CinematicScenarioStage.jsx'
  ));
  ({ default: ScenarioSelectorOverlay } = await viteServer.ssrLoadModule(
    '/src/components/studio/ScenarioSelectorOverlay.jsx'
  ));
  ({ default: CharacterViewer2D } = await viteServer.ssrLoadModule(
    '/src/components/studio/CharacterViewer2D.jsx'
  ));
});

after(async () => {
  if (viteServer) {
    await viteServer.close();
  }
});

function createMockStorage(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v))
  };
}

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

  const areDepsEqual = (a, b) => !(!a || !b || a.length !== b.length) && a.every((v, i) => Object.is(v, b[i]));

  const dispatcher = {
    useContext: (ctx) => ctx?._currentValue ?? null,
    useState(initial) {
      const idx = hookIndex++;
      if (!(idx in states)) states[idx] = typeof initial === 'function' ? initial() : initial;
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
      if (!prev || !deps || !areDepsEqual(prev.deps, deps)) memos[idx] = { value: fn, deps };
      return memos[idx].value;
    },
    useMemo(factory, deps) {
      const idx = hookIndex++;
      const prev = memos[idx];
      if (!prev || !deps || !areDepsEqual(prev.deps, deps)) memos[idx] = { value: factory(), deps };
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
    for (const item of effects) {
      if (item?.shouldRun) {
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

test('1. Five distinct scenarios catalog, unique compositions, and per-user cache isolation', () => {
  assert.equal(scenarioMod.CINEMATIC_SCENARIOS.length, 5);
  const ids = scenarioMod.CINEMATIC_SCENARIOS.map((s) => s.id);
  assert.deepEqual(ids, [
    'sunset_park_bench',
    'college_campus',
    'cozy_study_room',
    'peaceful_beach',
    'night_rooftop'
  ]);
  const compositions = new Set(scenarioMod.CINEMATIC_SCENARIOS.map((s) => s.composition));
  assert.equal(compositions.size, 5);

  const storage = createMockStorage();
  scenarioMod.writeCachedScenarioPreference('usr_1', 'night_rooftop', storage);
  scenarioMod.writeCachedScenarioPreference('usr_2', 'peaceful_beach', storage);
  assert.equal(scenarioMod.readCachedScenarioPreference('usr_1', storage), 'night_rooftop');
  assert.equal(scenarioMod.readCachedScenarioPreference('usr_2', storage), 'peaceful_beach');
  assert.equal(scenarioMod.readCachedScenarioPreference('usr_3', storage), 'sunset_park_bench');
  assert.equal(scenarioMod.normalizeScenarioId('invalid_scene'), 'sunset_park_bench');
});

test('2. Cinematic SSR renders all 5 scenarios cleanly for Male and Female selections without fake bubbles', () => {
  const maleId = identityMod.resolveTwoCharacterIdentity('male');
  const femaleId = identityMod.resolveTwoCharacterIdentity('female');

  for (const sc of scenarioMod.CINEMATIC_SCENARIOS) {
    const html = renderToString(
      React.createElement(CompanionConversationView, {
        character: null,
        identityState: sc.id === 'college_campus' ? femaleId : maleId,
        conversationMode: 'two_character',
        cinematicExperience: true,
        scenarioId: sc.id,
        conversationId: `conv_${sc.id}`,
        messages: [],
        memoryFacts: ['User likes anime'],
        viewMode: 'voice'
      })
    );

    assert.match(html, /data-cinematic-mode="true"/);
    assert.match(html, new RegExp(`data-scenario-id="${sc.id}"`));
    assert.match(html, /data-role="user_avatar" data-ai-speaker="false"/);
    assert.match(html, /data-role="ai_companion" data-ai-speaker="true"/);
    assert.match(html, /Toggle text input mode/);
    assert.match(html, /Conversation message input/);
    assert.match(html, /Start voice recording/);
    assert.doesNotMatch(html, /Auto Voice|Replay last companion reply/);
    assert.match(html, /Open Remembered Notes drawer \(1 notes\)/);
    // Empty conversation never fabricates fake chat bubbles
    assert.doesNotMatch(html, /cinema-bubble--user/);
    assert.doesNotMatch(html, /cinema-bubble--ai/);
    if (sc.id === 'cozy_study_room') {
      assert.match(html, /cinema-study-desk-fg/);
    }
  }
});

test('3. Switching scenarios updates environment without resetting conversation history or AI speaker identity', async () => {
  const mockStorage = createMockStorage();
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  let messages = [
    { id: 'u1', role: 'user', content: 'Are you ready for exams?' },
    { id: 'a1', role: 'assistant', content: 'Studying together makes it easier!', language: 'English' }
  ];
  const scenarioChanges = [];

  const view = mountComponent(CompanionConversationView, {
    character: null,
    identityState: identity,
    conversationMode: 'two_character',
    cinematicExperience: true,
    conversationId: 'conv_switch_scene',
    messages,
    onMessagesChange: (next) => { messages = next; },
    onScenarioChange: (sc) => scenarioChanges.push(sc),
    userId: 'usr_scene_switch',
    storageApi: mockStorage
  });

  // Open scenario selector popover
  const openScBtn = findElements(view.tree, (e) => e.type === 'button' && /Choose scenario/i.test(String(e.props?.['aria-label'] || '')))[0];
  assert.ok(openScBtn);
  openScBtn.props.onClick();

  const overlay = findElements(view.tree, (e) => e.type === ScenarioSelectorOverlay)[0];
  assert.equal(overlay.props.isOpen, true);
  overlay.props.onSelectScenario('night_rooftop');

  assert.deepEqual(scenarioChanges, ['night_rooftop']);
  const stageAfter = findElements(view.tree, (e) => e.type === CinematicScenarioStage)[0];
  assert.equal(stageAfter.props.scenarioId, 'night_rooftop');
  assert.equal(stageAfter.props.lastUserTurn.content, 'Are you ready for exams?');
  assert.equal(stageAfter.props.lastAssistantTurn.content, 'Studying together makes it easier!');
  assert.equal(stageAfter.props.aiCompanion.template_id, 'female_friend');
  assert.equal(stageAfter.props.userAvatar.is_ai_speaker, false);
  view.unmount();
});

test('4. Text composer is immediately usable, toggles cleanly, and renders floating dialogue bubbles', async () => {
  const mockStorage = createMockStorage();
  const identity = identityMod.resolveTwoCharacterIdentity('female');
  let messages = [];

  const baseProps = {
    character: null,
    identityState: identity,
    conversationMode: 'two_character',
    cinematicExperience: true,
    conversationId: 'conv_cinema_text',
    messages,
    onMessagesChange: (next) => {
      messages = next;
      view.rerender({ ...baseProps, messages });
    },
    userId: 'usr_cinema_text',
    chatRequester: async () => ({
      success: true,
      cancelled: false,
      data: { reply: 'Let us walk around the campus!', language: 'English', expression: 'happy' }
    }),
    storageApi: mockStorage
  };

  const view = mountComponent(CompanionConversationView, baseProps);

  // Text composer starts open in text-first mode; Toggle can hide and re-show it
  assert.ok(findElements(view.tree, (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input')[0]);
  findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Toggle text input mode')[0].props.onClick();
  assert.equal(findElements(view.tree, (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input').length, 0);
  findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Toggle text input mode')[0].props.onClick();

  const input = findElements(view.tree, (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input')[0];
  input.props.onChange({ target: { value: 'Free this evening?' } });
  const form = findElements(view.tree, (e) => e.type === 'form' && e.props?.className === 'studio-chat-input-bar')[0];
  await form.props.onSubmit({ preventDefault() {} });

  // Verify floating dialogue bubbles & Male Friend AI identity
  const stage = findElements(view.tree, (e) => e.type === CinematicScenarioStage)[0];
  assert.equal(stage.props.lastUserTurn.content, 'Free this evening?');
  assert.equal(stage.props.lastAssistantTurn.content, 'Let us walk around the campus!');
  assert.equal(stage.props.aiCompanion.template_id, 'male_friend');
  assert.equal(stage.props.userAvatar.is_ai_speaker, false);
  view.unmount();
});

test('5 & 6. Saved Companion Mode stays unchanged even when cinematicExperience is true, and reduced-motion CSS holds', () => {
  const savedCat = {
    id: 'char_cat_cinema',
    template_id: 'cat_friend',
    name: 'Milo',
    character_type: '2d',
    companion_category: 'cat',
    image_url: '/companions/cat_friend.png'
  };

  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: savedCat,
      identityState: identityMod.resolveTwoCharacterIdentity('male'),
      conversationMode: 'saved_companion',
      cinematicExperience: true,
      conversationId: 'conv_saved_intact',
      messages: [],
      viewMode: 'voice'
    })
  );

  assert.doesNotMatch(html, /data-cinematic-mode="true"/);
  assert.doesNotMatch(html, /data-role="user_avatar"/);
  assert.match(html, /Milo/);
  assert.match(html, /\/companions\/cat_friend\.png/);

  const css = fs.readFileSync(path.resolve('src/styles/cinematic-stage.css'), 'utf-8');
  assert.match(css, /@media\s*\(prefers-reduced-motion:\s*reduce\)/);
  assert.match(css, /\.cinema-user-motion/);
  assert.match(css, /\.cinema-bubble/);
});

test('7. Phase 5.1.1-5.1.3 all 5 scenario pose assets resolve, exist on disk as PNGs, render in stage, and fall back safely on error', () => {
  const dedicatedScenarios = [
    'sunset_park_bench',
    'college_campus',
    'cozy_study_room',
    'peaceful_beach',
    'night_rooftop'
  ];

  for (const scenarioId of dedicatedScenarios) {
    for (const templateId of ['male_friend', 'female_friend']) {
      const resolved = scenarioMod.resolveScenarioPoseAsset(templateId, scenarioId);
      assert.equal(resolved.hasDedicatedPose, true);
      assert.equal(resolved.imageUrl, `/companions/${templateId}_${scenarioId}.png`);
      assert.equal(resolved.fallbackUrl, `/companions/${templateId}.png`);

      const diskPath = path.resolve('public', resolved.imageUrl.replace(/^\//, ''));
      assert.equal(fs.existsSync(diskPath), true, `Missing generated pose file: ${diskPath}`);
      const header = fs.readFileSync(diskPath).subarray(0, 8);
      assert.deepEqual([...header], [137, 80, 78, 71, 13, 10, 26, 10], `Not a valid PNG: ${diskPath}`);
    }
  }

  // Templates without scene-specific poses safely fall back to their canonical portraits
  const catFallback = scenarioMod.resolveScenarioPoseAsset('cat_friend', 'night_rooftop');
  assert.equal(catFallback.hasDedicatedPose, false);
  assert.equal(catFallback.imageUrl, '/companions/cat_friend.png');
  assert.equal(catFallback.fallbackUrl, '/companions/cat_friend.png');

  // Verify SSR stage output swaps pose image URLs cleanly across scenarios without changing speaker ownership
  const identityMale = identityMod.resolveTwoCharacterIdentity('male');
  const campusHtml = renderToString(
    React.createElement(CompanionConversationView, {
      character: null,
      identityState: identityMale,
      conversationMode: 'two_character',
      cinematicExperience: true,
      conversationId: 'conv_pose_campus',
      messages: [],
      viewMode: 'voice',
      userId: 'usr_pose_test',
      storageApi: {
        getItem: () => 'college_campus',
        setItem: () => {}
      }
    })
  );
  assert.match(campusHtml, /data-scenario-id="college_campus"/);
  assert.match(campusHtml, /\/companions\/male_friend_college_campus\.png/);
  assert.match(campusHtml, /\/companions\/female_friend_college_campus\.png/);
  assert.match(campusHtml, /data-role="user_avatar"[^>]*data-ai-speaker="false"/);
  assert.match(campusHtml, /data-role="ai_companion"[^>]*data-ai-speaker="true"/);

  const rooftopHtml = renderToString(
    React.createElement(CompanionConversationView, {
      character: null,
      identityState: identityMale,
      conversationMode: 'two_character',
      cinematicExperience: true,
      conversationId: 'conv_pose_rooftop',
      messages: [],
      viewMode: 'voice',
      userId: 'usr_pose_rooftop',
      storageApi: {
        getItem: () => 'night_rooftop',
        setItem: () => {}
      }
    })
  );
  assert.match(rooftopHtml, /data-scenario-id="night_rooftop"/);
  assert.match(rooftopHtml, /\/companions\/male_friend_night_rooftop\.png/);
  assert.match(rooftopHtml, /\/companions\/female_friend_night_rooftop\.png/);
  assert.match(campusHtml, /\/companions\/male_friend_college_campus\.png/);
  assert.match(campusHtml, /\/companions\/female_friend_college_campus\.png/);
  assert.match(campusHtml, /data-role="user_avatar"[^>]*data-ai-speaker="false"/);
  assert.match(campusHtml, /data-role="ai_companion"[^>]*data-ai-speaker="true"/);

  // Verify CharacterViewer2D falls back gracefully to fallback_image_url on image decode/load error
  const viewer = mountComponent(CharacterViewer2D, {
    character: {
      template_id: 'female_friend',
      name: 'Nila',
      character_type: '2d',
      image_url: '/companions/female_friend_cozy_study_room.png',
      fallback_image_url: '/companions/female_friend.png'
    },
    embedded: true,
    showMetadataBadge: false
  });
  let img = findElements(viewer.tree, (e) => e.type === 'img' && e.props?.className === 'cv2d-image')[0];
  assert.equal(img.props.src, '/companions/female_friend_cozy_study_room.png');
  img.props.onError();
  img = findElements(viewer.tree, (e) => e.type === 'img' && e.props?.className === 'cv2d-image')[0];
  assert.equal(img.props.src, '/companions/female_friend.png');
  viewer.unmount();

  // Verify CinematicScenarioStage AI and User speech-bubble mini-avatars fall back cleanly on error
  const stageView = mountComponent(CinematicScenarioStage, {
    scenarioId: 'sunset_park_bench',
    userAvatar: {
      template_id: 'male_friend',
      label: 'Male Friend',
      is_ai_speaker: false,
      image_url: '/companions/male_friend_sunset_park_bench.png',
      fallback_image_url: '/companions/male_friend.png'
    },
    aiCompanion: {
      template_id: 'female_friend',
      name: 'Nila',
      image_url: '/companions/female_friend_sunset_park_bench.png',
      fallback_image_url: '/companions/female_friend.png'
    },
    lastUserTurn: { role: 'user', content: 'Hi Nila!' },
    lastAssistantTurn: { role: 'assistant', content: 'Hey!' }
  });
  let miniAvatars = findElements(
    stageView.tree,
    (e) => e.type === 'img' && e.props?.className === 'cinema-bubble__mini-avatar'
  );
  assert.equal(miniAvatars.length, 2);
  assert.equal(miniAvatars[1].props.src, '/companions/female_friend_sunset_park_bench.png');
  miniAvatars[1].props.onError();
  miniAvatars = findElements(
    stageView.tree,
    (e) => e.type === 'img' && e.props?.className === 'cinema-bubble__mini-avatar'
  );
  assert.equal(miniAvatars[1].props.src, '/companions/female_friend.png');
  stageView.unmount();
});

test('8. Phase A.1 renders dialogue inside lower-third .cinema-subtitle-band outside actor frames and fixes flex min-height CSS', () => {
  const identityMale = identityMod.resolveTwoCharacterIdentity('male');
  const stageHtml = renderToString(
    React.createElement(CinematicScenarioStage, {
      scenarioId: 'peaceful_beach',
      userAvatar: identityMale.userAvatar,
      aiCompanion: identityMale.aiCompanion,
      aiDisplayName: 'Female Friend',
      userName: 'Harishragav',
      lastUserTurn: { role: 'user', content: 'saptiya' },
      lastAssistantTurn: {
        role: 'assistant',
        language: 'Thanglish',
        content: 'Romba nerathukku munnae saptuten! Unakku eppadi iruku?'
      }
    })
  );

  // Subtitle band renders cleanly after cinema-characters-row (never inside actor frames)
  const charsIdx = stageHtml.indexOf('class="cinema-characters-row"');
  const subtitleIdx = stageHtml.indexOf('class="cinema-subtitle-band"');
  const aiSlotIdx = stageHtml.indexOf('data-role="ai_companion"');
  const aiBubbleIdx = stageHtml.indexOf('cinema-bubble--ai');
  assert.ok(charsIdx >= 0 && aiSlotIdx > charsIdx);
  assert.ok(subtitleIdx > aiSlotIdx);
  assert.ok(aiBubbleIdx > subtitleIdx);

  const stageCss = fs.readFileSync(path.resolve('src/styles/cinematic-stage.css'), 'utf-8');
  const dashCss = fs.readFileSync(path.resolve('src/styles/dashboard.css'), 'utf-8');
  assert.match(stageCss, /\.cinema-subtitle-band\s*\{/);
  assert.match(stageCss, /\.cinema-stage\s*\{[\s\S]*flex:\s*1 1 0;[\s\S]*min-height:\s*0;/);
  assert.match(dashCss, /\.studio-main--cinematic\s*\{[\s\S]*flex:\s*1 1 0;[\s\S]*min-height:\s*0;/);
});

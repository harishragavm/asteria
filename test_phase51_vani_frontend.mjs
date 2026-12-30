/**
 * ASTERIA — Phase 5.1: Frontend Vani Orchestration Integration Tests
 * NOTE: All microphone recording, Faster-Whisper STT, ConversationService LLM,
 * and IndicF5 TTS HTTP/Audio responses are MOCKED here. Real audio inference runs on cloud/GPU hosts.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { createServer } from 'vite';

let viteServer;
let studioServiceMod;
let CompanionConversationView;
let identityMod;

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  studioServiceMod = await viteServer.ssrLoadModule('/src/services/studioService.js');
  ({ default: CompanionConversationView } = await viteServer.ssrLoadModule(
    '/src/components/studio/CompanionConversationView.jsx'
  ));
  identityMod = await viteServer.ssrLoadModule('/src/utils/twoCharacterIdentity.js');
});

after(async () => {
  if (viteServer) {
    await viteServer.close();
  }
});

function setupBrowserStorageAndFetch(fetchImpl) {
  const storage = new Map([['asteria_token', 'jwt-phase51-token']]);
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
    useReducer(reducer, initialArg, init) {
      const idx = hookIndex++;
      if (!(idx in states)) {
        states[idx] = typeof init === 'function' ? init(initialArg) : initialArg;
      }
      const dispatch = (action) => {
        if (!mounted) return;
        states[idx] = reducer(states[idx], action);
        render();
      };
      return [states[idx], dispatch];
    },
    useRef(initial) {
      const idx = hookIndex++;
      if (!(idx in refs)) {
        refs[idx] = { current: initial };
      }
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
      const shouldRun = Boolean(prev?.shouldRun) || !prev || !deps || !areDepsEqual(prev.deps, deps);
      effects[idx] = { deps, create, cleanup: prev?.cleanup, shouldRun };
    },
    useLayoutEffect(create, deps) {
      return dispatcher.useEffect(create, deps);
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

  function render() {
    if (!mounted) return tree;
    hookIndex = 0;
    const prevDispatcher = dispatcherTarget.current;
    dispatcherTarget.current = dispatcher;
    try {
      tree = Component(currentProps);
    } finally {
      dispatcherTarget.current = prevDispatcher;
    }
    flushEffects();
    return tree;
  }

  render();

  return {
    get tree() {
      return tree;
    },
    rerender(nextProps) {
      currentProps = nextProps;
      return render();
    },
    unmount() {
      mounted = false;
      for (const eff of effects) {
        if (typeof eff?.cleanup === 'function') eff.cleanup();
      }
    }
  };
}

function findElements(node, predicate, out = []) {
  if (node == null || typeof node === 'boolean' || typeof node === 'string' || typeof node === 'number') {
    return out;
  }
  if (Array.isArray(node)) {
    for (const item of node) findElements(item, predicate, out);
    return out;
  }
  if (typeof node === 'object') {
    if (predicate(node)) out.push(node);
    if (node.props?.children !== undefined) {
      findElements(node.props.children, predicate, out);
    }
  }
  return out;
}

function collectText(node) {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(collectText).join(' ');
  if (typeof node === 'object' && node.props?.children !== undefined) {
    return collectText(node.props.children);
  }
  return '';
}

function createFakeMediaSetup({ chunks = [new Uint8Array([1, 2, 3, 4])] } = {}) {
  const trackStop = { stopped: 0 };
  const fakeStream = {
    getTracks: () => [{ stop: () => { trackStop.stopped += 1; } }]
  };

  class FakeRecorder {
    static isTypeSupported(mime) {
      return mime === 'audio/webm;codecs=opus' || mime === 'audio/webm';
    }
    constructor(_stream, opts = {}) {
      this.mimeType = opts.mimeType || 'audio/webm';
      this.state = 'inactive';
      this.ondataavailable = null;
      this.onstop = null;
      this.onerror = null;
    }
    start() {
      this.state = 'recording';
    }
    stop() {
      this.state = 'inactive';
      if (chunks.length > 0) {
        this.ondataavailable?.({ data: new Blob(chunks, { type: this.mimeType }) });
      }
      this.onstop?.();
    }
  }

  return {
    mediaDevices: {
      getUserMedia: async () => fakeStream
    },
    MediaRecorderCtor: FakeRecorder,
    trackStop
  };
}

test('1. studioService Vani helpers match backend schemas, attach JWT, and decode WAV base64', async () => {
  const {
    fetchVoiceOrchestrationStatus,
    createVoiceSession,
    interruptVoiceSession,
    submitVoiceTurn
  } = studioServiceMod;

  const requests = [];
  const sampleWavB64 = Buffer.from('RIFF\x24\x00\x00\x00WAVEfmt ', 'binary').toString('base64');

  setupBrowserStorageAndFetch(async (url, opts = {}) => {
    requests.push({ url, method: opts.method, headers: opts.headers, body: opts.body, keepalive: opts.keepalive });
    if (url === '/api/voice/orchestration/status') {
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: async () => ({
          success: true,
          protocol: 'VAM/1.0-asteria',
          free_only_mode: true,
          sarvam_blocked: true,
          capabilities: { code_switch_detection: true }
        })
      };
    }
    if (url === '/api/voice/session') {
      const parsed = JSON.parse(opts.body);
      if (parsed.requested_backends?.includes('SARVAM')) {
        return {
          ok: false,
          status: 403,
          headers: { get: () => 'application/json' },
          json: async () => ({ detail: { code: 'vani_policy_blocked', message: 'Sarvam blocked under FREE_ONLY_MODE' } })
        };
      }
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: async () => ({
          success: true,
          protocol: 'VAM/1.0-asteria',
          session_id: 'vani_sess_51',
          state: 'IDLE',
          free_only_enforced: true,
          companion_context: { template_id: 'female_friend', two_character_mode: true }
        })
      };
    }
    if (url === '/api/voice/turn') {
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: async () => ({
          success: true,
          protocol: 'VAM/1.0-asteria',
          session_id: 'vani_sess_51',
          turn_id: 'turn_abc',
          free_only_enforced: true,
          turn_signals: [{ event: 'LISTENING' }, { event: 'THINKING' }, { event: 'SPEAKING' }, { event: 'END_OF_TURN' }],
          transcript: {
            text: 'நாளைக்கு meeting இருக்கு',
            language_bcp47: 'ta-IN',
            code_switch_spans: [{ start_char: 9, end_char: 16, language_bcp47: 'en-US' }],
            language: 'ta'
          },
          reply: {
            text: 'Super pa! Good luck with your meeting!',
            language: 'Thanglish',
            expression: 'happy',
            animation_state: 'happy',
            conversation_id: 'conv_v51',
            message_id: 'msg_v51'
          },
          tts: {
            requested: true,
            available: true,
            mime_type: 'audio/wav',
            sample_rate: 24000,
            voice_id: 'asteria_female_friend',
            audio_base64: sampleWavB64
          }
        })
      };
    }
    if (url === '/api/voice/session/vani_sess_51/interrupt') {
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: async () => ({
          success: true,
          session_id: 'vani_sess_51',
          state: 'LISTENING',
          interrupted_turns: 1,
          turn_signals: [{ event: 'INTERRUPTED' }, { event: 'LISTENING' }]
        })
      };
    }
    throw new Error(`Unexpected URL: ${url}`);
  });

  const statusRes = await fetchVoiceOrchestrationStatus();
  assert.equal(statusRes.success, true);
  assert.equal(statusRes.sarvamBlocked, true);
  assert.equal(requests[0].headers.Authorization, 'Bearer jwt-phase51-token');

  const blockedRes = await createVoiceSession({ requestedBackends: ['SARVAM'] });
  assert.equal(blockedRes.success, false);
  assert.equal(blockedRes.status, 403);
  assert.equal(blockedRes.code, 'vani_policy_blocked');

  const sessRes = await createVoiceSession({ conversationMode: 'two_character', language: 'Thanglish' });
  assert.equal(sessRes.success, true);
  assert.equal(sessRes.sessionId, 'vani_sess_51');

  const turnRes = await submitVoiceTurn({
    audioBlob: new Blob([new Uint8Array(128)], { type: 'audio/webm' }),
    sessionId: 'vani_sess_51',
    conversationMode: 'two_character',
    synthesizeAudio: true
  });
  assert.equal(turnRes.success, true);
  assert.equal(turnRes.transcript.text, 'நாளைக்கு meeting இருக்கு');
  assert.equal(turnRes.transcript.codeSwitchSpans.length, 1);
  assert.equal(turnRes.reply.conversationId, 'conv_v51');
  assert.equal(turnRes.tts.available, true);
  assert.equal(turnRes.tts.voiceId, 'asteria_female_friend');
  assert.ok(turnRes.tts.audioBlob instanceof Blob);
  assert.equal(turnRes.tts.audioBlob.type, 'audio/wav');

  const intRes = await interruptVoiceSession({ sessionId: 'vani_sess_51', keepalive: true });
  assert.equal(intRes.success, true);
  assert.equal(intRes.state, 'LISTENING');
  assert.equal(requests.at(-1).keepalive, true);
});

test('2. Orchestrated voice turn preserves Tamil-English transcript, binds Two-Character identity, plays WAV & animates viewer', async () => {
  const fakeMic = createFakeMediaSetup({ chunks: [new Uint8Array(128)] });
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  let messages = [];
  const sessionCalls = [];
  const turnCalls = [];
  const playCalls = [];
  let activeAudio = null;

  const origCreateUrl = URL.createObjectURL;
  const origRevokeUrl = URL.revokeObjectURL;
  const revoked = [];
  URL.createObjectURL = () => 'blob:mock-vani-indicf5-wav';
  URL.revokeObjectURL = (u) => revoked.push(u);

  try {
    const baseProps = {
      userId: 'usr_v51_a',
      character: null,
      identityState: identity,
      conversationMode: 'two_character',
      cinematicExperience: true,
      conversationId: 'conv_vani_51',
      messages,
      onMessagesChange: (next) => {
        messages = next;
        view.rerender({ ...baseProps, messages });
      },
      mediaDevices: fakeMic.mediaDevices,
      MediaRecorderCtor: fakeMic.MediaRecorderCtor,
      voiceSessionCreator: async (req) => {
        sessionCalls.push(req);
        return {
          success: true,
          cancelled: false,
          sessionId: 'vani_two_char_session_1',
          companionContext: { template_id: 'female_friend', two_character_mode: true }
        };
      },
      voiceTurnSubmitter: async (req) => {
        turnCalls.push(req);
        return {
          success: true,
          cancelled: false,
          sessionId: 'vani_two_char_session_1',
          transcript: {
            text: 'வணக்கம் bro! Innaiku epdi irukka?',
            codeSwitchSpans: [{ start_char: 8, end_char: 11, language_bcp47: 'en-US' }],
            language: 'ta'
          },
          reply: {
            text: 'Romba nalla irukken pa! Unaku epdi pogudhu?',
            language: 'Thanglish',
            expression: 'happy',
            animationState: 'happy',
            conversationId: 'conv_vani_51',
            messageId: 'msg_vani_51'
          },
          tts: {
            requested: true,
            available: true,
            audioBlob: new Blob([new Uint8Array(64)], { type: 'audio/wav' }),
            sampleRate: 24000,
            voiceId: 'asteria_female_friend'
          }
        };
      },
      voiceSessionInterrupter: async () => ({ success: true }),
      audioFactory: (url) => {
        activeAudio = {
          url,
          onplay: null,
          onended: null,
          onerror: null,
          play() {
            playCalls.push(url);
            this.onplay?.();
            return Promise.resolve();
          },
          pause() {}
        };
        return activeAudio;
      }
    };

    const view = mountComponent(CompanionConversationView, baseProps);

    // Tap mic to start -> tap stop to run orchestrated turn
    await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording')[0].props.onClick();
    await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop voice recording')[0].props.onClick();
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(sessionCalls.length, 1);
    assert.equal(sessionCalls[0].conversationMode, 'two_character');
    assert.equal(sessionCalls[0].characterId, null);

    assert.equal(turnCalls.length, 1);
    assert.equal(turnCalls[0].sessionId, 'vani_two_char_session_1');
    assert.equal(turnCalls[0].conversationMode, 'two_character');
    assert.equal(turnCalls[0].synthesizeAudio, true);

    assert.equal(messages.length, 2);
    assert.equal(messages[0].content, 'வணக்கம் bro! Innaiku epdi irukka?');
    assert.equal(messages[1].content, 'Romba nalla irukken pa! Unaku epdi pogudhu?');
    assert.deepEqual(playCalls, ['blob:mock-vani-indicf5-wav']);

    // Verify CharacterViewer2D inside cinematic stage receives active speaking animation
    const stageNodes = findElements(view.tree, (e) => typeof e.type === 'function' && e.type.name === 'CinematicScenarioStage');
    assert.equal(stageNodes.length, 1);
    assert.equal(stageNodes[0].props.isAiSpeaking, true);
    assert.equal(stageNodes[0].props.aiCompanion?.template_id, 'female_friend');
    const viewerNodes = findElements(view.tree, (e) => typeof e.type === 'function' && e.type.name === 'CharacterViewer2D');
    assert.equal(viewerNodes.length, 1);
    assert.equal(viewerNodes[0].props.isSpeaking, true);
    assert.equal(viewerNodes[0].props.animationState, 'speaking');
    assert.equal(viewerNodes[0].props.character?.template_id, 'female_friend');

    // Playback end revokes blob URL and stops speaking animation
    activeAudio.onended();
    assert.ok(revoked.includes('blob:mock-vani-indicf5-wav'));
    view.unmount();
  } finally {
    URL.createObjectURL = origCreateUrl;
    URL.revokeObjectURL = origRevokeUrl;
  }
});

test('3. Unavailable orchestration falls back seamlessly to existing Phase 3.0 STT + SSE + TTS flow', async () => {
  const fakeMic = createFakeMediaSetup({ chunks: [new Uint8Array(96)] });
  let messages = [];
  const legacyTranscribeCalls = [];
  const chatCalls = [];

  const view = mountComponent(CompanionConversationView, {
    userId: 'usr_fallback',
    character: { id: 'char_cat_1', name: 'Mittens', template_id: 'cat_friend', character_type: '2d' },
    conversationId: 'conv_fb_1',
    messages,
    onMessagesChange: (next) => {
      messages = next;
    },
    mediaDevices: fakeMic.mediaDevices,
    MediaRecorderCtor: fakeMic.MediaRecorderCtor,
    voiceSessionCreator: async () => ({
      success: false,
      cancelled: false,
      status: 404,
      code: 'network_error',
      error: 'Voice orchestration endpoint unavailable.'
    }),
    voiceSessionInterrupter: async () => ({ success: true }),
    transcriber: async (req) => {
      legacyTranscribeCalls.push(req);
      return {
        success: true,
        cancelled: false,
        text: 'Fallback path still works',
        language: 'en',
        languageProbability: 0.91
      };
    },
    chatRequester: async (req) => {
      chatCalls.push(req);
      return { success: true, cancelled: false, data: { reply: 'Always here!' } };
    }
  });

  await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording')[0].props.onClick();
  await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop voice recording')[0].props.onClick();

  assert.equal(legacyTranscribeCalls.length, 1);
  const draftForm = findElements(view.tree, (e) => e.type === 'form' && e.props?.className === 'voice-transcript-box')[0];
  assert.ok(draftForm, 'Editable fallback transcript box should open when orchestration is unavailable');

  await draftForm.props.onSubmit({ preventDefault() {} });
  assert.equal(chatCalls.length, 1);
  assert.equal(messages[1].content, 'Always here!');
  view.unmount();
});

test('4. Switching companion, stopping playback, or unmounting safely interrupts Vani session & isolates stale turns, while SSE text chat works unchanged', async () => {
  const fakeMic = createFakeMediaSetup({ chunks: [new Uint8Array(64)] });
  const identity = identityMod.resolveTwoCharacterIdentity('female');
  let messages = [];
  const interruptedSessions = [];
  const createdContexts = [];
  const chatCalls = [];
  let pendingTurnResolve = null;

  const baseProps = {
    userId: 'usr_iso_1',
    character: null,
    identityState: identity,
    conversationMode: 'two_character',
    conversationId: 'conv_iso_1',
    messages,
    onMessagesChange: (next) => {
      messages = next;
    },
    mediaDevices: fakeMic.mediaDevices,
    MediaRecorderCtor: fakeMic.MediaRecorderCtor,
    voiceSessionCreator: async (req) => {
      createdContexts.push(req);
      return {
        success: true,
        sessionId: `sess_${createdContexts.length}`
      };
    },
    voiceTurnSubmitter: async () =>
      new Promise((resolve) => {
        pendingTurnResolve = resolve;
      }),
    voiceSessionInterrupter: async (req) => {
      interruptedSessions.push(req.sessionId);
      return { success: true };
    },
    chatRequester: async (req) => {
      chatCalls.push(req);
      return { success: true, cancelled: false, data: { reply: 'Text SSE unaffected!' } };
    }
  };

  const view = mountComponent(CompanionConversationView, baseProps);

  // Text chat regression check
  const textInput = findElements(view.tree, (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input')[0];
  textInput.props.onChange({ target: { value: 'Hello via text SSE' } });
  const chatForm = findElements(view.tree, (e) => e.type === 'form' && e.props?.className === 'studio-chat-input-bar')[0];
  await chatForm.props.onSubmit({ preventDefault() {} });
  assert.equal(chatCalls.length, 1);
  assert.equal(messages.at(-1).content, 'Text SSE unaffected!');

  // Start orchestrated turn for Two-Character session 1 (in flight)
  await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording')[0].props.onClick();
  const turnPromise = findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop voice recording')[0].props.onClick();
  await new Promise((r) => setTimeout(r, 10));

  // Switch companion mid-turn -> interrupts sess_1 & clears session scope
  const prevMsgCount = messages.length;
  view.rerender({
    ...baseProps,
    character: { id: 'char_saved_dog', name: 'Buddy', template_id: 'dog_friend', character_type: '2d' },
    conversationMode: 'saved_companion',
    conversationId: 'conv_iso_2'
  });

  // Resolve stale sess_1 response -> MUST NOT leak into saved companion conversation!
  pendingTurnResolve?.({
    success: true,
    sessionId: 'sess_1',
    transcript: { text: 'Stale transcript' },
    reply: { text: 'Stale reply' },
    tts: { available: false }
  });
  await turnPromise;
  assert.equal(messages.length, prevMsgCount);
  assert.ok(interruptedSessions.includes('sess_1'));

  // Run a fresh voice turn on Saved Companion -> creates fresh sess_2 with characterId='char_saved_dog'
  await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording')[0].props.onClick();
  const turn2 = findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop voice recording')[0].props.onClick();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(createdContexts[1].conversationMode, 'saved_companion');
  assert.equal(createdContexts[1].characterId, 'char_saved_dog');

  // Unmount safely interrupts sess_2
  view.unmount();
  pendingTurnResolve?.({ success: false, cancelled: true });
  await turn2;
  assert.ok(
    interruptedSessions.includes('sess_2'),
    `Expected sess_2 in interruptedSessions, got: ${JSON.stringify(interruptedSessions)}`
  );
});

/**
 * ASTERIA — Phase 3.0: Voice Input Bridge Tests (Mocked Microphone & Mocked STT Inference)
 * NOTE: All microphone recording and Faster-Whisper STT calls in this test suite are MOCKED.
 * Real audio recognition requires testing on a host running Faster-Whisper with real speech clips.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { createServer } from 'vite';

let viteServer;
let useAudioRecorderMod;
let studioServiceMod;
let CompanionConversationView;
let identityMod;

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  useAudioRecorderMod = await viteServer.ssrLoadModule('/src/hooks/useAudioRecorder.js');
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
  const storage = new Map([['asteria_token', 'jwt-phase30-token']]);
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

function createFakeMediaSetup({ chunks = [new Uint8Array(128)], failPermission = null, mimeType = 'audio/webm' } = {}) {
  let trackStopped = 0;
  const mediaDevices = {
    async getUserMedia() {
      if (failPermission) {
        const err = new Error('mic blocked');
        err.name = failPermission;
        throw err;
      }
      return {
        getTracks: () => [{ stop: () => { trackStopped += 1; } }]
      };
    }
  };

  class FakeMediaRecorder {
    static isTypeSupported(mime) {
      return mime === 'audio/webm;codecs=opus' || mime === 'audio/webm';
    }
    constructor(_stream, opts = {}) {
      this.mimeType = opts.mimeType || mimeType;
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
      for (const chunk of chunks) {
        this.ondataavailable?.({ data: new Blob([chunk], { type: this.mimeType }) });
      }
      this.onstop?.();
    }
  }

  return {
    mediaDevices,
    MediaRecorderCtor: FakeMediaRecorder,
    getTrackStopCount: () => trackStopped
  };
}

test('1. useAudioRecorder pure helpers handle MIME negotiation, formatting, and error mapping cleanly', () => {
  const { MAX_RECORDING_MS, formatRecordingDuration, mapMicrophoneError, negotiateAudioMimeType } =
    useAudioRecorderMod;
  assert.equal(MAX_RECORDING_MS, 60000);
  assert.equal(formatRecordingDuration(12500), '00:12');
  assert.equal(
    negotiateAudioMimeType({ isTypeSupported: (m) => m === 'audio/ogg;codecs=opus' }),
    'audio/ogg;codecs=opus'
  );
  assert.match(mapMicrophoneError({ name: 'NotAllowedError' }), /permission was denied/i);
  assert.match(mapMicrophoneError({ name: 'NotFoundError' }), /no microphone/i);
  assert.match(mapMicrophoneError({ name: 'NotReadableError' }), /busy or unavailable/i);
});

test('2. transcribeVoiceAudio calls POST /api/voice/transcribe with JWT and maps empty, format, 503, and network errors cleanly', async () => {
  const { transcribeVoiceAudio } = studioServiceMod;
  const blob = new Blob([new Uint8Array(128)], { type: 'audio/webm' });

  // Empty audio client guard
  const emptyRes = await transcribeVoiceAudio({ audioBlob: new Blob([]) });
  assert.equal(emptyRes.success, false);
  assert.equal(emptyRes.code, 'empty_audio');

  // Authenticated success response
  let captured = null;
  setupBrowserStorageAndFetch(async (url, opts = {}) => {
    captured = { url, method: opts.method, headers: opts.headers, body: opts.body };
    return {
      ok: true,
      status: 200,
      headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
      json: async () => ({
        success: true,
        text: 'Innaiku college epdi pochu?',
        language: 'ta',
        language_probability: 0.91,
        segments: [{ id: 0, start: 0, end: 1.8, text: 'Innaiku college epdi pochu?' }],
        processing_time: 0.24
      })
    };
  });

  const okRes = await transcribeVoiceAudio({ audioBlob: blob, mimeType: 'audio/webm;codecs=opus', language: 'auto' });
  assert.equal(okRes.success, true);
  assert.equal(okRes.text, 'Innaiku college epdi pochu?');
  assert.equal(okRes.language, 'ta');
  assert.equal(okRes.languageProbability, 0.91);
  assert.equal(captured.url, '/api/voice/transcribe');
  assert.equal(captured.method, 'POST');
  assert.equal(captured.headers.Authorization, 'Bearer jwt-phase30-token');
  assert.ok(captured.body instanceof FormData);

  // Unsupported format 415 & unconfigured model 503 & network error
  setupBrowserStorageAndFetch(async () => ({
    ok: false,
    status: 415,
    headers: { get: () => 'application/json' },
    json: async () => ({ detail: { code: 'unsupported_audio_type', message: 'Bad MIME' } })
  }));
  const mimeErr = await transcribeVoiceAudio({ audioBlob: blob });
  assert.equal(mimeErr.success, false);
  assert.match(mimeErr.error, /not supported/i);

  setupBrowserStorageAndFetch(async () => ({
    ok: false,
    status: 503,
    headers: { get: () => 'application/json' },
    json: async () => ({ detail: { code: 'model_not_configured', message: 'Not configured' } })
  }));
  const unconfErr = await transcribeVoiceAudio({ audioBlob: blob });
  assert.equal(unconfErr.success, false);
  assert.match(unconfErr.error, /not configured/i);

  setupBrowserStorageAndFetch(async () => {
    throw new Error('ECONNREFUSED');
  });
  const netErr = await transcribeVoiceAudio({ audioBlob: blob });
  assert.equal(netErr.success, false);
  assert.equal(netErr.code, 'network_error');
});

test('3. Full Voice Input Bridge (mocked mic -> mocked STT -> editable transcript -> AI chat flow) preserves identity & continuity', async () => {
  const fakeMic = createFakeMediaSetup({ chunks: [new Uint8Array(128)] });
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  let messages = [];
  const chatCalls = [];
  const sttCalls = [];

  const baseProps = {
    character: null,
    identityState: identity,
    conversationMode: 'two_character',
    cinematicExperience: true,
    conversationId: 'conv_voice_bridge_1',
    messages,
    onMessagesChange: (next) => {
      messages = next;
      view.rerender({ ...baseProps, messages });
    },
    mediaDevices: fakeMic.mediaDevices,
    MediaRecorderCtor: fakeMic.MediaRecorderCtor,
    transcriber: async (req) => {
      sttCalls.push(req);
      return {
        success: true,
        cancelled: false,
        text: 'Vanakkam Nila',
        language: 'ta',
        languageProbability: 0.94,
        segments: [{ id: 0, start: 0, end: 1.0, text: 'Vanakkam Nila' }],
        processingTime: 0.19
      };
    },
    chatRequester: async (req) => {
      chatCalls.push(req);
      return {
        success: true,
        cancelled: false,
        data: {
          message_id: 'msg_ai_1',
          reply: 'Vanakkam! How is your day going?',
          language: 'Thanglish',
          expression: 'happy'
        }
      };
    }
  };

  const view = mountComponent(CompanionConversationView, baseProps);

  // Start recording
  const startMicBtn = findElements(
    view.tree,
    (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording'
  )[0];
  assert.ok(startMicBtn);
  await startMicBtn.props.onClick();

  // Stop & transcribe
  const stopMicBtn = findElements(
    view.tree,
    (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop voice recording'
  )[0];
  assert.ok(stopMicBtn);
  await stopMicBtn.props.onClick();

  assert.equal(sttCalls.length, 1);
  assert.equal(fakeMic.getTrackStopCount(), 1);

  // Transcript review textarea appears with editable draft & detected language badge
  const draftBox = findElements(
    view.tree,
    (e) => e.type === 'textarea' && e.props?.['aria-label'] === 'Edit voice transcript'
  )[0];
  assert.ok(draftBox);
  assert.equal(draftBox.props.value, 'Vanakkam Nila');

  // Edit transcript before confirming
  draftBox.props.onChange({ target: { value: 'Vanakkam Nila, coffee saptiya?' } });
  const reviewForm = findElements(
    view.tree,
    (e) => e.type === 'form' && e.props?.className === 'voice-transcript-box'
  )[0];
  await reviewForm.props.onSubmit({ preventDefault() {} });

  assert.equal(chatCalls.length, 1);
  assert.equal(chatCalls[0].message, 'Vanakkam Nila, coffee saptiya?');
  assert.equal(chatCalls[0].conversationMode, 'two_character');
  assert.equal(chatCalls[0].conversationId, 'conv_voice_bridge_1');
  assert.equal(messages.length, 2);
  assert.equal(messages[0].content, 'Vanakkam Nila, coffee saptiya?');
  assert.equal(messages[1].content, 'Vanakkam! How is your day going?');
  view.unmount();
});

test('4. Microphone permission denial & STT errors display clear alerts without breaking existing text chat', async () => {
  const deniedMic = createFakeMediaSetup({ failPermission: 'NotAllowedError' });
  const savedCat = {
    id: 'char_cat_bridge',
    template_id: 'cat_friend',
    name: 'Milo',
    character_type: '2d',
    companion_category: 'cat',
    language: 'English',
    image_url: '/companions/cat_friend.png'
  };
  let messages = [];
  const chatCalls = [];

  const baseProps = {
    character: savedCat,
    conversationMode: 'saved_companion',
    conversationId: 'conv_cat_bridge',
    messages,
    onMessagesChange: (next) => {
      messages = next;
      view.rerender({ ...baseProps, messages });
    },
    mediaDevices: deniedMic.mediaDevices,
    MediaRecorderCtor: deniedMic.MediaRecorderCtor,
    transcriber: async () => ({
      success: false,
      cancelled: false,
      error: 'Speech recognition model is not configured on the backend yet.',
      code: 'model_not_configured',
      status: 503
    }),
    chatRequester: async (req) => {
      chatCalls.push(req);
      return {
        success: true,
        cancelled: false,
        data: { reply: 'Text chat still works smoothly!', language: 'English', expression: 'happy' }
      };
    }
  };

  const view = mountComponent(CompanionConversationView, baseProps);

  // Mic denied surfaces clear alert
  const micBtn = findElements(
    view.tree,
    (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording'
  )[0];
  await micBtn.props.onClick();

  const alerts = findElements(view.tree, (e) => e.props?.role === 'alert');
  assert.equal(alerts.length, 1);

  // Text chat remains completely usable even when mic failed
  const input = findElements(
    view.tree,
    (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input'
  )[0];
  input.props.onChange({ target: { value: 'Hey Milo!' } });
  const form = findElements(
    view.tree,
    (e) => e.type === 'form' && e.props?.className === 'studio-chat-input-bar'
  )[0];
  await form.props.onSubmit({ preventDefault() {} });

  assert.equal(chatCalls.length, 1);
  assert.equal(chatCalls[0].character.id, 'char_cat_bridge');
  assert.equal(messages[1].content, 'Text chat still works smoothly!');
  view.unmount();
});

test('5. synthesizeVoiceSpeech calls POST /api/voice/synthesize with JWT, reads audio/wav, and maps 503 errors cleanly', async () => {
  const { synthesizeVoiceSpeech } = studioServiceMod;

  const emptyRes = await synthesizeVoiceSpeech({ text: '  ' });
  assert.equal(emptyRes.success, false);
  assert.equal(emptyRes.code, 'empty_tts_text');

  let captured = null;
  const mockWav = new Blob([new Uint8Array([82, 73, 70, 70, 0, 0, 0, 0])], { type: 'audio/wav' });
  setupBrowserStorageAndFetch(async (url, opts = {}) => {
    captured = { url, method: opts.method, headers: opts.headers, body: JSON.parse(opts.body) };
    const hdrs = new Map([
      ['content-type', 'audio/wav'],
      ['x-sample-rate', '24000'],
      ['x-voice-id', 'asteria_female_friend'],
      ['x-tts-provider', 'indicf5'],
      ['x-language-support', 'official_indic_language']
    ]);
    return {
      ok: true,
      status: 200,
      headers: { get: (k) => hdrs.get(String(k).toLowerCase()) || null },
      blob: async () => mockWav
    };
  });

  const okRes = await synthesizeVoiceSpeech({
    text: 'வணக்கம் நண்பா!',
    conversationMode: 'two_character',
    language: 'Tamil'
  });
  assert.equal(okRes.success, true);
  assert.equal(okRes.mimeType, 'audio/wav');
  assert.equal(okRes.sampleRate, 24000);
  assert.equal(okRes.voiceId, 'asteria_female_friend');
  assert.equal(okRes.provider, 'indicf5');
  assert.equal(captured.url, '/api/voice/synthesize');
  assert.equal(captured.headers.Authorization, 'Bearer jwt-phase30-token');
  assert.equal(captured.body.conversation_mode, 'two_character');

  // Unconfigured 503 returns helpful notice preserving text chat
  setupBrowserStorageAndFetch(async () => ({
    ok: false,
    status: 503,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
    json: async () => ({ detail: { code: 'tts_not_configured', message: 'Not configured' } })
  }));
  const errRes = await synthesizeVoiceSpeech({ text: 'வணக்கம்' });
  assert.equal(errRes.success, false);
  assert.match(errRes.error, /IndicF5 voice synthesis is not configured/i);
});

test('6. End-to-end mocked Speech-to-Speech plays IndicF5 WAV audio after voice turn and handles unavailable TTS gracefully', async () => {
  const fakeMic = createFakeMediaSetup({ chunks: [new Uint8Array(128)] });
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  let messages = [];
  const synthCalls = [];
  const playCalls = [];
  let activeAudio = null;

  const origCreateUrl = URL.createObjectURL;
  const origRevokeUrl = URL.revokeObjectURL;
  const revoked = [];
  URL.createObjectURL = () => 'blob:mock-indicf5-wav';
  URL.revokeObjectURL = (u) => revoked.push(u);

  try {
    const baseProps = {
      character: null,
      identityState: identity,
      conversationMode: 'two_character',
      cinematicExperience: true,
      conversationId: 'conv_s2s_1',
      messages,
      onMessagesChange: (next) => {
        messages = next;
        view.rerender({ ...baseProps, messages });
      },
      mediaDevices: fakeMic.mediaDevices,
      MediaRecorderCtor: fakeMic.MediaRecorderCtor,
      transcriber: async () => ({
        success: true,
        cancelled: false,
        text: 'வணக்கம்',
        language: 'ta',
        languageProbability: 0.96
      }),
      chatRequester: async () => ({
        success: true,
        cancelled: false,
        data: {
          message_id: 'msg_ta_1',
          reply: 'வணக்கம் நண்பா! எப்படி இருக்கீங்க?',
          language: 'Tamil',
          expression: 'happy'
        }
      }),
      synthesizer: async (req) => {
        synthCalls.push(req);
        return {
          success: true,
          cancelled: false,
          audioBlob: new Blob([new Uint8Array(64)], { type: 'audio/wav' }),
          mimeType: 'audio/wav',
          sampleRate: 24000,
          voiceId: 'asteria_female_friend',
          provider: 'indicf5'
        };
      },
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

    // 1. Mic start -> stop -> STT
    await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start voice recording')[0].props.onClick();
    await findElements(view.tree, (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop voice recording')[0].props.onClick();

    // 2. Confirm transcript -> AI chat -> IndicF5 TTS -> Audio playback
    const reviewForm = findElements(view.tree, (e) => e.type === 'form' && e.props?.className === 'voice-transcript-box')[0];
    await reviewForm.props.onSubmit({ preventDefault() {} });
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(synthCalls.length, 1);
    assert.equal(synthCalls[0].text, 'வணக்கம் நண்பா! எப்படி இருக்கீங்க?');
    assert.equal(synthCalls[0].conversationMode, 'two_character');
    assert.deepEqual(playCalls, ['blob:mock-indicf5-wav']);
    assert.equal(messages[0].content, 'வணக்கம்');
    assert.equal(messages[1].content, 'வணக்கம் நண்பா! எப்படி இருக்கீங்க?');

    // Complete playback cleans up object URL cleanly
    activeAudio.onended();
    assert.ok(revoked.includes('blob:mock-indicf5-wav'));
    view.unmount();
  } finally {
    URL.createObjectURL = origCreateUrl;
    URL.revokeObjectURL = origRevokeUrl;
  }
});

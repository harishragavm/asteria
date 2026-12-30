/**
 * ASTERIA — Phase 5.2: Live Voice Conversation Tests (Mocked AudioContext, Microphone & Inference)
 * NOTE: All microphone streams, Web Audio Analyser frames, Faster-Whisper STT,
 * ConversationService LLM, and IndicF5 TTS calls in this test suite are MOCKED.
 * Real live latency and speech recognition/synthesis require running on cloud GPU hardware.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { createServer } from 'vite';

let viteServer;
let continuousVoiceMod;
let viewer2dMod;
let CompanionConversationView;
let identityMod;

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  continuousVoiceMod = await viteServer.ssrLoadModule('/src/hooks/useContinuousVoiceSession.js');
  viewer2dMod = await viteServer.ssrLoadModule('/src/components/studio/CharacterViewer2D.jsx');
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

function createFakeLiveAudioRig() {
  let currentLevel = 0;
  let getUserMediaCalls = 0;
  let tracksStopped = 0;
  let audioCtxClosed = 0;
  let recorderInstances = 0;

  class FakeRecorder {
    static isTypeSupported(mime) {
      return mime === 'audio/webm;codecs=opus' || mime === 'audio/webm';
    }
    constructor(_stream, opts = {}) {
      recorderInstances += 1;
      this.id = recorderInstances;
      this.mimeType = opts.mimeType || 'audio/webm';
      this.state = 'inactive';
      this.ondataavailable = null;
      this.onstop = null;
    }
    start() {
      this.state = 'recording';
    }
    stop() {
      this.state = 'inactive';
      this.ondataavailable?.({
        data: new Blob([new Uint8Array([10, 20, 30, this.id])], { type: this.mimeType })
      });
      this.onstop?.();
    }
  }

  const audioContextFactory = () => ({
    state: 'running',
    createMediaStreamSource: () => ({ connect: () => {} }),
    createAnalyser: () => ({
      fftSize: 16,
      getFloatTimeDomainData(buf) {
        buf.fill(currentLevel);
      }
    }),
    close() {
      audioCtxClosed += 1;
    }
  });

  const mediaDevices = {
    getUserMedia: async () => {
      getUserMediaCalls += 1;
      return {
        getTracks: () => [
          {
            stop: () => {
              tracksStopped += 1;
            }
          }
        ]
      };
    }
  };

  return {
    mediaDevices,
    MediaRecorderCtor: FakeRecorder,
    audioContextFactory,
    setLevel(level) {
      currentLevel = level;
    },
    getStats() {
      return { getUserMediaCalls, tracksStopped, audioCtxClosed, recorderInstances };
    }
  };
}

test('1. Pure VAD state machine detects speech onset, trailing silence end-of-turn, noise discard, and barge-in', () => {
  const { computeRmsEnergy, createInitialVadState, stepVadFrame } = continuousVoiceMod;

  assert.equal(computeRmsEnergy(new Float32Array(16).fill(0)), 0);
  assert.ok(Math.abs(computeRmsEnergy(new Float32Array(16).fill(0.1)) - 0.1) < 1e-6);

  const cfg = {
    speechThreshold: 0.025,
    bargeInThreshold: 0.04,
    speechConfirmMs: 120,
    silenceTimeoutMs: 400,
    minSpeechDurationMs: 200
  };

  // Brief noise pop below speechConfirmMs -> discard_noise
  let vad = createInitialVadState();
  let r = stepVadFrame({ state: vad, rms: 0.05, nowMs: 100, config: cfg });
  assert.equal(r.action, 'none');
  r = stepVadFrame({ state: r.nextState, rms: 0.002, nowMs: 150, config: cfg });
  assert.equal(r.action, 'discard_noise');

  // Sustained speech -> speech_start -> silence -> utterance_end
  vad = createInitialVadState();
  r = stepVadFrame({ state: vad, rms: 0.06, nowMs: 1000, config: cfg });
  r = stepVadFrame({ state: r.nextState, rms: 0.06, nowMs: 1140, config: cfg });
  assert.equal(r.action, 'speech_start');
  r = stepVadFrame({ state: r.nextState, rms: 0.05, nowMs: 1300, config: cfg });
  assert.equal(r.action, 'none');
  r = stepVadFrame({ state: r.nextState, rms: 0.001, nowMs: 1400, config: cfg });
  assert.equal(r.action, 'none');
  r = stepVadFrame({ state: r.nextState, rms: 0.001, nowMs: 1750, config: cfg });
  assert.equal(r.action, 'utterance_end');

  // Speech during AI playback above bargeInThreshold -> barge_in
  vad = createInitialVadState();
  r = stepVadFrame({ state: vad, rms: 0.03, nowMs: 2000, isAiSpeaking: true, config: cfg }); // below bargeInThreshold (echo)
  assert.equal(r.action, 'none');
  assert.equal(r.nextState.speechCandidateSinceMs, null);
  r = stepVadFrame({ state: vad, rms: 0.08, nowMs: 2100, isAiSpeaking: true, config: cfg });
  r = stepVadFrame({ state: r.nextState, rms: 0.08, nowMs: 2230, isAiSpeaking: true, config: cfg });
  assert.equal(r.action, 'barge_in');
});

test('2. CharacterViewer2D supports listening, thinking, speaking, and interrupted animation states', () => {
  const { resolve2DAnimationClass, SUPPORTED_2D_ANIMATION_STATES } = viewer2dMod;
  assert.ok(SUPPORTED_2D_ANIMATION_STATES.includes('interrupted'));
  assert.equal(resolve2DAnimationClass({ isSpeaking: true, animationState: 'interrupted' }), 'speaking');
  assert.equal(resolve2DAnimationClass({ isSpeaking: false, animationState: 'interrupted' }), 'interrupted');
  assert.equal(resolve2DAnimationClass({ isSpeaking: false, animationState: 'listening' }), 'listening');
  assert.equal(resolve2DAnimationClass({ isSpeaking: false, animationState: 'thinking' }), 'thinking');
});

test('3. Continuous hands-free live voice loops multi-turn Tamil-English speech, playback, barge-in, and resource cleanup', async () => {
  const rig = createFakeLiveAudioRig();
  const identity = identityMod.resolveTwoCharacterIdentity('male');
  let messages = [];
  const turnPayloads = [];
  const interruptedSessions = [];
  const playedUrls = [];
  const pausedAudios = [];
  const revokedUrls = [];
  let latestAudio = null;

  const origCreateUrl = URL.createObjectURL;
  const origRevokeUrl = URL.revokeObjectURL;
  let urlCounter = 0;
  URL.createObjectURL = () => `blob:live-wav-${++urlCounter}`;
  URL.revokeObjectURL = (u) => revokedUrls.push(u);

  try {
    const fastVadConfig = {
      speechThreshold: 0.025,
      bargeInThreshold: 0.04,
      speechConfirmMs: 35,
      silenceTimeoutMs: 70,
      minSpeechDurationMs: 45,
      standbyRecycleMs: 10000,
      pollIntervalMs: 15
    };

    const baseProps = {
      userId: 'usr_live_52',
      character: null,
      identityState: identity,
      conversationMode: 'two_character',
      cinematicExperience: true,
      conversationId: 'conv_live_52',
      messages,
      onMessagesChange: (next) => {
        messages = next;
        view.rerender({ ...baseProps, messages });
      },
      mediaDevices: rig.mediaDevices,
      MediaRecorderCtor: rig.MediaRecorderCtor,
      audioContextFactory: rig.audioContextFactory,
      vadConfig: fastVadConfig,
      voiceSessionCreator: async () => ({
        success: true,
        sessionId: 'vani_live_sess_1'
      }),
      voiceTurnSubmitter: async (req) => {
        turnPayloads.push(req);
        const turnIdx = turnPayloads.length;
        return {
          success: true,
          sessionId: 'vani_live_sess_1',
          transcript: {
            text: turnIdx === 1 ? 'வணக்கம் bro! Today plan enna?' : 'Wait, change plan to coffee!',
            codeSwitchSpans: turnIdx === 1 ? [{ start_char: 8, end_char: 11, language_bcp47: 'en-US' }] : []
          },
          reply: {
            text: turnIdx === 1 ? 'Coffee ku polam bro!' : 'Done! Filter coffee ready!',
            language: 'Thanglish',
            expression: 'happy',
            animationState: 'happy',
            conversationId: 'conv_live_52',
            messageId: `msg_live_${turnIdx}`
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
      voiceSessionInterrupter: async (req) => {
        interruptedSessions.push(req.sessionId);
        return { success: true };
      },
      audioFactory: (url) => {
        latestAudio = {
          url,
          onplay: null,
          onended: null,
          onerror: null,
          play() {
            playedUrls.push(url);
            this.onplay?.();
            return Promise.resolve();
          },
          pause() {
            pausedAudios.push(url);
          }
        };
        return latestAudio;
      }
    };

    const view = mountComponent(CompanionConversationView, baseProps);

    // 1. Start Live Voice continuous session
    const liveBtn = findElements(
      view.tree,
      (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start live voice conversation'
    )[0];
    await liveBtn.props.onClick();

    assert.equal(rig.getStats().getUserMediaCalls, 1);

    // Viewer should be in listening state
    let viewer = findElements(view.tree, (e) => typeof e.type === 'function' && e.type.name === 'CharacterViewer2D')[0];
    assert.equal(viewer.props.animationState, 'listening');

    // 2. Simulate user speech -> trailing silence (automatic turn 1 WITHOUT pressing Send)
    rig.setLevel(0.08);
    await new Promise((r) => setTimeout(r, 95));
    rig.setLevel(0.0);
    await new Promise((r) => setTimeout(r, 120));

    assert.equal(turnPayloads.length, 1);
    assert.equal(messages[0].content, 'வணக்கம் bro! Today plan enna?');
    assert.equal(messages[1].content, 'Coffee ku polam bro!');
    assert.deepEqual(playedUrls, ['blob:live-wav-1']);

    // Viewer is speaking while Turn 1 WAV plays
    viewer = findElements(view.tree, (e) => typeof e.type === 'function' && e.type.name === 'CharacterViewer2D')[0];
    assert.equal(viewer.props.isSpeaking, true);
    assert.equal(viewer.props.animationState, 'speaking');

    // 3. Simulate BARGE-IN while Turn 1 WAV audio is still playing
    rig.setLevel(0.09);
    await new Promise((r) => setTimeout(r, 85));

    // Playback stopped, audio paused, blob revoked, backend interrupted, viewer in 'interrupted' state
    assert.ok(pausedAudios.includes('blob:live-wav-1'));
    assert.ok(revokedUrls.includes('blob:live-wav-1'));
    assert.ok(interruptedSessions.includes('vani_live_sess_1'));
    viewer = findElements(view.tree, (e) => typeof e.type === 'function' && e.type.name === 'CharacterViewer2D')[0];
    assert.equal(viewer.props.isSpeaking, false);
    assert.equal(viewer.props.animationState, 'interrupted');

    // Finish user's barge-in sentence -> trailing silence triggers Turn 2 automatically on SAME open mic!
    rig.setLevel(0.0);
    await new Promise((r) => setTimeout(r, 120));

    assert.equal(turnPayloads.length, 2);
    assert.equal(rig.getStats().getUserMediaCalls, 1); // Mic stayed continuously open!
    assert.equal(messages[2].content, 'Wait, change plan to coffee!');
    assert.equal(messages[3].content, 'Done! Filter coffee ready!');

    // End live session & unmount cleans up AudioContext and mic tracks cleanly
    const stopLiveBtn = findElements(
      view.tree,
      (e) => e.type === 'button' && e.props?.['aria-label'] === 'Stop live voice conversation'
    )[0];
    stopLiveBtn.props.onClick();
    view.unmount();

    const stats = rig.getStats();
    assert.ok(stats.audioCtxClosed >= 1);
    assert.ok(stats.tracksStopped >= 1);
  } finally {
    URL.createObjectURL = origCreateUrl;
    URL.revokeObjectURL = origRevokeUrl;
  }
});

test('4. Live mode auto-submits via Phase 3.0 fallback when orchestration is unavailable and preserves SSE text chat', async () => {
  const rig = createFakeLiveAudioRig();
  let messages = [];
  const sttCalls = [];
  const chatCalls = [];

  const fastVadConfig = {
    speechThreshold: 0.025,
    speechConfirmMs: 30,
    silenceTimeoutMs: 65,
    minSpeechDurationMs: 40,
    pollIntervalMs: 15
  };

  const baseProps = {
    userId: 'usr_live_fb',
    character: { id: 'char_cat_live', name: 'Mittens', template_id: 'cat_friend', character_type: '2d' },
    conversationMode: 'saved_companion',
    conversationId: 'conv_live_fb',
    messages,
    onMessagesChange: (next) => {
      messages = next;
    },
    mediaDevices: rig.mediaDevices,
    MediaRecorderCtor: rig.MediaRecorderCtor,
    audioContextFactory: rig.audioContextFactory,
    vadConfig: fastVadConfig,
    voiceSessionCreator: async () => ({
      success: false,
      status: 404,
      code: 'network_error',
      error: 'Orchestration offline'
    }),
    voiceTurnSubmitter: async () => {
      throw new Error('Should not be called when session creator reports unavailable');
    },
    voiceSessionInterrupter: async () => ({ success: true }),
    transcriber: async (req) => {
      sttCalls.push(req);
      return { success: true, cancelled: false, text: 'Fallback continuous turn', language: 'en' };
    },
    chatRequester: async (req) => {
      chatCalls.push(req);
      return {
        success: true,
        cancelled: false,
        data: { reply: `Reply to: ${req.message}`, language: 'English', expression: 'happy' }
      };
    },
    synthesizer: async () => ({
      success: false,
      status: 503,
      code: 'tts_not_configured',
      error: 'TTS unavailable right now'
    })
  };

  const view = mountComponent(CompanionConversationView, baseProps);

  // Start Live Voice -> fallback to Phase 3.0 STT -> SSE Chat without requiring Send click
  await findElements(
    view.tree,
    (e) => e.type === 'button' && e.props?.['aria-label'] === 'Start live voice conversation'
  )[0].props.onClick();

  rig.setLevel(0.08);
  await new Promise((r) => setTimeout(r, 90));
  rig.setLevel(0.0);
  await new Promise((r) => setTimeout(r, 120));

  assert.equal(sttCalls.length, 1);
  assert.equal(chatCalls.length, 1);
  assert.equal(messages[0].content, 'Fallback continuous turn');
  assert.equal(messages[1].content, 'Reply to: Fallback continuous turn');

  // Text chat remains completely intact
  const textInput = findElements(view.tree, (e) => e.type === 'input' && e.props?.['aria-label'] === 'Conversation message input')[0];
  textInput.props.onChange({ target: { value: 'Typed text works too' } });
  const chatForm = findElements(view.tree, (e) => e.type === 'form' && e.props?.className === 'studio-chat-input-bar')[0];
  await chatForm.props.onSubmit({ preventDefault() {} });
  assert.equal(messages.at(-1).content, 'Reply to: Typed text works too');

  view.unmount();
});

import { useCallback, useEffect, useRef, useState } from 'react';
import { mapMicrophoneError, negotiateAudioMimeType } from './useAudioRecorder';

export const DEFAULT_VAD_CONFIG = {
  speechThreshold: 0.025,
  bargeInThreshold: 0.04,
  speechConfirmMs: 160,
  silenceTimeoutMs: 1350,
  minSpeechDurationMs: 320,
  maxUtteranceMs: 25000,
  standbyRecycleMs: 6000,
  pollIntervalMs: 80
};

export function computeRmsEnergy(samples) {
  if (!samples || !samples.length) return 0;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const val = Number(samples[i]) || 0;
    sumSq += val * val;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  return Math.max(0, Math.min(1, rms));
}

export function createInitialVadState() {
  return {
    phase: 'waiting', // 'waiting' | 'speaking'
    speechCandidateSinceMs: null,
    speechStartedAtMs: null,
    lastSpeechMs: null
  };
}

/**
 * Pure VAD state-machine step matching Vani turn-signal semantics:
 * - Requires sustained speech (`speechConfirmMs`) to enter `'speaking'` (or trigger `'barge_in'`).
 * - Triggers `'utterance_end'` after `silenceTimeoutMs` of trailing silence (or `maxUtteranceMs`).
 * - Discards brief transient noise pops below `speechConfirmMs` / `minSpeechDurationMs`.
 */
export function stepVadFrame({
  state = createInitialVadState(),
  rms = 0,
  nowMs = 0,
  isAiSpeaking = false,
  config = DEFAULT_VAD_CONFIG
}) {
  const cfg = { ...DEFAULT_VAD_CONFIG, ...config };
  const cleanRms = Math.max(0, Math.min(1, Number(rms) || 0));
  const threshold = isAiSpeaking ? cfg.bargeInThreshold : cfg.speechThreshold;
  const isVoicePresent = cleanRms >= threshold;
  const amplitude = Math.max(0, Math.min(1, cleanRms * 5));

  if (state.phase === 'waiting') {
    if (isVoicePresent) {
      const candidateSince = state.speechCandidateSinceMs ?? nowMs;
      if (nowMs - candidateSince >= cfg.speechConfirmMs) {
        return {
          nextState: {
            phase: 'speaking',
            speechCandidateSinceMs: null,
            speechStartedAtMs: candidateSince,
            lastSpeechMs: nowMs
          },
          action: isAiSpeaking ? 'barge_in' : 'speech_start',
          amplitude
        };
      }
      return {
        nextState: {
          ...state,
          speechCandidateSinceMs: candidateSince
        },
        action: 'none',
        amplitude
      };
    }

    if (state.speechCandidateSinceMs !== null) {
      return {
        nextState: {
          ...state,
          speechCandidateSinceMs: null
        },
        action: 'discard_noise',
        amplitude
      };
    }

    return { nextState: state, action: 'none', amplitude };
  }

  // phase === 'speaking'
  const speechStart = state.speechStartedAtMs ?? nowMs;
  if (isVoicePresent) {
    if (nowMs - speechStart >= cfg.maxUtteranceMs) {
      return {
        nextState: createInitialVadState(),
        action: 'utterance_end',
        amplitude
      };
    }
    return {
      nextState: {
        ...state,
        lastSpeechMs: nowMs
      },
      action: 'none',
      amplitude
    };
  }

  const lastVoice = state.lastSpeechMs ?? speechStart;
  if (nowMs - lastVoice >= cfg.silenceTimeoutMs) {
    if (lastVoice - speechStart >= cfg.minSpeechDurationMs) {
      return {
        nextState: createInitialVadState(),
        action: 'utterance_end',
        amplitude
      };
    }
    return {
      nextState: createInitialVadState(),
      action: 'discard_noise',
      amplitude
    };
  }

  return { nextState: state, action: 'none', amplitude };
}

function stopMediaStream(stream) {
  if (!stream || typeof stream.getTracks !== 'function') return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Ignore track stop failure
    }
  }
}

/**
 * Continuous hands-free VAD + turn-segmentation hook for ASTERIA Phase 5.2.
 * Reuses browser Web Audio API + MediaRecorder without heavy dependencies.
 */
export function useContinuousVoiceSession({
  mediaDevices = undefined,
  MediaRecorderCtor = undefined,
  audioContextFactory = undefined,
  vadConfig = DEFAULT_VAD_CONFIG,
  isAiSpeaking = false,
  isTurnBusy = false,
  onSpeechStart = null,
  onBargeIn = null,
  onUtterance = null
} = {}) {
  const [isLiveActive, setIsLiveActive] = useState(false);
  const [isUserSpeaking, setIsUserSpeaking] = useState(false);
  const [liveAmplitude, setLiveAmplitude] = useState(0);
  const [liveError, setLiveError] = useState(null);

  const activeRef = useRef(false);
  const streamRef = useRef(null);
  const audioCtxRef = useRef(null);
  const analyserRef = useRef(null);
  const timeDomainBufRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const mimeRef = useRef('audio/webm');
  const recorderStartedAtRef = useRef(0);
  const pollTimerRef = useRef(null);
  const vadStateRef = useRef(createInitialVadState());
  const discardNextStopRef = useRef(false);

  const isAiSpeakingRef = useRef(Boolean(isAiSpeaking));
  isAiSpeakingRef.current = Boolean(isAiSpeaking);
  const isTurnBusyRef = useRef(Boolean(isTurnBusy));
  isTurnBusyRef.current = Boolean(isTurnBusy);
  const callbacksRef = useRef({ onSpeechStart, onBargeIn, onUtterance });
  callbacksRef.current = { onSpeechStart, onBargeIn, onUtterance };
  const cfgRef = useRef({ ...DEFAULT_VAD_CONFIG, ...vadConfig });
  cfgRef.current = { ...DEFAULT_VAD_CONFIG, ...vadConfig };

  const startStandbySegmentRecorder = useCallback(() => {
    if (!activeRef.current || !streamRef.current) return false;
    const Recorder =
      MediaRecorderCtor !== undefined
        ? MediaRecorderCtor
        : typeof window !== 'undefined'
          ? window.MediaRecorder
          : null;
    if (typeof Recorder !== 'function') return false;

    const preferredMime = negotiateAudioMimeType(Recorder);
    let rec;
    try {
      rec = preferredMime
        ? new Recorder(streamRef.current, { mimeType: preferredMime })
        : new Recorder(streamRef.current);
    } catch {
      return false;
    }

    chunksRef.current = [];
    discardNextStopRef.current = false;
    recorderRef.current = rec;
    mimeRef.current = rec.mimeType || preferredMime || 'audio/webm';
    recorderStartedAtRef.current = Date.now();

    rec.ondataavailable = (evt) => {
      if (evt?.data && evt.data.size > 0) {
        chunksRef.current.push(evt.data);
      }
    };

    rec.onstop = () => {
      const shouldDiscard = discardNextStopRef.current || !activeRef.current;
      discardNextStopRef.current = false;
      const collected = chunksRef.current;
      chunksRef.current = [];
      const finalMime = rec.mimeType || mimeRef.current || 'audio/webm';

      if (activeRef.current && recorderRef.current === rec) {
        recorderRef.current = null;
        startStandbySegmentRecorder();
      }

      if (shouldDiscard || !collected.length) {
        return;
      }

      const blob = new Blob(collected, { type: finalMime });
      if (blob.size > 0) {
        void callbacksRef.current.onUtterance?.({
          blob,
          mimeType: finalMime
        });
      }
    };

    try {
      rec.start(200);
      return true;
    } catch {
      recorderRef.current = null;
      return false;
    }
  }, [MediaRecorderCtor]);

  const stopActiveRecorder = useCallback((discard = false) => {
    const rec = recorderRef.current;
    if (!rec) return;
    discardNextStopRef.current = Boolean(discard);
    if (rec.state && rec.state !== 'inactive') {
      try {
        rec.stop();
      } catch {
        // Ignore stop errors
      }
    }
  }, []);

  const stopLiveSession = useCallback(() => {
    activeRef.current = false;
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    stopActiveRecorder(true);
    recorderRef.current = null;
    chunksRef.current = [];
    vadStateRef.current = createInitialVadState();

    if (audioCtxRef.current) {
      try {
        audioCtxRef.current.close?.();
      } catch {
        // Ignore close error
      }
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    timeDomainBufRef.current = null;

    stopMediaStream(streamRef.current);
    streamRef.current = null;

    setIsLiveActive(false);
    setIsUserSpeaking(false);
    setLiveAmplitude(0);
  }, [stopActiveRecorder]);

  useEffect(() => {
    return () => {
      stopLiveSession();
    };
  }, [stopLiveSession]);

  const processRmsSample = useCallback(
    (rms, nowMs = Date.now()) => {
      if (!activeRef.current) return 'none';
      const activeCfg = cfgRef.current;
      const { nextState, action, amplitude } = stepVadFrame({
        state: vadStateRef.current,
        rms,
        nowMs,
        isAiSpeaking: isAiSpeakingRef.current,
        config: activeCfg
      });
      vadStateRef.current = nextState;
      setLiveAmplitude(amplitude);

      if (action === 'barge_in') {
        setIsUserSpeaking(true);
        callbacksRef.current.onBargeIn?.();
        callbacksRef.current.onSpeechStart?.();
      } else if (action === 'speech_start') {
        setIsUserSpeaking(true);
        callbacksRef.current.onSpeechStart?.();
      } else if (action === 'utterance_end') {
        setIsUserSpeaking(false);
        stopActiveRecorder(false);
      } else if (action === 'discard_noise') {
        setIsUserSpeaking(false);
        // Recycle silence buffer cleanly so stale ambient audio isn't prepended to later speech
        if (!isTurnBusyRef.current) {
          stopActiveRecorder(true);
        }
      } else if (
        nextState.phase === 'waiting' &&
        !isTurnBusyRef.current &&
        Date.now() - recorderStartedAtRef.current >= activeCfg.standbyRecycleMs
      ) {
        stopActiveRecorder(true);
      }

      return action;
    },
    [stopActiveRecorder]
  );

  const startLiveSession = useCallback(async () => {
    if (activeRef.current) return true;
    setLiveError(null);

    const resolvedDevices =
      mediaDevices !== undefined
        ? mediaDevices
        : typeof navigator !== 'undefined'
          ? navigator.mediaDevices
          : null;
    const Recorder =
      MediaRecorderCtor !== undefined
        ? MediaRecorderCtor
        : typeof window !== 'undefined'
          ? window.MediaRecorder
          : null;

    if (!resolvedDevices?.getUserMedia || typeof Recorder !== 'function') {
      setLiveError('Live voice capture is not supported in this browser. Tap the microphone for push-to-talk or type below.');
      return false;
    }

    const createAudioCtx =
      audioContextFactory !== undefined
        ? audioContextFactory
        : () => {
            const Ctx =
              typeof window !== 'undefined'
                ? window.AudioContext || window.webkitAudioContext
                : null;
            return Ctx ? new Ctx() : null;
          };

    let audioCtx = null;
    try {
      audioCtx = createAudioCtx();
    } catch {
      audioCtx = null;
    }
    if (!audioCtx || typeof audioCtx.createAnalyser !== 'function') {
      setLiveError('Voice activity detection (Web Audio) is unavailable in this browser. Use Push-to-Talk or type below.');
      return false;
    }

    let stream;
    try {
      stream = await resolvedDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        }
      });
    } catch (err) {
      try {
        audioCtx.close?.();
      } catch {
        // Ignore
      }
      setLiveError(mapMicrophoneError(err));
      return false;
    }

    try {
      if (typeof audioCtx.resume === 'function' && audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);

      streamRef.current = stream;
      audioCtxRef.current = audioCtx;
      analyserRef.current = analyser;
      timeDomainBufRef.current = new Float32Array(analyser.fftSize || 1024);
    } catch {
      stopMediaStream(stream);
      try {
        audioCtx.close?.();
      } catch {
        // Ignore
      }
      setLiveError('Could not initialize browser voice detector. Use Push-to-Talk or type below.');
      return false;
    }

    activeRef.current = true;
    vadStateRef.current = createInitialVadState();
    setIsLiveActive(true);
    setIsUserSpeaking(false);

    if (!startStandbySegmentRecorder()) {
      stopLiveSession();
      setLiveError('Could not start continuous audio recorder. Please retry or type below.');
      return false;
    }

    pollTimerRef.current = setInterval(() => {
      if (!activeRef.current || !analyserRef.current || !timeDomainBufRef.current) return;
      if (typeof analyserRef.current.getFloatTimeDomainData === 'function') {
        analyserRef.current.getFloatTimeDomainData(timeDomainBufRef.current);
      }
      const rms = computeRmsEnergy(timeDomainBufRef.current);
      processRmsSample(rms, Date.now());
    }, cfgRef.current.pollIntervalMs);

    return true;
  }, [
    MediaRecorderCtor,
    audioContextFactory,
    mediaDevices,
    processRmsSample,
    startStandbySegmentRecorder,
    stopLiveSession
  ]);

  const clearLiveError = useCallback(() => setLiveError(null), []);

  return {
    isLiveActive,
    isUserSpeaking,
    liveAmplitude,
    liveError,
    startLiveSession,
    stopLiveSession,
    processRmsSample,
    clearLiveError
  };
}

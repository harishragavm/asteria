import React, { useContext, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  BookmarkCheck,
  Check,
  Globe,
  MessageSquare,
  Mic,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Volume2,
  X
} from 'lucide-react';
import AuthContext from '../../context/AuthContext';
import AsteriaMascot from '../mascot/AsteriaMascot';
import CharacterViewer2D from './CharacterViewer2D';
import CharacterViewer3D from './CharacterViewer3D';
import ParkBenchStage from './ParkBenchStage';
import CinematicScenarioStage, { ScenarioBackdropArtwork } from './CinematicScenarioStage';
import ScenarioSelectorOverlay from './ScenarioSelectorOverlay';
import AuthenticatedConceptImage from './AuthenticatedConceptImage';
import RememberedNotesDrawer from './RememberedNotesDrawer';
import { formatRecordingDuration, useAudioRecorder } from '../../hooks/useAudioRecorder';
import { useContinuousVoiceSession } from '../../hooks/useContinuousVoiceSession';
import {
  createVoiceSession,
  interruptVoiceSession,
  streamCompanionMessage,
  submitVoiceTurn,
  synthesizeVoiceSpeech,
  transcribeVoiceAudio
} from '../../services/studioService';
import {
  getCinematicScenario,
  normalizeScenarioId,
  readCachedScenarioPreference,
  resolveScenarioPoseAsset,
  writeCachedScenarioPreference
} from '../../utils/cinematicScenarios';
import { partitionMemoryFactItems } from '../../utils/companionMemory';
import {
  readCachedIdentityPreference,
  resolveAiSpeakerRole,
  resolveTwoCharacterIdentity
} from '../../utils/twoCharacterIdentity';

/**
 * Shared Companion Conversation View.
 * Preserves conversationId, selected character (or default ASTERIA persona),
 * and active message history seamlessly across Two-Character Cinematic and Saved Companion modes.
 */
export default function CompanionConversationView({
  character = null,
  conversationId,
  messages = [],
  onMessagesChange,
  viewMode = 'message',
  onViewModeChange,
  language = null,
  compact = false,
  isSpeaking = false,
  animationState = 'idle',
  speechAmplitude = 0,
  expression = 'neutral',
  memoryFacts = [],
  memoryFactItems = [],
  isLoadingMemory = false,
  memoryError = null,
  onUpdateMemoryFact = null,
  onDeleteMemoryFact = null,
  onClearMemory = null,
  isClearingMemory = false,
  userId = null,
  identityState = undefined,
  conversationMode = undefined,
  cinematicExperience = false,
  scenarioId = undefined,
  onScenarioChange = undefined,
  chatRequester = streamCompanionMessage,
  transcriber = transcribeVoiceAudio,
  synthesizer = synthesizeVoiceSpeech,
  voiceSessionCreator = createVoiceSession,
  voiceTurnSubmitter = submitVoiceTurn,
  voiceSessionInterrupter = interruptVoiceSession,
  orchestrationEnabled = true,
  audioFactory = undefined,
  mediaDevices = undefined,
  MediaRecorderCtor = undefined,
  audioContextFactory = undefined,
  vadConfig = undefined,
  storageApi = undefined
}) {
  const authContext = useContext(AuthContext);
  const resolvedUserId = userId || authContext?.user?.id || character?.user_id || null;

  const [inputValue, setInputValue] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [lastDetectedLang, setLastDetectedLang] = useState(null);
  const [replyReaction, setReplyReaction] = useState({ expression: 'neutral', animationState: 'idle' });
  const [streamingText, setStreamingText] = useState(null);
  const [isNotesOpen, setIsNotesOpen] = useState(false);
  const [localScenarioId, setLocalScenarioId] = useState(() =>
    scenarioId ? normalizeScenarioId(scenarioId) : readCachedScenarioPreference(resolvedUserId, storageApi)
  );
  const [isScenarioPickerOpen, setIsScenarioPickerOpen] = useState(false);
  const [isTextInputOpen, setIsTextInputOpen] = useState(true);
  const [isHistoryPeekOpen, setIsHistoryPeekOpen] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [sttError, setSttError] = useState(null);
  const [voiceDraft, setVoiceDraft] = useState(null);
  const [isSynthesizing, setIsSynthesizing] = useState(false);
  const [isAudioPlaying, setIsAudioPlaying] = useState(false);
  const [activeAudioMsgKey, setActiveAudioMsgKey] = useState(null);
  const [ttsNotice, setTtsNotice] = useState(null);
  const [isInterruptedState, setIsInterruptedState] = useState(false);

  const pendingRequestRef = useRef(false);
  const messagesEndRef = useRef(null);
  const reactionTimerRef = useRef(null);
  const interruptedTimerRef = useRef(null);
  const streamAbortRef = useRef(null);
  const activeGenerationIdRef = useRef(0);
  const sttAbortRef = useRef(null);
  const sttGenRef = useRef(0);
  const vaniTurnAbortRef = useRef(null);
  const vaniTurnGenRef = useRef(0);
  const vaniSessionRef = useRef(null);
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const ttsAbortRef = useRef(null);
  const ttsGenRef = useRef(0);
  const audioRef = useRef(null);
  const audioUrlRef = useRef(null);
  const prevUserIdRef = useRef(resolvedUserId);
  const liveUtteranceHandlerRef = useRef(null);
  const liveBargeInHandlerRef = useRef(null);

  const useOrchestratedVoice = Boolean(
    orchestrationEnabled &&
      (voiceTurnSubmitter !== submitVoiceTurn || transcriber === transcribeVoiceAudio)
  );

  const recorder = useAudioRecorder({ mediaDevices, MediaRecorderCtor });
  const { isRecording, durationMs, micError, startRecording, stopRecording, cancelRecording, clearMicError } = recorder;
  const liveVoice = useContinuousVoiceSession({
    mediaDevices,
    MediaRecorderCtor,
    audioContextFactory,
    vadConfig,
    isAiSpeaking: Boolean(isSpeaking || isAudioPlaying || isSynthesizing),
    isTurnBusy: Boolean(isSending || isTranscribing || isSynthesizing),
    onBargeIn: () => liveBargeInHandlerRef.current?.(),
    onUtterance: (recorded) => liveUtteranceHandlerRef.current?.(recorded)
  });

  const effectiveIdentityState =
    identityState !== undefined && identityState !== null
      ? identityState
      : resolveTwoCharacterIdentity(readCachedIdentityPreference(resolvedUserId, storageApi));
  const effectiveConversationMode =
    conversationMode === 'two_character' && effectiveIdentityState?.configured
      ? 'two_character'
      : conversationMode === 'saved_companion' && character?.id
        ? 'saved_companion'
        : conversationMode === 'default'
          ? 'default'
          : character?.id
            ? 'saved_companion'
            : effectiveIdentityState?.configured
              ? 'two_character'
              : 'default';
  const aiSpeakerRole = resolveAiSpeakerRole(effectiveIdentityState, character, {
    conversationMode: effectiveConversationMode
  });
  const aiDisplayCharacter = aiSpeakerRole.character;
  const effectiveCharacterForChat = aiSpeakerRole.source === 'saved_companion' ? character : null;

  const isCharacterSelected = Boolean(aiSpeakerRole.source === 'saved_companion' && effectiveCharacterForChat?.id);
  const hasMemorySupport = isCharacterSelected || aiSpeakerRole.source === 'two_character_pair';
  const displayName =
    (isCharacterSelected ? effectiveCharacterForChat?.name : null) || aiDisplayCharacter?.label || 'ASTERIA';
  const activeLanguageLabel =
    language || (isCharacterSelected ? effectiveCharacterForChat?.language : null) || 'English • தமிழ் • Thanglish';
  const { totalCount: memoryNoteCount } = partitionMemoryFactItems(memoryFactItems, memoryFacts);
  const rawAuthName = String(authContext?.user?.name || '').trim();
  const friendlyFirstName =
    rawAuthName &&
    !['friend', 'member', 'user', 'asteria member'].includes(rawAuthName.toLowerCase())
      ? rawAuthName.split(/\s+/)[0].slice(0, 30)
      : null;
  const starterPrompts = [
    "Hey! How's your day going?",
    'Innaiku enna vishesham?',
    'Just wanted to chill and talk for a bit'
  ];

  useEffect(() => {
    if (prevUserIdRef.current !== resolvedUserId) {
      prevUserIdRef.current = resolvedUserId;
      if (!scenarioId) {
        setLocalScenarioId(readCachedScenarioPreference(resolvedUserId, storageApi));
      }
    }
  }, [resolvedUserId, storageApi, scenarioId]);

  const cleanupActiveAudio = () => {
    if (audioRef.current) {
      try {
        audioRef.current.onplay = null;
        audioRef.current.onended = null;
        audioRef.current.onerror = null;
        audioRef.current.pause?.();
      } catch {
        // Ignore audio cleanup issues
      }
      audioRef.current = null;
    }
    if (audioUrlRef.current && typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
      try {
        URL.revokeObjectURL(audioUrlRef.current);
      } catch {
        // Ignore URL revoke issues
      }
    }
    audioUrlRef.current = null;
  };

  const interruptActiveVoiceSession = ({ clearSession = false, keepalive = false } = {}) => {
    vaniTurnGenRef.current += 1;
    if (vaniTurnAbortRef.current) {
      vaniTurnAbortRef.current.abort();
      vaniTurnAbortRef.current = null;
    }
    const activeSess = vaniSessionRef.current;
    if (clearSession) {
      vaniSessionRef.current = null;
    }
    if (activeSess?.sessionId) {
      void Promise.resolve(
        voiceSessionInterrupter({
          sessionId: activeSess.sessionId,
          keepalive
        })
      ).catch(() => {});
    }
  };

  const stopVoicePlayback = ({ notifyInterrupt = true } = {}) => {
    const hadActiveTts = Boolean(audioRef.current || ttsAbortRef.current || isAudioPlaying || isSynthesizing);
    ttsGenRef.current += 1;
    if (ttsAbortRef.current) {
      ttsAbortRef.current.abort();
      ttsAbortRef.current = null;
    }
    cleanupActiveAudio();
    setIsSynthesizing(false);
    setIsAudioPlaying(false);
    setActiveAudioMsgKey(null);
    if (notifyInterrupt && hadActiveTts && vaniSessionRef.current?.sessionId) {
      interruptActiveVoiceSession({ clearSession: false });
    }
  };

  const clearInterruptedReaction = () => {
    if (interruptedTimerRef.current) {
      clearTimeout(interruptedTimerRef.current);
      interruptedTimerRef.current = null;
    }
    setIsInterruptedState((prev) => (prev ? false : prev));
  };

  const triggerInterruptedReaction = () => {
    if (interruptedTimerRef.current) {
      clearTimeout(interruptedTimerRef.current);
    }
    setIsInterruptedState(true);
    interruptedTimerRef.current = setTimeout(() => {
      setIsInterruptedState(false);
      interruptedTimerRef.current = null;
    }, 850);
  };

  useEffect(() => {
    activeGenerationIdRef.current += 1;
    sttGenRef.current += 1;
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
    if (sttAbortRef.current) {
      sttAbortRef.current.abort();
      sttAbortRef.current = null;
    }
    liveVoice.stopLiveSession();
    liveVoice.clearLiveError();
    interruptActiveVoiceSession({ clearSession: true, keepalive: true });
    stopVoicePlayback({ notifyInterrupt: false });
    setTtsNotice(null);
    cancelRecording();
    clearMicError();
    pendingRequestRef.current = false;
    setIsSending(false);
    setStreamingText(null);
    setChatError(null);
    setIsTranscribing(false);
    setSttError(null);
    setVoiceDraft(null);
    setLastDetectedLang(null);
    setReplyReaction((prev) =>
      prev.expression === 'neutral' && prev.animationState === 'idle'
        ? prev
        : { expression: 'neutral', animationState: 'idle' }
    );
    clearInterruptedReaction();
    setIsNotesOpen(false);
    if (reactionTimerRef.current) {
      clearTimeout(reactionTimerRef.current);
      reactionTimerRef.current = null;
    }
  }, [resolvedUserId, conversationId, effectiveCharacterForChat?.id, aiDisplayCharacter?.template_id, effectiveConversationMode, cancelRecording, clearMicError, liveVoice.stopLiveSession, liveVoice.clearLiveError]);

  useEffect(() => {
    return () => {
      activeGenerationIdRef.current += 1;
      sttGenRef.current += 1;
      ttsGenRef.current += 1;
      if (streamAbortRef.current) {
        streamAbortRef.current.abort();
        streamAbortRef.current = null;
      }
      if (sttAbortRef.current) {
        sttAbortRef.current.abort();
        sttAbortRef.current = null;
      }
      if (ttsAbortRef.current) {
        ttsAbortRef.current.abort();
        ttsAbortRef.current = null;
      }
      liveVoice.stopLiveSession();
      interruptActiveVoiceSession({ clearSession: true, keepalive: true });
      cleanupActiveAudio();
      if (reactionTimerRef.current) {
        clearTimeout(reactionTimerRef.current);
      }
      if (interruptedTimerRef.current) {
        clearTimeout(interruptedTimerRef.current);
      }
    };
  }, []);

  const useCinematicUi = Boolean(
    cinematicExperience && !compact && aiSpeakerRole.source === 'two_character_pair'
  );

  useEffect(() => {
    if (!useCinematicUi && messagesEndRef.current?.scrollIntoView) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages.length, useCinematicUi, isSending, streamingText]);

  const handleSetViewMode = (nextMode) => {
    onViewModeChange?.(nextMode);
  };

  const getMessageKey = (msg, idx) => msg?.id || `${idx}:${msg?.role || 'assistant'}`;

  const handleCancelStream = () => {
    activeGenerationIdRef.current += 1;
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
    pendingRequestRef.current = false;
    setIsSending(false);
    setStreamingText(null);
  };

  const playAudioBlob = async (audioBlob, { messageKey = null, ttsGen = null, meta = {} } = {}) => {
    const activeGen = ttsGen ?? ttsGenRef.current;
    if (!audioBlob) {
      return false;
    }

    const objectUrl =
      typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function'
        ? URL.createObjectURL(audioBlob)
        : null;
    audioUrlRef.current = objectUrl;

    const audio = audioFactory
      ? audioFactory(objectUrl, meta)
      : typeof Audio !== 'undefined' && objectUrl
        ? new Audio(objectUrl)
        : null;

    if (!audio) {
      cleanupActiveAudio();
      setActiveAudioMsgKey(null);
      setTtsNotice('Audio was generated, but browser audio playback is unavailable here.');
      return false;
    }

    audioRef.current = audio;
    setActiveAudioMsgKey(messageKey || null);
    audio.onplay = () => {
      if (ttsGenRef.current !== activeGen) return;
      setIsAudioPlaying(true);
    };
    audio.onended = () => {
      if (ttsGenRef.current !== activeGen) return;
      cleanupActiveAudio();
      setIsAudioPlaying(false);
      setActiveAudioMsgKey(null);
    };
    audio.onerror = () => {
      if (ttsGenRef.current !== activeGen) return;
      cleanupActiveAudio();
      setIsAudioPlaying(false);
      setActiveAudioMsgKey(null);
      setTtsNotice('Generated WAV audio could not be played in this browser.');
    };

    try {
      setIsAudioPlaying(true);
      await audio.play?.();
    } catch {
      cleanupActiveAudio();
      setIsAudioPlaying(false);
      setActiveAudioMsgKey(null);
      setTtsNotice('Tap Listen on the reply to play generated speech.');
      return false;
    }

    return true;
  };

  const playReplyWithIndicF5 = async ({ text, messageKey, language: replyLang = null }) => {
    const cleanText = String(text || '').trim();
    if (!cleanText) return false;

    stopVoicePlayback({ notifyInterrupt: false });
    setTtsNotice(null);

    const ttsGen = ++ttsGenRef.current;
    const controller = new AbortController();
    ttsAbortRef.current = controller;
    setIsSynthesizing(true);
    setActiveAudioMsgKey(messageKey || null);

    try {
      const res = await synthesizer({
        text: cleanText,
        characterId: effectiveCharacterForChat?.id || null,
        conversationMode: aiSpeakerRole.conversationMode,
        language: replyLang || language || (isCharacterSelected ? effectiveCharacterForChat?.language : null),
        signal: controller.signal
      });

      if (ttsGenRef.current !== ttsGen || res?.cancelled) {
        return false;
      }

      if (!res?.success || !res.audioBlob) {
        setActiveAudioMsgKey(null);
        setTtsNotice(
          res?.error || 'IndicF5 speech synthesis is currently unavailable. Your AI text response remains available.'
        );
        return false;
      }

      return await playAudioBlob(res.audioBlob, { messageKey, ttsGen, meta: res });
    } catch {
      if (ttsGenRef.current === ttsGen) {
        setActiveAudioMsgKey(null);
        setTtsNotice('Unable to reach IndicF5 speech service. Your AI text response remains available.');
      }
      return false;
    } finally {
      if (ttsGenRef.current === ttsGen) {
        if (ttsAbortRef.current === controller) {
          ttsAbortRef.current = null;
        }
        setIsSynthesizing(false);
      }
    }
  };

  const applyAssistantReaction = (expressionValue, animationValue) => {
    const nextExpr = expressionValue || 'neutral';
    const nextAnim = animationValue || (nextExpr !== 'neutral' ? nextExpr : 'idle');
    if (reactionTimerRef.current) {
      clearTimeout(reactionTimerRef.current);
      reactionTimerRef.current = null;
    }
    if (nextAnim !== 'idle' || nextExpr !== 'neutral') {
      setReplyReaction({ expression: nextExpr, animationState: nextAnim });
      reactionTimerRef.current = setTimeout(() => {
        setReplyReaction((prev) =>
      prev.expression === 'neutral' && prev.animationState === 'idle'
        ? prev
        : { expression: 'neutral', animationState: 'idle' }
    );
        reactionTimerRef.current = null;
      }, 3500);
    }
  };

  const submitUserMessage = async (rawText, { clearInput = false, fromVoice = false } = {}) => {
    const userText = String(rawText || '').trim();
    if (!userText || pendingRequestRef.current || isSending) return false;

    const genId = activeGenerationIdRef.current + 1;
    activeGenerationIdRef.current = genId;
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
    }
    const controller = new AbortController();
    streamAbortRef.current = controller;

    stopVoicePlayback({ notifyInterrupt: false });
    setTtsNotice(null);

    pendingRequestRef.current = true;
    setIsSending(true);
    setStreamingText('');
    setChatError(null);

    const priorHistory = Array.isArray(messages) ? [...messages] : [];
    const optimisticHistory = [...priorHistory, { role: 'user', content: userText }];
    onMessagesChange?.(optimisticHistory);
    if (clearInput) {
      setInputValue('');
    }

    try {
      const res = await chatRequester({
        message: userText,
        history: priorHistory.slice(-12),
        conversationId,
        character: effectiveCharacterForChat,
        language,
        conversationMode: aiSpeakerRole.conversationMode,
        signal: controller.signal,
        onStart: (meta) => {
          if (activeGenerationIdRef.current !== genId) return;
          if (meta?.language) {
            setLastDetectedLang(meta.language);
          }
        },
        onDelta: (chunk) => {
          if (activeGenerationIdRef.current !== genId) return;
          const piece = typeof chunk?.text === 'string' ? chunk.text : '';
          if (piece) {
            setStreamingText((prev) => `${prev || ''}${piece}`);
          }
        }
      });

      if (activeGenerationIdRef.current !== genId || res.cancelled) {
        return false;
      }

      if (res.success && res.data?.reply) {
        const msgKey = res.data.message_id || `${optimisticHistory.length}:assistant:${genId}`;
        const replyTurn = {
          id: msgKey,
          role: 'assistant',
          content: res.data.reply,
          language: res.data.language || null,
          expression: res.data.expression || null
        };
        if (res.data.language) {
          setLastDetectedLang(res.data.language);
        }
        applyAssistantReaction(res.data.expression, res.data.animation_state);
        setStreamingText(null);
        onMessagesChange?.([...optimisticHistory, replyTurn]);
        if (fromVoice) {
          void playReplyWithIndicF5({
            text: res.data.reply,
            messageKey: msgKey,
            language: res.data.language || language
          });
        }
        return true;
      } else {
        setStreamingText(null);
        setChatError(
          res.error || 'AI conversation service is currently unavailable. Please try again.'
        );
        return false;
      }
    } catch {
      if (activeGenerationIdRef.current === genId) {
        setStreamingText(null);
        setChatError('Unable to reach the AI conversation service. Please verify backend connectivity.');
      }
      return false;
    } finally {
      if (activeGenerationIdRef.current === genId) {
        if (streamAbortRef.current === controller) {
          streamAbortRef.current = null;
        }
        pendingRequestRef.current = false;
        setIsSending(false);
        setStreamingText(null);
      }
    }
  };

  const handleSendText = async (e) => {
    e?.preventDefault();
    await submitUserMessage(inputValue, { clearInput: true });
  };

  const isOrchestrationUnavailableResult = (res) => {
    const code = String(res?.code || '').trim().toLowerCase();
    return (
      res?.status === 404 ||
      res?.status === 405 ||
      res?.status === 501 ||
      code === 'network_error' ||
      code === 'orchestration_unavailable' ||
      code === 'vani_session_not_found'
    );
  };

  const transcribeCapturedAudio = async (recorded, { autoSubmit = false } = {}) => {
    if (!recorded?.blob || recorded.blob.size === 0) {
      setSttError('Recorded audio was empty. Please speak clearly and try again.');
      return false;
    }

    const gen = ++sttGenRef.current;
    if (sttAbortRef.current) {
      sttAbortRef.current.abort();
    }
    const controller = new AbortController();
    sttAbortRef.current = controller;

    setIsTranscribing(true);
    setSttError(null);

    try {
      const langHint = language || (isCharacterSelected ? effectiveCharacterForChat?.language : null);
      const res = await transcriber({
        audioBlob: recorded.blob,
        mimeType: recorded.mimeType,
        language: langHint,
        signal: controller.signal
      });
      if (sttGenRef.current !== gen || res?.cancelled) {
        return false;
      }
      if (res?.success && res.text) {
        if (autoSubmit) {
          setIsTranscribing(false);
          if (res.language) {
            setLastDetectedLang(res.language);
          }
          return await submitUserMessage(res.text, { fromVoice: true });
        }
        setVoiceDraft({
          text: res.text,
          language: res.language || null,
          languageProbability: res.languageProbability ?? null,
          codeSwitchSpans: Array.isArray(res.codeSwitchSpans) ? res.codeSwitchSpans : []
        });
        return true;
      }
      setSttError(res?.error || 'Speech recognition could not transcribe audio. Please retry or type below.');
      return false;
    } catch {
      if (sttGenRef.current === gen) {
        setSttError('Unable to reach speech recognition service. Please verify backend connectivity or type below.');
      }
      return false;
    } finally {
      if (sttGenRef.current === gen) {
        if (sttAbortRef.current === controller) {
          sttAbortRef.current = null;
        }
        setIsTranscribing(false);
      }
    }
  };

  const runOrchestratedVoiceTurn = async (recorded, { autoSubmitOnFallback = false } = {}) => {
    if (!recorded?.blob || recorded.blob.size === 0) {
      setSttError('Recorded audio was empty. Please speak clearly and try again.');
      return false;
    }

    const turnGen = ++vaniTurnGenRef.current;
    if (vaniTurnAbortRef.current) {
      vaniTurnAbortRef.current.abort();
    }
    const controller = new AbortController();
    vaniTurnAbortRef.current = controller;

    setIsTranscribing(true);
    setSttError(null);
    setChatError(null);
    setTtsNotice(null);

    const langHint = language || (isCharacterSelected ? effectiveCharacterForChat?.language : null);
    const scopeKey = {
      userId: resolvedUserId || null,
      characterId: effectiveCharacterForChat?.id || null,
      conversationMode: aiSpeakerRole.conversationMode,
      conversationId: conversationId || null
    };

    try {
      let activeSession = vaniSessionRef.current;
      const scopeMatches =
        activeSession &&
        activeSession.sessionId &&
        activeSession.userId === scopeKey.userId &&
        activeSession.characterId === scopeKey.characterId &&
        activeSession.conversationMode === scopeKey.conversationMode &&
        activeSession.baseConversationId === scopeKey.conversationId;

      if (!scopeMatches) {
        const sessRes = await voiceSessionCreator({
          characterId: scopeKey.characterId,
          conversationMode: scopeKey.conversationMode,
          conversationId: scopeKey.conversationId,
          language: langHint,
          codeSwitchDetection: true,
          signal: controller.signal
        });
        if (vaniTurnGenRef.current !== turnGen || sessRes?.cancelled) {
          return false;
        }
        if (!sessRes?.success || !sessRes?.sessionId) {
          if (isOrchestrationUnavailableResult(sessRes)) {
            setIsTranscribing(false);
            return await transcribeCapturedAudio(recorded, { autoSubmit: autoSubmitOnFallback });
          }
          setSttError(sessRes?.error || 'Could not initialize voice session. Please retry or type below.');
          return false;
        }
        activeSession = {
          sessionId: sessRes.sessionId,
          userId: scopeKey.userId,
          characterId: scopeKey.characterId,
          conversationMode: scopeKey.conversationMode,
          baseConversationId: scopeKey.conversationId,
          conversationId: scopeKey.conversationId
        };
        vaniSessionRef.current = activeSession;
      }

      const turnRes = await voiceTurnSubmitter({
        audioBlob: recorded.blob,
        mimeType: recorded.mimeType,
        sessionId: activeSession.sessionId,
        conversationId: activeSession.conversationId || scopeKey.conversationId,
        characterId: scopeKey.characterId,
        conversationMode: scopeKey.conversationMode,
        language: langHint,
        synthesizeAudio: true,
        signal: controller.signal
      });

      if (vaniTurnGenRef.current !== turnGen || turnRes?.cancelled) {
        return false;
      }

      if (!turnRes?.success) {
        if (isOrchestrationUnavailableResult(turnRes)) {
          vaniSessionRef.current = null;
          setIsTranscribing(false);
          return await transcribeCapturedAudio(recorded, { autoSubmit: autoSubmitOnFallback });
        }
        setSttError(turnRes?.error || 'Voice conversation could not be processed. Please retry or type below.');
        return false;
      }

      const transcriptText = String(turnRes.transcript?.text || '').trim();
      if (!transcriptText) {
        setSttError('No speech could be recognized in that clip. Try speaking closer to the mic or type below.');
        return false;
      }

      if (turnRes.sessionId) {
        vaniSessionRef.current = {
          ...activeSession,
          sessionId: turnRes.sessionId,
          conversationId: turnRes.reply?.conversationId || activeSession.conversationId
        };
      }

      const priorHistory = Array.isArray(messagesRef.current) ? [...messagesRef.current] : [];
      const userTurn = {
        role: 'user',
        content: transcriptText,
        codeSwitchSpans: Array.isArray(turnRes.transcript?.codeSwitchSpans)
          ? turnRes.transcript.codeSwitchSpans
          : []
      };

      const replyText = String(turnRes.reply?.text || '').trim();
      const msgKey = turnRes.reply?.messageId || `${priorHistory.length + 1}:assistant:${turnGen}`;
      const nextMessages = replyText
        ? [
            ...priorHistory,
            userTurn,
            {
              id: msgKey,
              role: 'assistant',
              content: replyText,
              language: turnRes.reply?.language || null,
              expression: turnRes.reply?.expression || null
            }
          ]
        : [...priorHistory, userTurn];

      const detectedLang = turnRes.reply?.language || turnRes.transcript?.language || null;
      if (detectedLang) {
        setLastDetectedLang(detectedLang);
      }
      clearInterruptedReaction();
      applyAssistantReaction(turnRes.reply?.expression, turnRes.reply?.animationState);
      onMessagesChange?.(nextMessages);

      if (turnRes.tts?.available && turnRes.tts?.audioBlob) {
        const ttsGen = ++ttsGenRef.current;
        await playAudioBlob(turnRes.tts.audioBlob, { messageKey: msgKey, ttsGen, meta: turnRes.tts });
      } else if (turnRes.tts?.notice) {
        setTtsNotice(turnRes.tts.notice);
      }

      return true;
    } catch {
      if (vaniTurnGenRef.current === turnGen) {
        setIsTranscribing(false);
        return await transcribeCapturedAudio(recorded, { autoSubmit: autoSubmitOnFallback });
      }
      return false;
    } finally {
      if (vaniTurnGenRef.current === turnGen) {
        if (vaniTurnAbortRef.current === controller) {
          vaniTurnAbortRef.current = null;
        }
        setIsTranscribing(false);
      }
    }
  };

  liveBargeInHandlerRef.current = () => {
    const hadPlaybackOrTurn = Boolean(
      audioRef.current || isAudioPlaying || isSynthesizing || isSending || isTranscribing
    );
    stopVoicePlayback({ notifyInterrupt: true });
    if (isSending || streamAbortRef.current) {
      handleCancelStream();
    }
    if (vaniSessionRef.current?.sessionId) {
      interruptActiveVoiceSession({ clearSession: false });
    }
    if (hadPlaybackOrTurn) {
      triggerInterruptedReaction();
    }
  };

  liveUtteranceHandlerRef.current = (recorded) => {
    clearInterruptedReaction();
    if (useOrchestratedVoice) {
      void runOrchestratedVoiceTurn(recorded, { autoSubmitOnFallback: true });
    } else {
      void transcribeCapturedAudio(recorded, { autoSubmit: true });
    }
  };

  const handleToggleLiveVoice = async () => {
    clearMicError();
    liveVoice.clearLiveError();
    setSttError(null);

    if (liveVoice.isLiveActive) {
      liveVoice.stopLiveSession();
      stopVoicePlayback({ notifyInterrupt: true });
      interruptActiveVoiceSession({ clearSession: true, keepalive: true });
      clearInterruptedReaction();
      return;
    }

    if (isRecording) {
      cancelRecording();
    }
    stopVoicePlayback({ notifyInterrupt: true });
    setVoiceDraft(null);

    if (useOrchestratedVoice && !vaniSessionRef.current?.sessionId) {
      const langHint = language || (isCharacterSelected ? effectiveCharacterForChat?.language : null);
      const sessRes = await voiceSessionCreator({
        characterId: effectiveCharacterForChat?.id || null,
        conversationMode: aiSpeakerRole.conversationMode,
        conversationId: conversationId || null,
        language: langHint,
        codeSwitchDetection: true
      });
      if (sessRes?.success && sessRes?.sessionId) {
        vaniSessionRef.current = {
          sessionId: sessRes.sessionId,
          userId: resolvedUserId || null,
          characterId: effectiveCharacterForChat?.id || null,
          conversationMode: aiSpeakerRole.conversationMode,
          baseConversationId: conversationId || null,
          conversationId: conversationId || null
        };
      } else if (sessRes && !isOrchestrationUnavailableResult(sessRes)) {
        setSttError(sessRes.error || 'Could not start live voice session.');
        return;
      }
    }

    await liveVoice.startLiveSession();
  };

  const handleCapturedVoiceAudio = async (recorded) => {
    if (useOrchestratedVoice) {
      return await runOrchestratedVoiceTurn(recorded);
    }
    return await transcribeCapturedAudio(recorded);
  };

  const handleToggleMicRecording = async () => {
    if (isSending || isTranscribing || liveVoice.isLiveActive) return;
    clearMicError();
    setSttError(null);

    if (isRecording) {
      const recorded = await stopRecording();
      if (recorded) {
        await handleCapturedVoiceAudio(recorded);
      }
      return;
    }

    stopVoicePlayback({ notifyInterrupt: true });
    setVoiceDraft(null);
    await startRecording({
      onAutoStop: (recorded) => {
        void handleCapturedVoiceAudio(recorded);
      }
    });
  };

  const handleCancelVoiceCapture = () => {
    sttGenRef.current += 1;
    if (sttAbortRef.current) {
      sttAbortRef.current.abort();
      sttAbortRef.current = null;
    }
    interruptActiveVoiceSession({ clearSession: false });
    if (liveVoice.isLiveActive) {
      liveVoice.stopLiveSession();
      liveVoice.clearLiveError();
    }
    cancelRecording();
    clearMicError();
    clearInterruptedReaction();
    setIsTranscribing(false);
    setSttError(null);
  };

  const handleConfirmVoiceDraft = async (e) => {
    e?.preventDefault();
    const cleanText = String(voiceDraft?.text || '').trim();
    if (!cleanText || isSending || pendingRequestRef.current) return;
    setVoiceDraft(null);
    await submitUserMessage(cleanText, { fromVoice: true });
  };

  const activeVoiceError = micError || liveVoice.liveError || sttError;
  const effectiveIsSpeaking = Boolean(isSpeaking || isAudioPlaying);
  const resolvedExpression = expression !== 'neutral' ? expression : replyReaction.expression;
  const resolvedAnimState =
    animationState !== 'idle'
      ? animationState
      : effectiveIsSpeaking
        ? 'speaking'
        : isInterruptedState && !isSending && !isTranscribing && !isSynthesizing
          ? 'interrupted'
          : isSending || isTranscribing || isSynthesizing
            ? 'thinking'
            : isRecording || liveVoice.isLiveActive
              ? 'listening'
              : replyReaction.animationState;
  const resolvedSpeechAmplitude =
    speechAmplitude > 0
      ? speechAmplitude
      : liveVoice.isLiveActive
        ? liveVoice.liveAmplitude
        : 0;

  const renderVisualAnchor = () => {
    if (isCharacterSelected && effectiveCharacterForChat?.model_url) {
      return (
        <div style={{ width: '100%', height: compact ? 280 : 340, minHeight: 240 }}>
          <CharacterViewer3D
            modelUrl={effectiveCharacterForChat.model_url}
            characterName={displayName}
            isSpeaking={effectiveIsSpeaking}
            animationState={resolvedAnimState}
            speechAmplitude={resolvedSpeechAmplitude}
            expression={resolvedExpression}
            height="100%"
          />
        </div>
      );
    }

    const parkUserAvatar =
      aiSpeakerRole.source === 'two_character_pair' && effectiveIdentityState?.configured
        ? effectiveIdentityState.userAvatar
        : null;
    const isRenderable2DCompanion =
      Boolean(isCharacterSelected && effectiveCharacterForChat?.character_type === '2d' && effectiveCharacterForChat?.image_url) ||
      Boolean(aiDisplayCharacter?.image_url);

    if (isRenderable2DCompanion) {
      return (
        <ParkBenchStage
          userAvatar={parkUserAvatar}
          aiCompanionLabel={aiDisplayCharacter?.name || aiDisplayCharacter?.label || displayName}
          isAiSpeaking={effectiveIsSpeaking}
          aiAnimationState={resolvedAnimState}
          height={compact ? '260px' : '320px'}
          compact={compact}
        >
          <CharacterViewer2D
            character={aiDisplayCharacter}
            isSpeaking={effectiveIsSpeaking}
            animationState={resolvedAnimState}
            speechAmplitude={resolvedSpeechAmplitude}
            expression={resolvedExpression}
            height="100%"
            compact={compact}
            embedded={true}
            showMetadataBadge={true}
          />
        </ParkBenchStage>
      );
    }

    if (isCharacterSelected && effectiveCharacterForChat?.concept_preview_url) {
      return (
        <div
          style={{
            width: '100%',
            height: compact ? 260 : 320,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            background: '#F7F6F2',
            borderRadius: '14px',
            border: '1px solid var(--color-border)',
            padding: '0.75rem',
            overflow: 'hidden'
          }}
        >
          <AuthenticatedConceptImage
            src={effectiveCharacterForChat.concept_preview_url}
            alt={`${displayName} concept`}
            style={{ width: '100%', maxHeight: '100%', objectFit: 'contain', borderRadius: '10px' }}
          />
        </div>
      );
    }

    return (
      <div className="companion-mascot-stage">
        <AsteriaMascot
          page="dashboard"
          variant="companion"
          mood={isSending ? 'observing' : 'welcome'}
          speechText={
            messages.length > 0
              ? `Continuing chat with ${displayName}`
              : "Hi, I'm ASTERIA. Talk or message anytime."
          }
        />
      </div>
    );
  };

  const lastAssistantTurn = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i]?.role === 'assistant') {
        return messages[i];
      }
    }
    return null;
  })();
  const lastUserTurn = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i]?.role === 'user') {
        return messages[i];
      }
    }
    return null;
  })();

  const activeScenarioId = normalizeScenarioId(scenarioId ?? localScenarioId);
  const activeScenario = getCinematicScenario(activeScenarioId);

  const handleSelectScenario = (nextId) => {
    const cleanId = normalizeScenarioId(nextId);
    setLocalScenarioId(cleanId);
    writeCachedScenarioPreference(resolvedUserId, cleanId, storageApi);
    onScenarioChange?.(cleanId);
    setIsScenarioPickerOpen(false);
  };

  const notesDrawer = hasMemorySupport ? (
    <RememberedNotesDrawer
      isOpen={isNotesOpen}
      onClose={() => setIsNotesOpen(false)}
      characterName={displayName}
      factItems={memoryFactItems}
      fallbackFacts={memoryFacts}
      messagesCount={messages.length}
      isLoading={isLoadingMemory}
      memoryError={memoryError}
      onUpdateFact={onUpdateMemoryFact}
      onDeleteFact={onDeleteMemoryFact}
      onClearAllMemory={onClearMemory}
      isClearingMemory={isClearingMemory}
    />
  ) : null;

  const renderNotesTrigger = (compactLabel = false) => {
    if (!hasMemorySupport) return null;
    return (
      <button
        type="button"
        className="memory-notes-trigger-btn"
        onClick={() => setIsNotesOpen(true)}
        aria-label={`Open Remembered Notes drawer (${memoryNoteCount} notes)`}
        aria-expanded={isNotesOpen}
        aria-haspopup="dialog"
      >
        <BookmarkCheck size={13} aria-hidden="true" />
        <span>
          {!compactLabel && <span className="memory-notes-trigger-label-full">Remembered </span>}
          Notes ({memoryNoteCount})
        </span>
      </button>
    );
  };

  const renderMicButton = () => (
    <button
      type="button"
      className={`studio-mic-btn ${isRecording ? 'studio-mic-btn--active' : ''}`}
      onClick={handleToggleMicRecording}
      disabled={isSending || isTranscribing || liveVoice.isLiveActive}
      aria-label={isRecording ? 'Stop voice recording' : 'Start voice recording'}
      aria-pressed={isRecording}
      title={isRecording ? 'Stop recording and transcribe' : 'Record voice message'}
    >
      {isRecording ? <Square size={14} aria-hidden="true" /> : <Mic size={16} aria-hidden="true" />}
    </button>
  );

  const renderLiveVoiceButton = (isCinematicDock = false) => (
    <button
      type="button"
      className={
        isCinematicDock
          ? `cinema-dock-btn ${liveVoice.isLiveActive ? 'cinema-dock-btn--active' : ''}`
          : `btn ${liveVoice.isLiveActive ? 'btn--primary' : 'btn--secondary'} voice-action-chip`
      }
      onClick={handleToggleLiveVoice}
      aria-pressed={liveVoice.isLiveActive}
      aria-label={liveVoice.isLiveActive ? 'Stop live voice conversation' : 'Start live voice conversation'}
      title={liveVoice.isLiveActive ? 'End continuous voice conversation' : 'Start continuous hands-free voice conversation'}
    >
      {liveVoice.isLiveActive ? <Square size={isCinematicDock ? 12 : 11} aria-hidden="true" /> : <Mic size={isCinematicDock ? 14 : 12} aria-hidden="true" />}
      <span>{liveVoice.isLiveActive ? 'End Live' : 'Live Voice'}</span>
    </button>
  );

  const hasVoicePanel = Boolean(
    liveVoice.isLiveActive ||
      isRecording ||
      isTranscribing ||
      isSynthesizing ||
      isAudioPlaying ||
      activeVoiceError ||
      ttsNotice ||
      voiceDraft
  );

  const renderVoiceBridgePanel = () => {
    if (!hasVoicePanel) return null;

    return (
      <div className="voice-bridge-panel">
        {liveVoice.isLiveActive && (
          <div className="voice-bridge-status" role="status" aria-live="polite">
            <span style={{ fontWeight: 600 }}>
              {liveVoice.isUserSpeaking
                ? 'Live Voice: Listening to you...'
                : isAudioPlaying
                  ? `Live Voice: ${displayName} speaking (speak to interrupt)`
                  : isTranscribing || isSending || isSynthesizing
                    ? 'Live Voice: Responding...'
                    : isInterruptedState
                      ? 'Live Voice: Interrupted, listening...'
                      : 'Live Voice active — speak naturally'}
            </span>
            <button
              type="button"
              className="btn btn--secondary voice-action-chip"
              onClick={handleToggleLiveVoice}
              aria-label="Stop live voice conversation"
            >
              <Square size={11} aria-hidden="true" />
              <span>End Live</span>
            </button>
          </div>
        )}
        {isRecording && (
          <div className="voice-bridge-status" role="status" aria-live="polite">
            <span style={{ fontWeight: 600 }}>
              Recording audio ({formatRecordingDuration(durationMs)})
            </span>
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button
                type="button"
                className="btn btn--secondary voice-action-chip"
                onClick={handleCancelVoiceCapture}
              >
                <X size={12} aria-hidden="true" />
                <span>Cancel</span>
              </button>
              <button
                type="button"
                className="btn btn--primary voice-action-chip"
                onClick={handleToggleMicRecording}
              >
                <Square size={11} aria-hidden="true" />
                <span>Stop & Transcribe</span>
              </button>
            </div>
          </div>
        )}

        {isTranscribing && (
          <div className="voice-bridge-status" role="status" aria-live="polite">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <div className="btn__spinner" style={{ width: 13, height: 13, borderTopColor: '#384632' }} />
              <span>Transcribing speech...</span>
            </div>
            <button
              type="button"
              className="btn btn--secondary voice-action-chip"
              onClick={handleCancelVoiceCapture}
            >
              Cancel
            </button>
          </div>
        )}

        {(isSynthesizing || isAudioPlaying) && (
          <div className="voice-bridge-status" role="status" aria-live="polite">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Volume2 size={14} color="#384632" aria-hidden="true" />
              <span>
                {isSynthesizing
                  ? `Generating speech with IndicF5...`
                  : `${displayName} speaking...`}
              </span>
            </div>
            <button
              type="button"
              className="btn btn--secondary voice-action-chip"
              onClick={stopVoicePlayback}
              aria-label="Stop audio playback"
            >
              <Square size={11} aria-hidden="true" />
              <span>Stop</span>
            </button>
          </div>
        )}

        {activeVoiceError && (
          <div className="voice-bridge-error" role="alert">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
              <AlertCircle size={15} color="#B84A3A" style={{ flexShrink: 0 }} />
              <span>{activeVoiceError}</span>
            </div>
            <button
              type="button"
              className="btn btn--secondary voice-action-chip"
              onClick={handleCancelVoiceCapture}
            >
              Dismiss
            </button>
          </div>
        )}

        {ttsNotice && (
          <div className="voice-bridge-status" role="status" aria-live="polite">
            <span style={{ color: '#55564E' }}>{ttsNotice}</span>
            <button
              type="button"
              className="btn btn--secondary voice-action-chip"
              onClick={() => setTtsNotice(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {voiceDraft && (
          <form onSubmit={handleConfirmVoiceDraft} className="voice-transcript-box">
            <div className="voice-transcript-box__header">
              <strong>Review Voice Transcript</strong>
              {voiceDraft.language && (
                <span className="memory-note-badge">
                  {voiceDraft.language}
                  {typeof voiceDraft.languageProbability === 'number'
                    ? ` (${Math.round(voiceDraft.languageProbability * 100)}%)`
                    : ''}
                </span>
              )}
            </div>
            <textarea
              className="voice-transcript-box__textarea"
              value={voiceDraft.text}
              onChange={(e) =>
                setVoiceDraft((prev) => (prev ? { ...prev, text: e.target.value } : prev))
              }
              rows={2}
              maxLength={2000}
              disabled={isSending}
              aria-label="Edit voice transcript"
            />
            <div className="voice-transcript-box__actions">
              <button
                type="button"
                className="btn btn--secondary voice-action-chip"
                onClick={() => setVoiceDraft(null)}
                disabled={isSending}
              >
                <X size={12} aria-hidden="true" />
                <span>Discard</span>
              </button>
              <button
                type="button"
                className="btn btn--secondary voice-action-chip"
                onClick={() => {
                  setVoiceDraft(null);
                  handleToggleMicRecording();
                }}
                disabled={isSending}
              >
                <RotateCcw size={12} aria-hidden="true" />
                <span>Re-record</span>
              </button>
              <button
                type="submit"
                className="btn btn--primary voice-action-chip"
                disabled={!voiceDraft.text?.trim() || isSending}
              >
                <Check size={12} aria-hidden="true" />
                <span>{isSending ? 'Sending...' : 'Send Message'}</span>
              </button>
            </div>
          </form>
        )}
      </div>
    );
  };

  if (useCinematicUi) {
    const statusCaption = isInterruptedState
      ? 'Interrupted — Listening...'
      : isRecording || (liveVoice.isLiveActive && liveVoice.isUserSpeaking)
        ? 'Listening...'
        : isTranscribing
          ? 'Thinking...'
          : isSynthesizing
            ? 'Generating Voice...'
            : isAudioPlaying
              ? `${displayName} Speaking...`
              : isSending
                ? 'Thinking...'
                : liveVoice.isLiveActive
                  ? 'Live Voice Listening...'
                  : chatError || activeVoiceError
                    ? 'Connection Attention'
                    : 'Ready to Chat';

    const starterOverlay =
      messages.length === 0 && !isSending ? (
        <div className="cinema-starters-overlay" role="region" aria-label="Conversation starters">
          <div style={{ fontSize: '0.82rem', fontWeight: 600, color: '#F8F9F5' }}>
            {friendlyFirstName
              ? `${friendlyFirstName}, say hi to ${displayName} in ${activeScenario.title}`
              : `Start a natural chat with ${displayName}`}
          </div>
          <div style={{ fontSize: '0.72rem', color: 'rgba(240, 244, 236, 0.8)', marginTop: '0.15rem' }}>
            {activeScenario.mood}
          </div>
          <div className="cinema-starters-overlay__chips" role="group" aria-label="Conversation starter suggestions">
            {starterPrompts.map((starter) => (
              <button
                key={starter}
                type="button"
                className="cinema-starter-btn"
                onClick={() => submitUserMessage(starter)}
              >
                {starter}
              </button>
            ))}
          </div>
        </div>
      ) : null;

    return (
      <div className="cinema-shell" data-cinematic-mode="true" data-scenario-id={activeScenario.id}>
        {/* Full-Viewport Anime Scenario Artwork Backdrop */}
        <div className="cinema-backdrop">
          <ScenarioBackdropArtwork scenarioId={activeScenario.id} thumbnail={false} />
          <div className="cinema-backdrop__vignette" />
        </div>

        {/* Minimal Floating Top Bar */}
        <div className="cinema-topbar">
          <div className="cinema-topbar__group">
            <button
              type="button"
              className={`cinema-pill ${isScenarioPickerOpen ? 'cinema-pill--active' : ''}`}
              onClick={() => setIsScenarioPickerOpen((prev) => !prev)}
              aria-expanded={isScenarioPickerOpen}
              aria-label={`Choose scenario (current: ${activeScenario.title})`}
            >
              <Sparkles size={13} aria-hidden="true" />
              <span>Scenario: {activeScenario.title}</span>
            </button>
            <span className="cinema-pill cinema-pill--static">
              <Globe size={13} aria-hidden="true" />
              <span>{lastDetectedLang || activeLanguageLabel}</span>
            </span>
          </div>

          <div className="cinema-topbar__group">
            <span className="cinema-pill cinema-pill--static">
              <span>Two-Character Mode • {displayName}</span>
            </span>
            {hasMemorySupport && (
              <button
                type="button"
                className="cinema-pill"
                onClick={() => setIsNotesOpen(true)}
                aria-label={`Open Remembered Notes drawer (${memoryNoteCount} notes)`}
                aria-expanded={isNotesOpen}
                aria-haspopup="dialog"
              >
                <BookmarkCheck size={13} aria-hidden="true" />
                <span>Notes ({memoryNoteCount})</span>
              </button>
            )}
            <span
              className={`cinema-status-pill ${chatError || activeVoiceError ? 'cinema-status-pill--error' : ''}`}
              aria-live="polite"
            >
              {statusCaption}
            </span>
          </div>
        </div>

        {/* Optional Five-Scenario Selector Strip */}
        <ScenarioSelectorOverlay
          isOpen={isScenarioPickerOpen}
          selectedScenarioId={activeScenario.id}
          onSelectScenario={handleSelectScenario}
          onClose={() => setIsScenarioPickerOpen(false)}
        />

        {/* Full-Screen Hero Characters + Floating Speaker Dialogue Bubbles */}
        {(() => {
          const baseUserAvatar = effectiveIdentityState?.configured ? effectiveIdentityState.userAvatar : null;
          const userPose = baseUserAvatar?.template_id
            ? resolveScenarioPoseAsset(baseUserAvatar.template_id, activeScenario.id)
            : null;
          const stageUserAvatar = baseUserAvatar
            ? {
                ...baseUserAvatar,
                image_url: userPose?.imageUrl || baseUserAvatar.image_url,
                fallback_image_url: baseUserAvatar.image_url || userPose?.fallbackUrl || null,
                has_dedicated_pose: Boolean(userPose?.hasDedicatedPose)
              }
            : null;

          const aiPose = aiDisplayCharacter?.template_id
            ? resolveScenarioPoseAsset(aiDisplayCharacter.template_id, activeScenario.id)
            : null;
          const stageAiCharacter = aiDisplayCharacter
            ? {
                ...aiDisplayCharacter,
                image_url: aiPose?.imageUrl || aiDisplayCharacter.image_url,
                fallback_image_url: aiDisplayCharacter.image_url || aiPose?.fallbackUrl || null,
                has_dedicated_pose: Boolean(aiPose?.hasDedicatedPose)
              }
            : aiDisplayCharacter;

          return (
            <CinematicScenarioStage
              scenarioId={activeScenario.id}
              userAvatar={stageUserAvatar}
              aiCompanion={stageAiCharacter}
              aiDisplayName={displayName}
              userName={friendlyFirstName || 'You'}
              isAiSpeaking={effectiveIsSpeaking}
              aiAnimationState={resolvedAnimState}
              lastUserTurn={lastUserTurn}
              lastAssistantTurn={lastAssistantTurn}
              streamingText={streamingText}
              isSending={isSending}
              emptyStateStarters={starterOverlay}
            >
              <CharacterViewer2D
                character={stageAiCharacter}
                isSpeaking={effectiveIsSpeaking}
                animationState={resolvedAnimState}
                speechAmplitude={resolvedSpeechAmplitude}
                expression={resolvedExpression}
                height="100%"
                compact={false}
                embedded={true}
                showMetadataBadge={false}
              />
            </CinematicScenarioStage>
          );
        })()}

        {/* Floating Bottom Text Composer & Action Controls */}
        <div className="cinema-bottom-dock">
          {chatError && (
            <div
              role="alert"
              style={{
                maxWidth: 680,
                background: 'rgba(253, 245, 244, 0.96)',
                border: '1px solid #EAD0CC',
                borderRadius: '12px',
                padding: '0.55rem 0.85rem',
                fontSize: '0.8rem',
                color: '#732A20',
                display: 'flex',
                alignItems: 'center',
                gap: '0.45rem'
              }}
            >
              <AlertCircle size={15} color="#B84A3A" style={{ flexShrink: 0 }} />
              <span>{chatError}</span>
            </div>
          )}

          {isHistoryPeekOpen && messages.length > 0 && (
            <div className="cinema-history-peek" role="region" aria-label="Conversation history">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: '0.78rem', color: '#2B3626' }}>
                  Recent Conversation ({messages.length})
                </strong>
                <button
                  type="button"
                  className="btn btn--secondary"
                  style={{ height: '1.85rem', padding: '0 0.65rem', fontSize: '0.73rem', borderRadius: '7px' }}
                  onClick={() => setIsHistoryPeekOpen(false)}
                  aria-label="Close conversation history"
                >
                  Close
                </button>
              </div>
              {messages.map((msg, idx) => {
                const msgKey = getMessageKey(msg, idx);
                return (
                  <div
                    key={msgKey}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'flex-start',
                      gap: '0.5rem',
                      padding: '0.4rem 0.55rem',
                      borderRadius: '10px',
                      background: msg.role === 'user' ? '#F0F4ED' : '#FFFFFF',
                      border: '1px solid #DFE5D9'
                    }}
                  >
                    <div style={{ fontSize: '0.8rem', color: '#252623', lineHeight: 1.4 }}>
                      <strong style={{ fontSize: '0.72rem', color: '#4B5E42', marginRight: '0.35rem' }}>
                        {msg.role === 'user' ? `${friendlyFirstName || 'You'}:` : `${displayName}:`}
                      </strong>
                      <span>{msg.content}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {(isTextInputOpen || isSending || hasVoicePanel) && (
            <div className="cinema-text-composer-wrap">
              {renderVoiceBridgePanel()}
              {(isTextInputOpen || isSending) && (
                <form onSubmit={handleSendText} className="studio-chat-input-bar">
                  <input
                    type="text"
                    className="studio-input"
                    value={inputValue}
                    onChange={(e) => setInputValue(e.target.value)}
                    disabled={isSending}
                    placeholder={`Message ${displayName} in English, தமிழ், or Thanglish...`}
                    aria-label="Conversation message input"
                    autoFocus
                  />
                  {renderMicButton()}
                  {isSending ? (
                    <button
                      type="button"
                      className="btn btn--secondary studio-send-btn"
                      onClick={handleCancelStream}
                      aria-label="Stop generating response"
                    >
                      <Square size={13} aria-hidden="true" />
                      <span>Stop</span>
                    </button>
                  ) : (
                    <button
                      type="submit"
                      className="btn btn--primary studio-send-btn"
                      disabled={!inputValue.trim()}
                    >
                      <Send size={14} aria-hidden="true" />
                      <span>Send</span>
                    </button>
                  )}
                </form>
              )}
            </div>
          )}

          <div className="cinema-controls-grid">
            <div className="cinema-controls-left">
              <button
                type="button"
                className={`cinema-dock-btn ${isTextInputOpen ? 'cinema-dock-btn--active' : ''}`}
                onClick={() => {
                  const nextOpen = !isTextInputOpen;
                  setIsTextInputOpen(nextOpen);
                  handleSetViewMode(nextOpen ? 'message' : 'voice');
                }}
                aria-pressed={isTextInputOpen}
                aria-label="Toggle text input mode"
              >
                <MessageSquare size={15} aria-hidden="true" />
                <span>{isTextInputOpen ? 'Hide Text' : 'Text Mode'}</span>
              </button>

              {!isTextInputOpen && (
                <button
                  type="button"
                  className={`cinema-dock-btn ${isRecording ? 'cinema-dock-btn--active' : ''}`}
                  onClick={handleToggleMicRecording}
                  disabled={isSending || isTranscribing || liveVoice.isLiveActive}
                  aria-pressed={isRecording}
                  aria-label={isRecording ? 'Stop voice recording' : 'Start voice recording'}
                >
                  {isRecording ? <Square size={13} aria-hidden="true" /> : <Mic size={15} aria-hidden="true" />}
                  <span>{isRecording ? 'Stop Voice' : 'Voice Input'}</span>
                </button>
              )}

              {renderLiveVoiceButton(true)}

              {messages.length > 0 && (
                <button
                  type="button"
                  className={`cinema-dock-btn ${isHistoryPeekOpen ? 'cinema-dock-btn--active' : ''}`}
                  onClick={() => setIsHistoryPeekOpen((prev) => !prev)}
                  aria-pressed={isHistoryPeekOpen}
                  aria-label="Toggle recent conversation history"
                >
                  <span>History ({messages.length})</span>
                </button>
              )}

              {lastAssistantTurn?.content?.trim() && (
                isAudioPlaying || isSynthesizing ? (
                  <button
                    type="button"
                    className="cinema-dock-btn cinema-dock-btn--active"
                    onClick={stopVoicePlayback}
                    aria-label="Stop audio playback"
                  >
                    <Square size={12} aria-hidden="true" />
                    <span>Stop Audio</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="cinema-dock-btn"
                    onClick={() =>
                      playReplyWithIndicF5({
                        text: lastAssistantTurn.content,
                        messageKey: lastAssistantTurn.id || 'last-assistant',
                        language: lastAssistantTurn.language
                      })
                    }
                    aria-label="Listen with IndicF5"
                  >
                    <Volume2 size={14} aria-hidden="true" />
                    <span>Listen</span>
                  </button>
                )
              )}
            </div>
          </div>
        </div>
        {notesDrawer}
      </div>
    );
  }

  /* ============================================================================
     TEXT CONVERSATION INTERFACE
     ============================================================================ */
  return (
    <div className={`companion-chat-shell ${compact ? 'companion-chat-shell--compact' : ''}`}>
      {/* Left Visual Column on Wide Screens */}
      <div className="companion-chat-sidebar">
        {renderVisualAnchor()}
        <div style={{ textAlign: 'center', marginTop: '0.5rem' }}>
          <div style={{ fontSize: '0.9375rem', fontWeight: 600, color: '#252623' }}>{displayName}</div>
          <div style={{ fontSize: '0.75rem', color: '#77786F', marginTop: '0.15rem' }}>
            {isCharacterSelected
              ? `${activeLanguageLabel}`
              : aiSpeakerRole.source === 'two_character_pair'
                ? 'Two-Character Bench • AI Speaker'
                : 'Default ASTERIA Companion'}
          </div>
          {hasMemorySupport && (
            <div style={{ marginTop: '0.5rem', display: 'flex', justifyContent: 'center' }}>
              {renderNotesTrigger(false)}
            </div>
          )}
        </div>
      </div>

      {/* Right Chat Thread & Composer */}
      <div className="studio-chat-panel" style={{ border: 'none', borderRadius: 0, boxShadow: 'none', minHeight: 0, height: '100%' }}>
        <div className="studio-chat-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', minWidth: 0 }}>
            <div style={{ minWidth: 0 }}>
              <h4 className="studio-chat-title" style={{ margin: 0 }}>
                {displayName}
              </h4>
              <span style={{ fontSize: '0.75rem', color: '#627052' }}>
                {lastDetectedLang || activeLanguageLabel}
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap', flexShrink: 0 }}>
            {renderNotesTrigger(false)}
          </div>
        </div>

        <div className="studio-chat-messages" aria-live="polite">
          {messages.length === 0 && !isSending && (
            <div className="companion-empty-transcript">
              <Sparkles size={20} color="#627052" aria-hidden="true" />
              <strong style={{ color: '#252623', fontSize: '0.9375rem' }}>
                {friendlyFirstName
                  ? `Hey ${friendlyFirstName}, ${displayName} is here to hang out`
                  : `Start a conversation with ${displayName}`}
              </strong>
              <span style={{ fontSize: '0.8125rem', color: '#77786F', maxWidth: 380 }}>
                Talk naturally in English, தமிழ் (Tamil), or Thanglish — no scripts or formal prompts needed.
              </span>
              <div className="companion-starter-chips" role="group" aria-label="Conversation starters">
                {starterPrompts.map((starter) => (
                  <button
                    key={starter}
                    type="button"
                    className="companion-starter-chip"
                    onClick={() => submitUserMessage(starter)}
                  >
                    {starter}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => {
            const msgKey = getMessageKey(msg, idx);
            return (
              <div
                key={msgKey}
                className={`chat-bubble ${msg.role === 'user' ? 'chat-bubble--user' : 'chat-bubble--assistant'}`}
              >
                <p style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{msg.content}</p>
                {msg.role === 'assistant' && msg.content?.trim() && (
                  <div
                    style={{
                      marginTop: '0.38rem',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '0.5rem'
                    }}
                  >
                    <span style={{ fontSize: '0.65rem', color: '#77786F', fontWeight: 500 }}>
                      {msg.language || ''}
                    </span>
                    {activeAudioMsgKey === msgKey && (isAudioPlaying || isSynthesizing) ? (
                      <button
                        type="button"
                        className="btn btn--secondary voice-action-chip"
                        style={{ height: '1.55rem', fontSize: '0.68rem', padding: '0 0.5rem' }}
                        onClick={stopVoicePlayback}
                        aria-label="Stop audio playback"
                      >
                        <Square size={10} aria-hidden="true" />
                        <span>Stop Audio</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="btn btn--secondary voice-action-chip"
                        style={{ height: '1.55rem', fontSize: '0.68rem', padding: '0 0.5rem' }}
                        onClick={() =>
                          playReplyWithIndicF5({
                            text: msg.content,
                            messageKey: msgKey,
                            language: msg.language
                          })
                        }
                        aria-label={`Listen to message ${idx + 1} with IndicF5`}
                      >
                        <Volume2 size={11} aria-hidden="true" />
                        <span>Listen</span>
                      </button>
                    )}
                  </div>
                )}
              </div>
            );
          })}

          {isSending && streamingText ? (
            <div className="chat-bubble chat-bubble--assistant" data-streaming="true">
              <p style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{streamingText}</p>
            </div>
          ) : isSending ? (
            <div
              className="chat-bubble chat-bubble--assistant"
              style={{ fontStyle: 'italic', opacity: 0.85, display: 'flex', alignItems: 'center', gap: '0.5rem' }}
            >
              <div className="btn__spinner" style={{ width: 12, height: 12, borderTopColor: '#252623' }} />
              <span>{displayName} is thinking...</span>
            </div>
          ) : null}

          {chatError && (
            <div
              role="alert"
              style={{
                background: '#FDF5F4',
                border: '1px solid #EAD0CC',
                borderRadius: '10px',
                padding: '0.7rem 0.9rem',
                fontSize: '0.8125rem',
                color: '#732A20',
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem'
              }}
            >
              <AlertCircle size={16} color="#B84A3A" style={{ flexShrink: 0 }} />
              <span>{chatError}</span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {renderVoiceBridgePanel()}

        <form onSubmit={handleSendText} className="studio-chat-input-bar">
          <input
            type="text"
            className="studio-input"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            disabled={isSending}
            placeholder="Message in English, தமிழ், or Thanglish..."
            aria-label="Conversation message input"
            autoFocus
          />

          {renderMicButton()}
          {renderLiveVoiceButton(false)}

          {isSending ? (
            <button
              type="button"
              className="btn btn--secondary studio-send-btn"
              onClick={handleCancelStream}
              aria-label="Stop generating response"
            >
              <Square size={13} aria-hidden="true" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="submit"
              className="btn btn--primary studio-send-btn"
              disabled={!inputValue.trim()}
            >
              <Send size={14} aria-hidden="true" />
              <span>Send</span>
            </button>
          )}
        </form>
      </div>
      {notesDrawer}
    </div>
  );
}

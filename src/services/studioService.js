/**
 * ASTERIA — Companion Studio Service Layer
 * Connects React frontend to FastAPI backend for:
 * - Predefined companion template catalog retrieval
 * - Per-user companion creation, listing, renaming, and deletion
 * - Authenticated protected image loading (legacy uploaded 2D images)
 * - Bilingual / Thanglish AI friend conversation
 */

import { apiFetchBlob, apiRequest, getStoredToken } from './apiClient';
import { hydrateCompanionCharacter } from '../utils/companionVoice';
import { normalizeUserAvatar, resolveTwoCharacterIdentity } from '../utils/twoCharacterIdentity';

const API_BASE_URL = import.meta.env?.VITE_API_BASE_URL || '';
let cachedCompanionTemplates = [];

/**
 * Retrieves the five shared predefined companion templates from the backend catalog.
 */
export async function fetchCompanionTemplates() {
  const res = await apiRequest('/api/v1/companions/templates', {
    requiresAuth: false
  });
  if (!res.error && Array.isArray(res.data?.templates)) {
    cachedCompanionTemplates = res.data.templates;
    return {
      success: true,
      templates: res.data.templates,
      error: null
    };
  }
  return {
    success: false,
    templates: [],
    error: res.error || 'Unable to load companion templates. Please check backend connectivity.'
  };
}

/**
 * Creates a user-owned companion record from an allowlisted backend template_id
 * and user-defined custom name.
 */
export async function createCompanionFromTemplate({
  templateId,
  name,
  language = 'Auto',
  voice = 'Warm & Lifelike',
  personality = null
}) {
  const cleanTemplateId = typeof templateId === 'string' ? templateId.trim() : '';
  if (!cleanTemplateId) {
    throw new Error('Please choose one of the five companions.');
  }

  const cleanName = typeof name === 'string' ? name.trim() : '';
  if (!cleanName) {
    throw new Error('Please enter a name for your companion.');
  }
  if (cleanName.length > 60) {
    throw new Error('Companion name must be 60 characters or fewer.');
  }

  const payload = {
    template_id: cleanTemplateId,
    name: cleanName,
    language: language || 'Auto',
    voice: voice || 'Warm & Lifelike'
  };
  if (typeof personality === 'string' && personality.trim()) {
    payload.personality = personality.trim();
  }

  return persistCharacter(payload);
}

/**
 * Fetches a protected concept or uploaded 2D character image using Bearer/cookie auth
 * and returns a revocable object URL.
 */
export async function fetchProtectedConceptImageUrl(imageUrl) {
  if (!imageUrl) {
    return { objectUrl: null, error: 'Missing companion image path.', status: 404, isObjectUrl: false };
  }
  if (imageUrl.startsWith('data:') || imageUrl.startsWith('blob:')) {
    return { objectUrl: imageUrl, error: null, status: 200, isObjectUrl: false };
  }

  const res = await apiFetchBlob(imageUrl, { requiresAuth: true });
  if (res.blob && res.blob.size > 0) {
    const objectUrl = URL.createObjectURL(res.blob);
    return { objectUrl, error: null, status: res.status, isObjectUrl: true };
  }

  return {
    objectUrl: null,
    error: res.error || 'Failed to load companion image.',
    status: res.status,
    isObjectUrl: false
  };
}

function buildChatRequestPayload({
  message,
  history = [],
  conversationId = null,
  character = null,
  language = null,
  conversationMode = null
}) {
  const payload = {
    message,
    history: Array.isArray(history) ? history.slice(-12) : []
  };

  if (conversationId) {
    payload.conversation_id = conversationId;
  }

  if (conversationMode === 'two_character') {
    payload.conversation_mode = 'two_character';
    payload.character_name = 'ASTERIA';
  } else if (character?.id && conversationMode !== 'default') {
    payload.conversation_mode = 'saved_companion';
    payload.character_id = character.id;
    payload.character_name = character.name || undefined;
    payload.personality = character.personality || undefined;
  } else {
    if (conversationMode === 'default') {
      payload.conversation_mode = 'default';
    }
    payload.character_name = 'ASTERIA';
  }

  const resolvedLanguage =
    language || (payload.character_id ? character?.language : undefined) || undefined;
  if (resolvedLanguage) {
    payload.language = resolvedLanguage;
  }
  return payload;
}

/**
 * Sends a conversational message to /api/v1/ai/chat using the owned companion record.
 */
export async function sendCompanionMessage({
  message,
  history = [],
  conversationId = null,
  character = null,
  language = null,
  conversationMode = null
}) {
  const payload = buildChatRequestPayload({
    message,
    history,
    conversationId,
    character,
    language,
    conversationMode
  });

  const res = await apiRequest('/api/v1/ai/chat', {
    method: 'POST',
    body: payload,
    requiresAuth: true
  });

  if (!res.error && res.data?.reply) {
    return {
      success: true,
      data: res.data,
      error: null,
      status: res.status
    };
  }

  return {
    success: false,
    data: null,
    error: res.error || 'AI conversation service is currently unavailable. Please try again.',
    status: res.status || 0
  };
}

/**
 * Streams a conversational reply over SSE from POST /api/v1/ai/chat/stream.
 * Handles chunked frames, cancellation via AbortSignal, and safe error reporting.
 */
export async function streamCompanionMessage({
  message,
  history = [],
  conversationId = null,
  character = null,
  language = null,
  conversationMode = null,
  signal = undefined,
  onStart = undefined,
  onDelta = undefined,
  onDone = undefined,
  onError = undefined
}) {
  const payload = buildChatRequestPayload({
    message,
    history,
    conversationId,
    character,
    language,
    conversationMode
  });

  const headers = {
    'Content-Type': 'application/json',
    Accept: 'text/event-stream'
  };
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/v1/ai/chat/stream`, {
      method: 'POST',
      headers,
      credentials: 'include',
      body: JSON.stringify(payload),
      signal
    });
  } catch (err) {
    if (err?.name === 'AbortError') {
      return { success: false, cancelled: true, error: null, data: null };
    }
    const msg = 'Unable to reach the AI conversation service. Please verify backend connectivity.';
    onError?.({ detail: msg, status: 0 });
    return { success: false, cancelled: false, error: msg, data: null, status: 0 };
  }

  const contentType = response.headers.get('content-type') || '';
  if (!response.ok || !contentType.includes('text/event-stream') || !response.body) {
    const errJson = contentType.includes('application/json')
      ? await response.json().catch(() => null)
      : null;
    const msg =
      errJson?.detail ||
      errJson?.message ||
      `AI conversation service failed (HTTP ${response.status}).`;
    onError?.({ detail: msg, status: response.status });
    return { success: false, cancelled: false, error: msg, data: null, status: response.status };
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalData = null;
  let streamErr = null;

  const dispatchFrame = (rawFrame) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = 'message';
    const dataLines = [];
    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    let parsed = null;
    try {
      parsed = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }

    if (eventName === 'start') {
      onStart?.(parsed);
    } else if (eventName === 'delta') {
      onDelta?.(parsed);
    } else if (eventName === 'done') {
      finalData = parsed;
      onDone?.(parsed);
    } else if (eventName === 'error') {
      streamErr = parsed;
      onError?.(parsed);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || '';
      for (const part of parts) {
        if (part.trim()) dispatchFrame(part);
      }
    }
    if (buffer.trim()) {
      dispatchFrame(buffer);
    }
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return { success: false, cancelled: true, error: null, data: null };
    }
    const msg = 'Conversation stream interrupted. Please try again.';
    onError?.({ detail: msg, status: 503 });
    return { success: false, cancelled: false, error: msg, data: null, status: 503 };
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ignore reader release issues on cancel
    }
  }

  if (streamErr) {
    return {
      success: false,
      cancelled: false,
      error: streamErr.detail || 'AI conversation service is temporarily unavailable.',
      data: null,
      status: streamErr.status || 503
    };
  }
  if (finalData?.reply) {
    return { success: true, cancelled: false, error: null, data: finalData, status: 200 };
  }
  const incompleteMsg = 'AI conversation stream ended before completing.';
  onError?.({ detail: incompleteMsg, status: 503 });
  return { success: false, cancelled: false, error: incompleteMsg, data: null, status: 503 };
}

/**
 * Retrieves all user-owned companions from the backend.
 */
export async function fetchUserCharacters() {
  const res = await apiRequest('/api/v1/characters', {
    requiresAuth: true
  });
  if (!res.error && Array.isArray(res.data?.characters)) {
    return res.data.characters.map((char) =>
      hydrateCompanionCharacter(char, cachedCompanionTemplates)
    );
  }

  if (res.status === 401 || res.status === 403) {
    return [];
  }

  throw new Error(res.error || 'Unable to load your companions from the server.');
}

/**
 * Persists a user-owned companion record via POST /api/v1/characters.
 */
export async function persistCharacter(characterData) {
  const res = await apiRequest('/api/v1/characters', {
    method: 'POST',
    body: characterData,
    requiresAuth: true
  });
  if (!res.error && res.data?.character) {
    return hydrateCompanionCharacter(res.data.character, cachedCompanionTemplates);
  }

  const err = new Error(
    res.status === 0
      ? 'Unable to reach server while saving companion. Please check your connection.'
      : res.error || 'Failed to save companion.'
  );
  err.status = res.status;
  throw err;
}

/**
 * Renames or updates an owned companion record via PATCH /api/v1/characters/{id}.
 */
export async function updateCompanionRecord(characterId, updates = {}) {
  if (!characterId) {
    throw new Error('Companion ID is required.');
  }

  const body = {};
  if (updates.name !== undefined) {
    const cleanName = String(updates.name || '').trim();
    if (!cleanName) {
      throw new Error('Companion name cannot be empty.');
    }
    if (cleanName.length > 60) {
      throw new Error('Companion name must be 60 characters or fewer.');
    }
    body.name = cleanName;
  }
  if (updates.language !== undefined) body.language = updates.language;
  if (updates.voice !== undefined) body.voice = updates.voice;
  if (updates.personality !== undefined) body.personality = updates.personality;

  const res = await apiRequest(`/api/v1/characters/${encodeURIComponent(characterId)}`, {
    method: 'PATCH',
    body,
    requiresAuth: true
  });

  if (!res.error && res.data?.character) {
    return hydrateCompanionCharacter(res.data.character, cachedCompanionTemplates);
  }

  const err = new Error(
    res.status === 0
      ? 'Unable to reach server while updating companion.'
      : res.error || 'Failed to update companion.'
  );
  err.status = res.status;
  throw err;
}

/**
 * Deletes an owned companion record via DELETE /api/v1/characters/{id}.
 */
export async function removeCharacterRecord(characterId) {
  const res = await apiRequest(`/api/v1/characters/${encodeURIComponent(characterId)}`, {
    method: 'DELETE',
    requiresAuth: true
  });
  return !res.error;
}

function isTwoCharacterMemoryScope(scopeId) {
  return typeof scopeId === 'string' && scopeId.trim().toLowerCase().startsWith('__two_character__');
}

const AUDIO_EXT_BY_MIME = {
  'audio/wav': 'wav',
  'audio/wave': 'wav',
  'audio/x-wav': 'wav',
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
  'audio/webm': 'webm',
  'audio/ogg': 'ogg',
  'audio/mp4': 'm4a',
  'audio/m4a': 'm4a',
  'audio/x-m4a': 'm4a',
  'audio/flac': 'flac',
  'audio/aac': 'aac'
};

export function mapVoiceTranscriptionError({ status = 0, code = null, message = null } = {}) {
  const cleanCode = String(code || '').trim().toLowerCase();
  if (status === 401 || status === 403) {
    return 'Your session expired. Please log in again before recording.';
  }
  if (cleanCode === 'empty_audio' || cleanCode === 'audio_too_short') {
    return 'Recorded audio was empty or too short. Hold the mic briefly and speak clearly.';
  }
  if (status === 413 || cleanCode === 'audio_too_large') {
    return 'Recording exceeds the 15 MB audio upload limit. Try a shorter clip.';
  }
  if (status === 415 || cleanCode === 'unsupported_audio_type') {
    return 'This browser audio format is not supported by the speech service. Try typing below.';
  }
  if (cleanCode === 'model_not_configured' || cleanCode === 'invalid_model_config' || cleanCode === 'model_path_missing') {
    return 'Speech recognition model is not configured on the backend yet. You can continue chatting via text.';
  }
  if (cleanCode === 'dependency_unavailable' || cleanCode === 'model_load_failed') {
    return 'Speech recognition runtime is currently unavailable on the server. You can continue typing below.';
  }
  if (status >= 500 && status <= 599) {
    return message || 'Speech recognition service is temporarily unavailable. Please try again or type below.';
  }
  return message || `Speech transcription failed (HTTP ${status || 0}).`;
}

/**
 * Uploads recorded audio to POST /api/voice/transcribe (Phase 2.1 Faster-Whisper endpoint).
 * Attaches JWT authentication, handles AbortSignal cancellation, and sanitizes service errors.
 */
export async function transcribeVoiceAudio({
  audioBlob,
  mimeType = null,
  language = null,
  signal = undefined
}) {
  if (!audioBlob || audioBlob.size === 0) {
    return {
      success: false,
      cancelled: false,
      text: '',
      language: null,
      languageProbability: null,
      segments: [],
      processingTime: 0,
      error: mapVoiceTranscriptionError({ status: 400, code: 'empty_audio' }),
      code: 'empty_audio',
      status: 400
    };
  }

  const baseMime = String(mimeType || audioBlob.type || 'audio/webm').split(';', 1)[0].trim().toLowerCase();
  const ext = AUDIO_EXT_BY_MIME[baseMime] || 'webm';

  const formData = new FormData();
  formData.append('audio', audioBlob, `voice_input.${ext}`);

  const cleanLang = typeof language === 'string' ? language.trim() : '';
  if (cleanLang && !cleanLang.includes('•')) {
    formData.append('language', cleanLang);
  }

  const headers = {};
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/voice/transcribe`, {
      method: 'POST',
      headers,
      credentials: 'include',
      body: formData,
      signal
    });
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return {
        success: false,
        cancelled: true,
        text: '',
        language: null,
        languageProbability: null,
        segments: [],
        processingTime: 0,
        error: null,
        code: 'cancelled',
        status: 0
      };
    }
    return {
      success: false,
      cancelled: false,
      text: '',
      language: null,
      languageProbability: null,
      segments: [],
      processingTime: 0,
      error: 'Unable to reach speech recognition service. Please verify backend connectivity or type below.',
      code: 'network_error',
      status: 0
    };
  }

  const isJson = response.headers?.get?.('content-type')?.includes('application/json');
  const data = isJson ? await response.json().catch(() => null) : null;

  if (!response.ok || !data?.success) {
    const detailObj = typeof data?.detail === 'object' && data?.detail !== null ? data.detail : null;
    const rawCode = detailObj?.code || data?.code || `http_${response.status}`;
    const rawMsg =
      detailObj?.message ||
      (typeof data?.detail === 'string' ? data.detail : null) ||
      data?.message ||
      null;
    return {
      success: false,
      cancelled: false,
      text: '',
      language: null,
      languageProbability: null,
      segments: [],
      processingTime: 0,
      error: mapVoiceTranscriptionError({ status: response.status, code: rawCode, message: rawMsg }),
      code: rawCode,
      status: response.status
    };
  }

  const cleanText = String(data.text || '').trim();
  if (!cleanText) {
    return {
      success: false,
      cancelled: false,
      text: '',
      language: data.language || null,
      languageProbability: data.language_probability ?? null,
      segments: Array.isArray(data.segments) ? data.segments : [],
      processingTime: data.processing_time ?? 0,
      error: 'No speech could be recognized in that clip. Try speaking closer to the mic or type below.',
      code: 'empty_transcript',
      status: response.status
    };
  }

  return {
    success: true,
    cancelled: false,
    text: cleanText,
    language: data.language || null,
    languageProbability: data.language_probability ?? null,
    segments: Array.isArray(data.segments) ? data.segments : [],
    codeSwitchSpans: Array.isArray(data.code_switch_spans) ? data.code_switch_spans : [],
    vaniMeta: data.vani_meta || null,
    processingTime: data.processing_time ?? 0,
    error: null,
    code: null,
    status: response.status
  };
}

export function base64ToAudioBlob(base64Audio, mimeType = 'audio/wav') {
  const cleanB64 = String(base64Audio || '').trim();
  if (!cleanB64) return null;
  if (typeof atob === 'function') {
    const binary = atob(cleanB64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mimeType || 'audio/wav' });
  }
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(cleanB64, 'base64');
    return new Blob([buf], { type: mimeType || 'audio/wav' });
  }
  return null;
}

export function mapVoiceOrchestrationError({ status = 0, code = null, message = null } = {}) {
  const cleanCode = String(code || '').trim().toLowerCase();
  if (cleanCode === 'vani_policy_blocked' || status === 403) {
    return message || 'Requested voice provider is not permitted in free-only mode or session access is denied.';
  }
  if (cleanCode === 'vani_session_not_found') {
    return 'Voice session expired. Starting a fresh session...';
  }
  if (
    cleanCode === 'model_not_configured' ||
    cleanCode === 'model_load_failed' ||
    cleanCode === 'dependency_unavailable' ||
    cleanCode === 'no_ai_provider'
  ) {
    return message || 'Voice orchestration service is currently unavailable.';
  }
  if (status === 404 || status === 405 || status === 501) {
    return 'Voice orchestration endpoint unavailable on backend.';
  }
  if (status === 401) {
    return 'Your session expired. Please log in again.';
  }
  if (status === 422 || cleanCode === 'empty_transcript') {
    return 'No speech could be recognized in that clip. Try speaking closer to the mic or type below.';
  }
  return mapVoiceTranscriptionError({ status, code, message });
}

function buildAuthHeaders(extraHeaders = {}) {
  const headers = { ...extraHeaders };
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

async function parseApiJsonError(response) {
  const isJson = response.headers?.get?.('content-type')?.includes('application/json');
  const data = isJson ? await response.json().catch(() => null) : null;
  const detailObj = typeof data?.detail === 'object' && data?.detail !== null ? data.detail : null;
  const code = detailObj?.code || data?.code || `http_${response.status}`;
  const message =
    detailObj?.message ||
    (typeof data?.detail === 'string' ? data.detail : null) ||
    data?.message ||
    null;
  return { data, code, message };
}

/**
 * Fetches Vani voice orchestration capabilities & free-only status via GET /api/voice/orchestration/status.
 */
export async function fetchVoiceOrchestrationStatus({ signal = undefined } = {}) {
  try {
    const response = await fetch(`${API_BASE_URL}/api/voice/orchestration/status`, {
      method: 'GET',
      headers: buildAuthHeaders({ Accept: 'application/json' }),
      credentials: 'include',
      signal
    });
    const { data, code, message } = await parseApiJsonError(response);
    if (!response.ok || !data?.success) {
      return {
        success: false,
        available: false,
        protocol: null,
        freeOnlyMode: true,
        sarvamBlocked: true,
        capabilities: {},
        error: mapVoiceOrchestrationError({ status: response.status, code, message }),
        code,
        status: response.status
      };
    }
    return {
      success: true,
      available: true,
      protocol: data.protocol || null,
      freeOnlyMode: Boolean(data.free_only_mode),
      sarvamBlocked: Boolean(data.sarvam_blocked),
      capabilities: data.capabilities || {},
      adapters: data.adapters || {},
      error: null,
      code: null,
      status: response.status
    };
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return { success: false, cancelled: true, available: false, error: null, code: 'cancelled', status: 0 };
    }
    return {
      success: false,
      available: false,
      error: 'Unable to reach voice orchestration status.',
      code: 'network_error',
      status: 0
    };
  }
}

/**
 * Creates a user-scoped Vani voice session via POST /api/voice/session, binding companion identity server-side.
 */
export async function createVoiceSession({
  characterId = null,
  conversationMode = null,
  conversationId = null,
  language = null,
  codeSwitchDetection = true,
  requestedBackends = [],
  signal = undefined
} = {}) {
  const payload = {
    code_switch_detection: Boolean(codeSwitchDetection),
    requested_backends: Array.isArray(requestedBackends) ? requestedBackends : []
  };
  if (characterId) payload.character_id = characterId;
  if (conversationMode) payload.conversation_mode = conversationMode;
  if (conversationId) payload.conversation_id = conversationId;
  const cleanLang = typeof language === 'string' ? language.trim() : '';
  if (cleanLang && !cleanLang.includes('•')) {
    payload.language = cleanLang;
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/voice/session`, {
      method: 'POST',
      headers: buildAuthHeaders({
        'Content-Type': 'application/json',
        Accept: 'application/json'
      }),
      credentials: 'include',
      body: JSON.stringify(payload),
      signal
    });
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return { success: false, cancelled: true, sessionId: null, error: null, code: 'cancelled', status: 0 };
    }
    return {
      success: false,
      cancelled: false,
      sessionId: null,
      error: 'Unable to reach voice orchestration service.',
      code: 'network_error',
      status: 0
    };
  }

  const { data, code, message } = await parseApiJsonError(response);
  if (!response.ok || !data?.success || !data?.session_id) {
    return {
      success: false,
      cancelled: false,
      sessionId: null,
      error: mapVoiceOrchestrationError({ status: response.status, code, message }),
      code,
      status: response.status
    };
  }

  return {
    success: true,
    cancelled: false,
    protocol: data.protocol || null,
    sessionId: data.session_id,
    state: data.state || 'IDLE',
    primaryLanguageBcp47: data.primary_language_bcp47 || null,
    languageHints: Array.isArray(data.language_hints) ? data.language_hints : [],
    capabilities: data.capabilities || {},
    companionContext: data.companion_context || {},
    freeOnlyEnforced: Boolean(data.free_only_enforced),
    error: null,
    code: null,
    status: response.status
  };
}

/**
 * Emits a barge-in / cancellation interrupt signal on an owned Vani voice session via POST /api/voice/session/{id}/interrupt.
 */
export async function interruptVoiceSession({
  sessionId,
  keepalive = false,
  signal = undefined
} = {}) {
  if (!sessionId) {
    return { success: false, error: 'Missing voice session ID.', code: 'missing_session_id', status: 400 };
  }
  try {
    const response = await fetch(
      `${API_BASE_URL}/api/voice/session/${encodeURIComponent(sessionId)}/interrupt`,
      {
        method: 'POST',
        headers: buildAuthHeaders({ Accept: 'application/json' }),
        credentials: 'include',
        keepalive: Boolean(keepalive),
        signal
      }
    );
    const { data, code, message } = await parseApiJsonError(response);
    if (!response.ok || !data?.success) {
      return {
        success: false,
        sessionId,
        error: mapVoiceOrchestrationError({ status: response.status, code, message }),
        code,
        status: response.status
      };
    }
    return {
      success: true,
      sessionId: data.session_id || sessionId,
      state: data.state || 'LISTENING',
      interruptedTurns: data.interrupted_turns ?? 0,
      turnSignals: Array.isArray(data.turn_signals) ? data.turn_signals : [],
      error: null,
      code: null,
      status: response.status
    };
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return { success: false, cancelled: true, sessionId, error: null, code: 'cancelled', status: 0 };
    }
    return {
      success: false,
      sessionId,
      error: 'Unable to interrupt voice session.',
      code: 'network_error',
      status: 0
    };
  }
}

/**
 * Submits an audio clip through POST /api/voice/turn (Faster-Whisper STT -> ASTERIA ConversationService -> optional IndicF5 TTS WAV).
 */
export async function submitVoiceTurn({
  audioBlob,
  mimeType = null,
  sessionId = null,
  conversationId = null,
  characterId = null,
  conversationMode = null,
  language = null,
  synthesizeAudio = true,
  signal = undefined
}) {
  if (!audioBlob || audioBlob.size === 0) {
    return {
      success: false,
      cancelled: false,
      sessionId,
      error: mapVoiceTranscriptionError({ status: 400, code: 'empty_audio' }),
      code: 'empty_audio',
      status: 400
    };
  }

  const baseMime = String(mimeType || audioBlob.type || 'audio/webm').split(';', 1)[0].trim().toLowerCase();
  const ext = AUDIO_EXT_BY_MIME[baseMime] || 'webm';

  const formData = new FormData();
  formData.append('audio', audioBlob, `voice_input.${ext}`);
  if (sessionId) formData.append('session_id', sessionId);
  if (conversationId) formData.append('conversation_id', conversationId);
  if (characterId) formData.append('character_id', characterId);
  if (conversationMode) formData.append('conversation_mode', conversationMode);
  const cleanLang = typeof language === 'string' ? language.trim() : '';
  if (cleanLang && !cleanLang.includes('•')) {
    formData.append('language', cleanLang);
  }
  formData.append('synthesize_audio', synthesizeAudio ? 'true' : 'false');

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/voice/turn`, {
      method: 'POST',
      headers: buildAuthHeaders(),
      credentials: 'include',
      body: formData,
      signal
    });
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return {
        success: false,
        cancelled: true,
        sessionId,
        error: null,
        code: 'cancelled',
        status: 0
      };
    }
    return {
      success: false,
      cancelled: false,
      sessionId,
      error: 'Unable to reach voice orchestration service.',
      code: 'network_error',
      status: 0
    };
  }

  const { data, code, message } = await parseApiJsonError(response);
  if (!response.ok || !data?.success) {
    return {
      success: false,
      cancelled: false,
      sessionId,
      error: mapVoiceOrchestrationError({ status: response.status, code, message }),
      code,
      status: response.status
    };
  }

  const rawTranscript = data.transcript || {};
  const rawReply = data.reply || {};
  const rawTts = data.tts || {};
  const audioBlobOut = rawTts.audio_base64
    ? base64ToAudioBlob(rawTts.audio_base64, rawTts.mime_type || 'audio/wav')
    : null;

  return {
    success: true,
    cancelled: false,
    protocol: data.protocol || null,
    sessionId: data.session_id || sessionId || null,
    turnId: data.turn_id || null,
    freeOnlyEnforced: Boolean(data.free_only_enforced),
    turnSignals: Array.isArray(data.turn_signals) ? data.turn_signals : [],
    transcript: {
      text: String(rawTranscript.text || '').trim(),
      languageBcp47: rawTranscript.language_bcp47 || null,
      detectedScript: rawTranscript.detected_script || null,
      confidence: rawTranscript.confidence ?? null,
      codeSwitchSpans: Array.isArray(rawTranscript.code_switch_spans) ? rawTranscript.code_switch_spans : [],
      vaniMeta: rawTranscript.vani_meta || {},
      language: rawTranscript.language || null,
      processingTime: rawTranscript.processing_time ?? 0
    },
    reply: {
      text: String(rawReply.text || '').trim(),
      language: rawReply.language || null,
      expression: rawReply.expression || null,
      animationState: rawReply.animation_state || null,
      provider: rawReply.provider || null,
      conversationId: rawReply.conversation_id || conversationId || null,
      messageId: rawReply.message_id || null
    },
    companionContext: data.companion_context || {},
    tts: {
      requested: Boolean(rawTts.requested),
      available: Boolean(rawTts.available && audioBlobOut),
      notice: rawTts.notice || null,
      audioBlob: audioBlobOut,
      mimeType: rawTts.mime_type || (audioBlobOut ? 'audio/wav' : null),
      sampleRate: rawTts.sample_rate ?? null,
      voiceId: rawTts.voice_id || null,
      durationMs: rawTts.duration_ms ?? null,
      languageNote: rawTts.language_note || null,
      processingTime: rawTts.processing_time ?? 0
    },
    error: null,
    code: null,
    status: response.status
  };
}

export function mapVoiceSynthesisError({ status = 0, code = null, message = null } = {}) {
  const cleanCode = String(code || '').trim().toLowerCase();
  if (status === 401 || status === 403) {
    return 'Your session expired or companion voice access is unauthorized.';
  }
  if (cleanCode === 'empty_tts_text' || cleanCode === 'tts_text_too_long') {
    return message || 'Reply text could not be synthesized as speech.';
  }
  if (
    cleanCode === 'tts_not_configured' ||
    cleanCode === 'invalid_tts_config' ||
    cleanCode === 'missing_reference_prompt' ||
    cleanCode === 'reference_prompt_missing' ||
    cleanCode === 'tts_model_path_missing'
  ) {
    return 'IndicF5 voice synthesis is not configured on the backend yet. Your AI text response remains available.';
  }
  if (cleanCode === 'dependency_unavailable' || cleanCode === 'tts_model_load_failed') {
    return 'IndicF5 speech synthesis runtime is unavailable on this server. Your AI text response remains available.';
  }
  if (status >= 500 && status <= 599) {
    return message || 'Speech synthesis is temporarily unavailable. Your AI text response remains available.';
  }
  return message || `Speech generation failed (HTTP ${status || 0}).`;
}

/**
 * Generates playable WAV speech from finalized AI reply text via POST /api/voice/synthesize (AI4Bharat/IndicF5).
 */
export async function synthesizeVoiceSpeech({
  text,
  characterId = null,
  conversationMode = null,
  language = null,
  signal = undefined
}) {
  const cleanText = String(text || '').trim();
  if (!cleanText) {
    return {
      success: false,
      cancelled: false,
      audioBlob: null,
      mimeType: null,
      sampleRate: null,
      voiceId: null,
      provider: null,
      languageSupport: null,
      error: mapVoiceSynthesisError({ status: 400, code: 'empty_tts_text' }),
      code: 'empty_tts_text',
      status: 400
    };
  }

  const payload = { text: cleanText };
  if (characterId) payload.character_id = characterId;
  if (conversationMode) payload.conversation_mode = conversationMode;
  if (language) payload.language = language;

  const headers = {
    'Content-Type': 'application/json',
    Accept: 'audio/wav, application/json'
  };
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/voice/synthesize`, {
      method: 'POST',
      headers,
      credentials: 'include',
      body: JSON.stringify(payload),
      signal
    });
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) {
      return {
        success: false,
        cancelled: true,
        audioBlob: null,
        mimeType: null,
        sampleRate: null,
        voiceId: null,
        provider: null,
        languageSupport: null,
        error: null,
        code: 'cancelled',
        status: 0
      };
    }
    return {
      success: false,
      cancelled: false,
      audioBlob: null,
      mimeType: null,
      sampleRate: null,
      voiceId: null,
      provider: null,
      languageSupport: null,
      error: 'Unable to reach speech synthesis service. Your AI text response remains available.',
      code: 'network_error',
      status: 0
    };
  }

  const contentType = response.headers?.get?.('content-type') || '';
  if (!response.ok || contentType.includes('application/json')) {
    const data = contentType.includes('application/json') ? await response.json().catch(() => null) : null;
    const detailObj = typeof data?.detail === 'object' && data?.detail !== null ? data.detail : null;
    const rawCode = detailObj?.code || data?.code || `http_${response.status}`;
    const rawMsg =
      detailObj?.message ||
      (typeof data?.detail === 'string' ? data.detail : null) ||
      data?.message ||
      null;
    return {
      success: false,
      cancelled: false,
      audioBlob: null,
      mimeType: null,
      sampleRate: null,
      voiceId: null,
      provider: null,
      languageSupport: null,
      error: mapVoiceSynthesisError({ status: response.status, code: rawCode, message: rawMsg }),
      code: rawCode,
      status: response.status
    };
  }

  const audioBlob = await response.blob();
  if (!audioBlob || audioBlob.size === 0) {
    return {
      success: false,
      cancelled: false,
      audioBlob: null,
      mimeType: null,
      sampleRate: null,
      voiceId: null,
      provider: null,
      languageSupport: null,
      error: 'Speech generation returned empty audio. Your AI text response remains available.',
      code: 'empty_audio_output',
      status: 502
    };
  }

  const rawRate = response.headers?.get?.('x-sample-rate');
  return {
    success: true,
    cancelled: false,
    audioBlob,
    mimeType: contentType.split(';')[0].trim() || 'audio/wav',
    sampleRate: rawRate ? Number(rawRate) : 24000,
    voiceId: response.headers?.get?.('x-voice-id') || null,
    provider: response.headers?.get?.('x-tts-provider') || 'indicf5',
    languageSupport: response.headers?.get?.('x-language-support') || null,
    error: null,
    code: null,
    status: response.status
  };
}

/**
 * Retrieves persisted messages, unexpired fact strings, and structured fact_items for an owned companion
 * or the authenticated user's configured Two-Character AI companion.
 */
export async function fetchCompanionMemory(characterId) {
  if (!characterId) {
    return {
      success: false,
      messages: [],
      facts: [],
      factItems: [],
      error: 'Missing character ID.',
      status: 400
    };
  }
  const endpoint = isTwoCharacterMemoryScope(characterId)
    ? '/api/v1/identity/memory'
    : `/api/v1/companions/${encodeURIComponent(characterId)}/memory`;
  const res = await apiRequest(endpoint, {
    requiresAuth: true
  });
  if (!res.error && res.data?.success) {
    const factItems = Array.isArray(res.data.fact_items) ? res.data.fact_items : [];
    const facts = Array.isArray(res.data.facts)
      ? res.data.facts
      : factItems.map((it) => it.fact_text).filter(Boolean);
    return {
      success: true,
      messages: Array.isArray(res.data.messages) ? res.data.messages : [],
      facts,
      factItems,
      error: null,
      status: res.status || 200
    };
  }
  return {
    success: false,
    messages: [],
    facts: [],
    factItems: [],
    error: res.error || 'Could not load companion memory.',
    status: res.status || 0
  };
}

/**
 * Updates one specific owned companion memory fact.
 */
export async function updateCompanionMemoryFact(characterId, factId, factText) {
  if (!characterId || !factId) {
    return { success: false, error: 'Missing companion or fact ID.', status: 400 };
  }
  const endpoint = isTwoCharacterMemoryScope(characterId)
    ? `/api/v1/identity/memory/facts/${encodeURIComponent(String(factId))}`
    : `/api/v1/companions/${encodeURIComponent(characterId)}/memory/facts/${encodeURIComponent(String(factId))}`;
  const res = await apiRequest(
    endpoint,
    {
      method: 'PATCH',
      body: { fact_text: factText },
      requiresAuth: true
    }
  );
  if (!res.error && res.data?.success) {
    const factItems = Array.isArray(res.data.fact_items) ? res.data.fact_items : [];
    const facts = Array.isArray(res.data.facts) ? res.data.facts : [];
    return {
      success: true,
      fact: res.data.fact || null,
      facts,
      factItems,
      error: null,
      status: res.status || 200
    };
  }
  return {
    success: false,
    fact: null,
    facts: null,
    factItems: null,
    error: res.error || 'Could not update memory note.',
    status: res.status || 0
  };
}

/**
 * Deletes one specific owned companion memory fact.
 */
export async function deleteCompanionMemoryFact(characterId, factId) {
  if (!characterId || !factId) {
    return { success: false, error: 'Missing companion or fact ID.', status: 400 };
  }
  const endpoint = isTwoCharacterMemoryScope(characterId)
    ? `/api/v1/identity/memory/facts/${encodeURIComponent(String(factId))}`
    : `/api/v1/companions/${encodeURIComponent(characterId)}/memory/facts/${encodeURIComponent(String(factId))}`;
  const res = await apiRequest(
    endpoint,
    {
      method: 'DELETE',
      requiresAuth: true
    }
  );
  return {
    success: !res.error && Boolean(res.data?.success),
    factId,
    error: res.error || null,
    status: res.status || 0
  };
}

/**
 * Clears persisted messages and remembered facts for an owned companion or Two-Character AI companion.
 */
export async function clearCompanionMemory(characterId) {
  if (!characterId) {
    return { success: false, error: 'Missing character ID.', status: 400 };
  }
  const endpoint = isTwoCharacterMemoryScope(characterId)
    ? '/api/v1/identity/memory'
    : `/api/v1/companions/${encodeURIComponent(characterId)}/memory`;
  const res = await apiRequest(endpoint, {
    method: 'DELETE',
    requiresAuth: true
  });
  return {
    success: !res.error && Boolean(res.data?.success),
    error: res.error || null,
    status: res.status || 0
  };
}

/**
 * Retrieves the authenticated user's persisted Male/Female visual avatar preference
 * and resolved opposite-gender AI companion role.
 */
export async function fetchIdentityPreference() {
  const res = await apiRequest('/api/v1/identity/preference', {
    requiresAuth: true
  });
  if (!res.error && res.data?.success) {
    const avatarGender = normalizeUserAvatar(res.data.user_avatar_gender);
    return {
      success: true,
      ...resolveTwoCharacterIdentity(avatarGender),
      error: null,
      status: res.status || 200
    };
  }
  return {
    success: false,
    ...resolveTwoCharacterIdentity(null),
    error: res.error || 'Could not load visual avatar identity preference.',
    status: res.status || 0
  };
}

/**
 * Saves an explicit Male or Female visual avatar choice for the authenticated user.
 */
export async function saveIdentityPreference(userAvatar) {
  const cleanGender = normalizeUserAvatar(userAvatar);
  if (!cleanGender) {
    return {
      success: false,
      ...resolveTwoCharacterIdentity(null),
      error: "Please select either 'male' or 'female' for your visual avatar.",
      status: 400
    };
  }

  const res = await apiRequest('/api/v1/identity/preference', {
    method: 'PUT',
    body: { user_avatar: cleanGender },
    requiresAuth: true
  });
  if (!res.error && res.data?.success) {
    const savedGender = normalizeUserAvatar(res.data.user_avatar_gender) || cleanGender;
    return {
      success: true,
      ...resolveTwoCharacterIdentity(savedGender),
      error: null,
      status: res.status || 200
    };
  }

  return {
    success: false,
    ...resolveTwoCharacterIdentity(null),
    error: res.error || 'Could not save visual avatar preference.',
    status: res.status || 0
  };
}

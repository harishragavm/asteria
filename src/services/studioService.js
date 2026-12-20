/**
 * ASTERIA — 3D Character Studio Service Layer
 * Connects React frontend to FastAPI backend for:
 * - Image quality validation
 * - Consent and privacy confirmation
 * - Asynchronous 3D character generation
 * - Model streaming & Character persistence
 */

import { apiFetchBlob, apiRequest, getStoredToken } from './apiClient';

const LOCAL_STORAGE_CHARS_KEY = 'asteria_user_characters';

/**
 * Validates a reference photograph with the backend image analysis service.
 */
export async function validateReferenceImage(file) {
  try {
    const formData = new FormData();
    formData.append('file', file);

    const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';
    const token = getStoredToken();
    const headers = token ? { Authorization: `Bearer ${token}` } : {};
    const response = await fetch(`${API_BASE_URL}/api/v1/studio/validate-image`, {
      method: 'POST',
      headers,
      credentials: 'include',
      body: formData
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: 'Image validation failed on backend.' }));
      return { success: false, error: err.detail || 'Image validation failed on backend.' };
    }

    const result = await response.json();
    return result;
  } catch (e) {
    console.warn('Backend image validation unreachable, using client-side analysis fallback:', e);
    return analyzeImageClientSide(file);
  }
}

/**
 * Client-side heuristic quality analysis when backend is starting up.
 */
function analyzeImageClientSide(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        const width = img.width;
        const height = img.height;
        const sizeBytes = file.size;

        const isLowRes = width < 256 || height < 256;
        const isOptimal = width >= 512 && height >= 512;

        const lightingScore = 88;
        const sharpnessScore = isLowRes ? 50 : 85;
        const qualityScore = isLowRes ? 52 : isOptimal ? 92 : 78;

        const warnings = [];
        if (!isOptimal) {
          warnings.push('Resolution is acceptable, but 512x512+ yields sharper 3D facial textures.');
        }

        const qualityStatus = isLowRes ? 'poor' : isOptimal ? 'good' : 'acceptable';
        const recommendation = isLowRes
          ? 'Resolution is too low (minimum 256x256). Please upload a clearer photo.'
          : 'Basic offline image check passed. Connect backend for full face, pose, and blur analysis.';

        resolve({
          success: true,
          analysis: {
            valid: !isLowRes,
            is_valid: !isLowRes,
            image_type: 'UNKNOWN',
            dimensions: { width, height },
            width,
            height,
            file_size: sizeBytes,
            file_size_bytes: sizeBytes,
            mime_type: file.type || 'image/jpeg',
            filename: file.name,
            quality_score: qualityScore,
            face_analysis: {
              face_detected: !isLowRes,
              multiple_faces: false,
              face_count: !isLowRes ? 1 : 0,
              landmarks_available: false,
              head_orientation: 'unknown',
              face_size_ratio: 0,
              face_position: 'unknown'
            },
            body_analysis: {
              classification: 'UNKNOWN',
              head_visible: !isLowRes,
              torso_visible: false,
              legs_visible: false,
              pose_confidence: 0.0
            },
            segmentation_analysis: {
              status: 'unavailable',
              method: 'none',
              foreground_ratio: 0.0,
              subject_isolated: false
            },
            quality_analysis: {
              sharpness_score: sharpnessScore,
              brightness_score: lightingScore,
              contrast_score: 75,
              is_blurry: false,
              is_overexposed: false,
              is_underexposed: false,
              is_low_contrast: false,
              quality_status: qualityStatus,
              validation_messages: warnings
            },
            recommendation,
            metrics: {
              lighting_score: lightingScore,
              brightness_score: lightingScore,
              sharpness_score: sharpnessScore,
              contrast_score: 75,
              resolution_check: isOptimal ? 'Optimal' : isLowRes ? 'Too Low' : 'Acceptable',
              face_visibility: 'Offline Preview',
              single_subject: true
            },
            issues: isLowRes ? ['Image resolution is too low (minimum 256x256).'] : [],
            warnings,
            feedback_summary: recommendation,
            data_url: e.target.result
          }
        });
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  });
}

/**
 * Records explicit consent and privacy confirmation.
 */
export async function submitConsentRecord(consentData) {
  const res = await apiRequest('/api/v1/studio/consent', {
    method: 'POST',
    body: consentData,
    requiresAuth: true
  });
  if (!res.error && res.data) {
    return res.data;
  }

  if (res.status && res.status !== 0) {
    return {
      success: false,
      error: res.error || 'Failed to record consent.'
    };
  }

  // Offline fallback only when backend is unreachable
  console.warn('Backend consent record endpoint unreachable, using local confirmation:', res.error);
  return {
    success: true,
    consent_id: `cst_${Date.now()}_local`,
    message: 'Consent confirmed locally.'
  };
}

/**
 * Submits an asynchronous 3D digital human generation job to FastAPI.
 */
export async function startCharacterGeneration(jobData) {
  const res = await apiRequest('/api/v1/studio/generate', {
    method: 'POST',
    body: jobData,
    requiresAuth: true
  });

  if (!res.error && res.data?.job_id) {
    return res.data;
  }

  return {
    success: false,
    error: res.error || 'Failed to start 3D generation. Please ensure the backend server is running on port 8000.'
  };
}

/**
 * Polls real-time generation milestones.
 */
export async function fetchJobStatus(jobId) {
  const res = await apiRequest(`/api/v1/studio/jobs/${jobId}`, {
    requiresAuth: true
  });
  if (!res.error && res.data) {
    return res.data;
  }

  return {
    success: false,
    error: res.error || 'Unable to retrieve job status from backend server.'
  };
}

/**
 * Phase 3: Submits an asynchronous full-body 2D mascot concept generation job.
 */
export async function startConceptGeneration(conceptRequest) {
  const res = await apiRequest('/api/v1/studio/concepts/generate', {
    method: 'POST',
    body: conceptRequest,
    requiresAuth: true
  });

  if (!res.error && res.data?.job_id) {
    return res.data;
  }

  return {
    success: false,
    error: res.error || 'Failed to start mascot concept generation. Please verify backend connectivity.'
  };
}

/**
 * Phase 3: Polls real-time concept generation progress and preview metadata.
 */
export async function fetchConceptJobStatus(jobId) {
  const res = await apiRequest(`/api/v1/studio/concepts/jobs/${jobId}`, {
    requiresAuth: true
  });
  if (!res.error && res.data) {
    return res.data;
  }

  return {
    success: false,
    error: res.error || 'Unable to retrieve concept generation status from backend.'
  };
}

/**
 * Phase 3 / Phase A: Explicitly approves (or rejects) a generated concept and returns approval + saved character data.
 */
export async function approveConceptRecord(conceptId, approved = true, options = null) {
  const body = { approved };
  if (typeof options === 'string') {
    if (options.trim()) body.character_name = options.trim();
  } else if (options && typeof options === 'object') {
    if (options.characterName && options.characterName.trim()) {
      body.character_name = options.characterName.trim();
    }
    if (options.language) body.language = options.language;
    if (options.voice) body.voice = options.voice;
    if (options.personality) body.personality = options.personality;
  }

  const res = await apiRequest(`/api/v1/studio/concepts/${conceptId}/approve`, {
    method: 'POST',
    body,
    requiresAuth: true
  });
  if (!res.error && res.data?.concept) {
    return res.data;
  }

  return {
    success: false,
    error: res.error || 'Failed to record concept approval status.',
    status: res.status
  };
}

/**
 * Phase A: Promotes an owned approved concept into a persisted user character record.
 */
export async function saveConceptCharacter(conceptId, options = {}) {
  const body = {};
  if (options.characterName && options.characterName.trim()) {
    body.character_name = options.characterName.trim();
  }
  if (options.language) body.language = options.language;
  if (options.voice) body.voice = options.voice;
  if (options.personality) body.personality = options.personality;

  const res = await apiRequest(`/api/v1/studio/concepts/${conceptId}/save-character`, {
    method: 'POST',
    body,
    requiresAuth: true
  });
  if (!res.error && res.data?.character) {
    return res.data;
  }

  return {
    success: false,
    error: res.error || 'Failed to save character.',
    status: res.status
  };
}

/**
 * Phase A: Lists Phase 3 concept records owned by the authenticated user.
 */
export async function fetchUserConcepts() {
  const res = await apiRequest('/api/v1/studio/concepts', {
    requiresAuth: true
  });
  if (!res.error && Array.isArray(res.data?.concepts)) {
    return res.data.concepts;
  }
  return [];
}

/**
 * Phase A: Fetches a protected concept image using Bearer/cookie auth and returns a revocable object URL.
 */
export async function fetchProtectedConceptImageUrl(imageUrl) {
  if (!imageUrl) {
    return { objectUrl: null, error: 'Missing concept image path.', status: 404, isObjectUrl: false };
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
    error: res.error || 'Failed to load concept image.',
    status: res.status,
    isObjectUrl: false
  };
}

/**
 * Phase B: Sends a conversational message to /api/v1/ai/chat.
 * Supports both default ASTERIA companion (no character_id) and owned saved characters.
 * Never fabricates a character_id or fallback AI reply.
 */
export async function sendCompanionMessage({
  message,
  history = [],
  conversationId = null,
  character = null,
  language = null
}) {
  const payload = {
    message,
    history: Array.isArray(history) ? history.slice(-12) : []
  };

  if (conversationId) {
    payload.conversation_id = conversationId;
  }

  if (character?.id) {
    payload.character_id = character.id;
    payload.character_name = character.name || undefined;
    payload.personality = character.personality || undefined;
  } else {
    payload.character_name = 'ASTERIA';
  }

  const resolvedLanguage = language || character?.language || undefined;
  if (resolvedLanguage && resolvedLanguage !== 'Auto') {
    payload.language = resolvedLanguage;
  }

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
 * Phase C: Retrieves sanitized concept provider priority & cooldown metadata.
 */
export async function fetchConceptProviderStatuses() {
  const res = await apiRequest('/api/v1/studio/concept-providers', {
    requiresAuth: true
  });
  if (!res.error && Array.isArray(res.data?.providers)) {
    return res.data;
  }
  return { success: false, providers: [] };
}

/**
 * Phase 3: Retrieves stored concept metadata by ID.
 */
export async function fetchConceptRecord(conceptId) {
  const res = await apiRequest(`/api/v1/studio/concepts/${conceptId}`, {
    requiresAuth: true
  });
  if (!res.error && res.data?.concept) {
    return res.data.concept;
  }
  return null;
}

/**
 * Retrieves all user-created 3D characters from the backend.
 */
export async function fetchUserCharacters() {
  const res = await apiRequest('/api/v1/characters', {
    requiresAuth: true
  });
  if (!res.error && res.data?.characters) {
    return res.data.characters;
  }

  if (res.status === 401 || res.status === 403) {
    return [];
  }

  // Persistent localStorage fallback only when backend is unreachable
  try {
    const stored = localStorage.getItem(LOCAL_STORAGE_CHARS_KEY);
    return stored ? JSON.parse(stored) : [];
  } catch {
    return [];
  }
}

/**
 * Saves a newly approved 3D digital human character.
 */
export async function persistCharacter(characterData) {
  const res = await apiRequest('/api/v1/characters', {
    method: 'POST',
    body: characterData,
    requiresAuth: true
  });
  if (!res.error && res.data?.character) {
    return res.data.character;
  }

  if (res.status && res.status !== 0) {
    throw new Error(res.error || 'Failed to save character.');
  }

  // Persistent localStorage fallback only when offline
  try {
    const existing = await fetchUserCharacters();
    const updated = [characterData, ...existing.filter((c) => c.id !== characterData.id)];
    localStorage.setItem(LOCAL_STORAGE_CHARS_KEY, JSON.stringify(updated));
    return characterData;
  } catch (e) {
    console.error('Failed to save character to localStorage:', e);
    return characterData;
  }
}

/**
 * Deletes a character record and cleans up associated models.
 */
export async function removeCharacterRecord(characterId) {
  const res = await apiRequest(`/api/v1/characters/${characterId}`, {
    method: 'DELETE',
    requiresAuth: true
  });
  if (!res.error) {
    return true;
  }

  if (res.status && res.status !== 0) {
    return false;
  }

  // Local fallback only when offline
  try {
    const existing = await fetchUserCharacters();
    const remaining = existing.filter((c) => c.id !== characterId);
    localStorage.setItem(LOCAL_STORAGE_CHARS_KEY, JSON.stringify(remaining));
    return true;
  } catch {
    return false;
  }
}

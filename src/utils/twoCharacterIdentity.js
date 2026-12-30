/**
 * ASTERIA — Phase 5.0.2: Two-Character Identity Foundation (Frontend Helper)
 * Pure role-mapping utilities separating the human user's visual avatar from the
 * opposite-gender AI companion (the sole AI speaker who owns personality, memory, and voice).
 */

import { resolveCompanionVoiceProfile } from './companionVoice.js';

export const VALID_USER_AVATARS = Object.freeze(['male', 'female']);
export const IDENTITY_PREF_STORAGE_PREFIX = 'asteria_user_avatar_v1_';

const OPPOSITE_GENDER = Object.freeze({
  male: 'female',
  female: 'male'
});

const TEMPLATE_BY_GENDER = Object.freeze({
  male: 'male_friend',
  female: 'female_friend'
});

export function normalizeUserAvatar(value) {
  if (typeof value !== 'string') return null;
  const clean = value.trim().toLowerCase();
  return VALID_USER_AVATARS.includes(clean) ? clean : null;
}

/**
 * Resolves explicit user avatar selection ('male' | 'female') into two strictly separated roles:
 * - userAvatar: visual avatar only (not an AI speaker; never owns AI personality/memory/voice)
 * - aiCompanion: opposite-gender character who is the sole AI speaker
 */
export function resolveTwoCharacterIdentity(userAvatarGender = null) {
  const gender = normalizeUserAvatar(userAvatarGender);
  if (!gender) {
    return {
      configured: false,
      userAvatarGender: null,
      userAvatar: null,
      aiCompanion: null,
      aiSpeakerCount: 0
    };
  }

  const companionGender = OPPOSITE_GENDER[gender];
  const avatarTemplateId = TEMPLATE_BY_GENDER[gender];
  const companionTemplateId = TEMPLATE_BY_GENDER[companionGender];

  return {
    configured: true,
    userAvatarGender: gender,
    userAvatar: {
      role: 'user_avatar',
      gender,
      template_id: avatarTemplateId,
      label: gender === 'male' ? 'Male Avatar' : 'Female Avatar',
      image_url: `/companions/${avatarTemplateId}.png`,
      is_ai_speaker: false,
      owns_personality: false,
      owns_memory: false,
      owns_voice: false
    },
    aiCompanion: {
      role: 'ai_companion',
      gender: companionGender,
      template_id: companionTemplateId,
      companion_category: companionGender,
      label: companionGender === 'female' ? 'Female Friend' : 'Male Friend',
      image_url: `/companions/${companionTemplateId}.png`,
      is_ai_speaker: true,
      owns_personality: true,
      owns_memory: true,
      owns_voice: true,
      voice_profile: resolveCompanionVoiceProfile(companionTemplateId)
    },
    aiSpeakerCount: 1
  };
}

/**
 * Selects the default conversation target when opening chat without an explicit companion ID.
 * Configured Two-Character Mode always takes precedence over auto-selecting saved[0].
 */
export function resolveDefaultConversationTarget(
  identityState = null,
  savedCharacters = [],
  { useDefaultCompanion = false } = {}
) {
  if (identityState?.configured && identityState?.aiCompanion) {
    return {
      mode: 'two_character',
      character: null,
      aiCompanion: identityState.aiCompanion
    };
  }
  if (useDefaultCompanion) {
    return {
      mode: 'default',
      character: null,
      aiCompanion: null
    };
  }
  const safeChars = Array.isArray(savedCharacters) ? savedCharacters : [];
  if (safeChars.length > 0 && safeChars[0]?.id) {
    return {
      mode: 'saved_companion',
      character: safeChars[0],
      aiCompanion: safeChars[0]
    };
  }
  return {
    mode: 'default',
    character: null,
    aiCompanion: null
  };
}

/**
 * Resolves initial PracticeSessionPage companion selection without letting safeChars[0]
 * override configured Two-Character Mode when no explicit URL character/session is requested.
 */
export function resolvePracticeInitialTarget({
  characters = [],
  requestedId = null,
  identityState = null,
  navState = null
} = {}) {
  const safeChars = Array.isArray(characters) ? characters : [];
  const requestedMatch = requestedId ? safeChars.find((c) => c?.id === requestedId) || null : null;

  if (requestedMatch) {
    return {
      selectedChar: requestedMatch,
      conversationMode: 'saved_companion'
    };
  }

  if (identityState?.configured && identityState?.aiCompanion) {
    return {
      selectedChar: null,
      conversationMode: 'two_character'
    };
  }

  const active = navState?.useDefaultCompanion ? null : safeChars[0] || null;
  return {
    selectedChar: active,
    conversationMode: active ? 'saved_companion' : 'default'
  };
}

/**
 * Selects the sole active AI speaker identity.
 * - When `conversationMode === 'two_character'` and configured, strictly enforces the opposite-gender
 *   aiCompanion even if an auto-populated companion object was passed.
 * - Otherwise preserves explicit saved companion characters untouched.
 * - Otherwise selects the opposite-gender aiCompanion when configured (never userAvatar).
 */
export function resolveAiSpeakerRole(identityState = null, explicitCompanion = null, { conversationMode = null } = {}) {
  if (
    conversationMode === 'two_character' &&
    identityState?.configured &&
    identityState?.aiCompanion
  ) {
    return {
      source: 'two_character_pair',
      character: identityState.aiCompanion,
      voiceProfile: resolveCompanionVoiceProfile(identityState.aiCompanion.template_id),
      isAiSpeaker: true,
      conversationMode: 'two_character'
    };
  }

  if (
    conversationMode !== 'default' &&
    explicitCompanion &&
    typeof explicitCompanion === 'object' &&
    explicitCompanion.id
  ) {
    return {
      source: 'saved_companion',
      character: explicitCompanion,
      voiceProfile: resolveCompanionVoiceProfile(explicitCompanion),
      isAiSpeaker: true,
      conversationMode: 'saved_companion'
    };
  }

  if (identityState?.configured && identityState?.aiCompanion) {
    return {
      source: 'two_character_pair',
      character: identityState.aiCompanion,
      voiceProfile: resolveCompanionVoiceProfile(identityState.aiCompanion.template_id),
      isAiSpeaker: true,
      conversationMode: 'two_character'
    };
  }

  return {
    source: 'default',
    character: null,
    voiceProfile: resolveCompanionVoiceProfile(null),
    isAiSpeaker: true,
    conversationMode: 'default'
  };
}

export function getIdentityPreferenceStorageKey(userId = null) {
  const cleanUser = String(userId || 'guest')
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '')
    .slice(0, 64);
  return `${IDENTITY_PREF_STORAGE_PREFIX}${cleanUser || 'guest'}`;
}

export function readCachedIdentityPreference(userId = null, explicitStorage = undefined) {
  const storage =
    explicitStorage !== undefined
      ? explicitStorage
      : typeof window !== 'undefined'
        ? window.localStorage
        : null;
  if (!storage || typeof storage.getItem !== 'function') {
    return null;
  }
  try {
    return normalizeUserAvatar(storage.getItem(getIdentityPreferenceStorageKey(userId)));
  } catch {
    return null;
  }
}

export function writeCachedIdentityPreference(userId = null, userAvatar = null, explicitStorage = undefined) {
  const storage =
    explicitStorage !== undefined
      ? explicitStorage
      : typeof window !== 'undefined'
        ? window.localStorage
        : null;
  if (!storage || typeof storage.setItem !== 'function') {
    return false;
  }
  const normalized = normalizeUserAvatar(userAvatar);
  if (!normalized) return false;
  try {
    storage.setItem(getIdentityPreferenceStorageKey(userId), normalized);
    return true;
  } catch {
    return false;
  }
}

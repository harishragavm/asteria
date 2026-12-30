/**
 * ASTERIA — Shared Companion Voice Profile Metadata.
 * Immutable canonical voice profile definitions resolved strictly via template_id.
 */

export const DEFAULT_VOICE_PROFILE = Object.freeze({
  voice_id: 'asteria_default_companion',
  gender_hint: 'neutral',
  tone: 'warm, clear, conversational',
  style: 'friendly companion',
  speaking_rate: 1.0,
  pitch_bias: 1.0,
  locale_priority: Object.freeze(['ta-IN', 'en-IN', 'en-US']),
  preferred_speaker_hint: 'balanced_neutral'
});

export const CANONICAL_VOICE_PROFILES = Object.freeze({
  male_friend: Object.freeze({
    voice_id: 'asteria_male_friend',
    gender_hint: 'male',
    tone: 'warm, friendly, expressive',
    style: 'casual supportive buddy',
    speaking_rate: 1.0,
    pitch_bias: 0.95,
    locale_priority: Object.freeze(['ta-IN', 'en-IN', 'en-US']),
    preferred_speaker_hint: 'warm_male'
  }),
  female_friend: Object.freeze({
    voice_id: 'asteria_female_friend',
    gender_hint: 'female',
    tone: 'caring, cheerful, warm',
    style: 'empathetic close friend',
    speaking_rate: 1.02,
    pitch_bias: 1.06,
    locale_priority: Object.freeze(['ta-IN', 'en-IN', 'en-US']),
    preferred_speaker_hint: 'cheerful_female'
  }),
  kid_friend: Object.freeze({
    voice_id: 'asteria_kid_friend',
    gender_hint: 'youthful',
    tone: 'youthful, playful, age-appropriate',
    style: 'curious energetic companion',
    speaking_rate: 1.08,
    pitch_bias: 1.18,
    locale_priority: Object.freeze(['en-IN', 'ta-IN', 'en-US']),
    preferred_speaker_hint: 'youthful_bright'
  }),
  dog_friend: Object.freeze({
    voice_id: 'asteria_dog_friend',
    gender_hint: 'character',
    tone: 'bright, expressive, energetic',
    style: 'loyal upbeat companion',
    speaking_rate: 1.06,
    pitch_bias: 1.12,
    locale_priority: Object.freeze(['en-IN', 'ta-IN', 'en-US']),
    preferred_speaker_hint: 'bright_energetic'
  }),
  cat_friend: Object.freeze({
    voice_id: 'asteria_cat_friend',
    gender_hint: 'character',
    tone: 'calm, composed, playful',
    style: 'witty dry-humor companion',
    speaking_rate: 0.95,
    pitch_bias: 0.98,
    locale_priority: Object.freeze(['en-IN', 'ta-IN', 'en-US']),
    preferred_speaker_hint: 'calm_composed'
  })
});

export function clampNumber(value, min, max) {
  const num = Number(value);
  if (!Number.isFinite(num)) return min;
  return Math.min(max, Math.max(min, num));
}

/**
 * Returns a fresh mutable defensive copy of a voice profile.
 */
export function cloneVoiceProfile(profile) {
  const src = profile && typeof profile === 'object' ? profile : DEFAULT_VOICE_PROFILE;
  const rawLocales = Array.isArray(src.locale_priority) && src.locale_priority.length > 0
    ? src.locale_priority
    : DEFAULT_VOICE_PROFILE.locale_priority;

  const rateNum = Number(src.speaking_rate);
  const pitchNum = Number(src.pitch_bias);

  return {
    voice_id: String(src.voice_id || DEFAULT_VOICE_PROFILE.voice_id),
    gender_hint: String(src.gender_hint || DEFAULT_VOICE_PROFILE.gender_hint),
    tone: String(src.tone || DEFAULT_VOICE_PROFILE.tone),
    style: String(src.style || DEFAULT_VOICE_PROFILE.style),
    speaking_rate: Number.isFinite(rateNum) ? clampNumber(rateNum, 0.75, 1.35) : DEFAULT_VOICE_PROFILE.speaking_rate,
    pitch_bias: Number.isFinite(pitchNum) ? clampNumber(pitchNum, 0.8, 1.25) : DEFAULT_VOICE_PROFILE.pitch_bias,
    locale_priority: rawLocales.map((l) => String(l)),
    preferred_speaker_hint: String(src.preferred_speaker_hint || DEFAULT_VOICE_PROFILE.preferred_speaker_hint)
  };
}

/**
 * Resolves the immutable companion voice profile strictly from canonical template_id.
 * Never depends on custom companion name, user language preference, user voice label, or LLM provider.
 * Legacy companions without a recognized template_id receive DEFAULT_VOICE_PROFILE.
 */
export function resolveCompanionVoiceProfile(characterOrTemplateId = null, templates = []) {
  const rawTemplateId =
    typeof characterOrTemplateId === 'string'
      ? characterOrTemplateId
      : characterOrTemplateId && typeof characterOrTemplateId === 'object'
        ? characterOrTemplateId.template_id
        : '';

  const cleanTemplateId = typeof rawTemplateId === 'string' ? rawTemplateId.trim().toLowerCase() : '';

  if (cleanTemplateId) {
    if (Array.isArray(templates) && templates.length > 0) {
      const matched = templates.find(
        (tpl) => String(tpl?.template_id || '').trim().toLowerCase() === cleanTemplateId
      );
      if (matched?.voice_profile && matched.voice_profile.voice_id) {
        return cloneVoiceProfile(matched.voice_profile);
      }
    }

    if (Object.prototype.hasOwnProperty.call(CANONICAL_VOICE_PROFILES, cleanTemplateId)) {
      return cloneVoiceProfile(CANONICAL_VOICE_PROFILES[cleanTemplateId]);
    }
  }

  return cloneVoiceProfile(DEFAULT_VOICE_PROFILE);
}

/**
 * Attaches an immutable resolved voice_profile onto a defensive copy of a companion record.
 */
export function hydrateCompanionCharacter(character, templates = []) {
  if (!character || typeof character !== 'object') {
    return character;
  }
  return {
    ...character,
    voice_profile: resolveCompanionVoiceProfile(character, templates)
  };
}

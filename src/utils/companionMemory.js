/**
 * Pure utilities for companion memory presentation, client validation,
 * and race-free request epoch tracking across pages.
 */

export const MAX_FACT_EDIT_CHARS = 160;

const CATEGORY_LABELS = {
  identity: 'Identity',
  preference: 'Preference',
  study_work: 'Study & Work',
  goal_activity: 'Goal',
  communication: 'Style',
  temporary_context: 'Temporary'
};

export function formatMemoryCategory(category) {
  const key = String(category || 'preference').trim().toLowerCase();
  return CATEGORY_LABELS[key] || 'Note';
}

export function formatExpiryBadge(expiresAt, nowMs = Date.now()) {
  if (expiresAt === null || expiresAt === undefined || Number.isNaN(Number(expiresAt))) {
    return null;
  }
  const remainingSec = Math.floor(Number(expiresAt) - nowMs / 1000);
  if (remainingSec <= 0) {
    return 'Expired';
  }
  if (remainingSec < 3600) {
    const mins = Math.max(1, Math.ceil(remainingSec / 60));
    return `Expires in ${mins}m`;
  }
  if (remainingSec < 86400) {
    const hours = Math.max(1, Math.round(remainingSec / 3600));
    return `Expires in ${hours}h`;
  }
  const days = Math.max(1, Math.round(remainingSec / 86400));
  return `Expires in ${days}d`;
}

export function validateFactEditInput(rawValue) {
  const cleaned = String(rawValue ?? '').replace(/\s+/g, ' ').trim();
  if (!cleaned) {
    return { valid: false, value: '', error: 'Memory note cannot be empty.' };
  }
  if (cleaned.length < 3) {
    return { valid: false, value: cleaned, error: 'Memory note must be at least 3 characters long.' };
  }
  if (cleaned.length > MAX_FACT_EDIT_CHARS) {
    return {
      valid: false,
      value: cleaned,
      error: `Memory note must be ${MAX_FACT_EDIT_CHARS} characters or fewer.`
    };
  }
  return { valid: true, value: cleaned, error: null };
}

export function formatMemoryErrorMessage(rawError, fallback = 'Could not update companion memory.') {
  const text = String(rawError || '').trim();
  if (!text) return fallback;
  if (/privacy|sensitive|email|phone|address|medical|religion|politics|personality_label/i.test(text)) {
    return 'For your privacy, contact details, addresses, financial, medical, or sensitive personal info cannot be stored in memory.';
  }
  return text;
}

/**
 * Splits structured memory fact items into long-term vs active short-term arrays,
 * excluding any expired temporary items and gracefully falling back to legacy string facts.
 */
export function partitionMemoryFactItems(factItems = [], fallbackFacts = [], nowMs = Date.now()) {
  const nowSec = nowMs / 1000;
  const normalized = [];

  if (Array.isArray(factItems) && factItems.length > 0) {
    for (const item of factItems) {
      if (!item || typeof item.fact_text !== 'string' || !item.fact_text.trim()) continue;
      if (item.expires_at !== null && item.expires_at !== undefined && Number(item.expires_at) <= nowSec) {
        continue;
      }
      normalized.push(item);
    }
  } else if (Array.isArray(fallbackFacts) && fallbackFacts.length > 0) {
    fallbackFacts.forEach((text, idx) => {
      if (typeof text === 'string' && text.trim()) {
        normalized.push({
          id: null,
          fact_key: `legacy_${idx}`,
          fact_text: text.trim(),
          tier: 'long_term',
          category: 'preference',
          source: 'extracted',
          expires_at: null,
          updated_at: null,
          readOnly: true
        });
      }
    });
  }

  return {
    longTerm: normalized.filter((item) => item.tier !== 'short_term'),
    shortTerm: normalized.filter((item) => item.tier === 'short_term'),
    totalCount: normalized.length
  };
}

/**
 * Per-companion monotonic epoch guard preventing stale GET responses from overwriting
 * newer companion switches, cleared memory, or unmounted page state.
 */
export function createMemorySyncManager() {
  let disposed = false;
  let globalGeneration = 0;
  const epochsByKey = new Map();

  const bump = (scopeKey) => {
    const next = (epochsByKey.get(scopeKey) || 0) + 1;
    epochsByKey.set(scopeKey, next);
    return next;
  };

  return {
    beginFetch(scopeKey) {
      const epoch = bump(scopeKey);
      const gen = ++globalGeneration;
      return { scopeKey, epoch, gen };
    },
    invalidate(scopeKey) {
      if (scopeKey) {
        bump(scopeKey);
      }
      globalGeneration += 1;
    },
    dispose() {
      disposed = true;
      globalGeneration += 1;
    },
    isCurrent(token, activeScopeKey = null) {
      if (disposed || !token) return false;
      if (epochsByKey.get(token.scopeKey) !== token.epoch) return false;
      if (activeScopeKey !== null && token.scopeKey !== activeScopeKey) return false;
      return true;
    }
  };
}

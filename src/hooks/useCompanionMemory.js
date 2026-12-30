import { useCallback, useEffect, useRef, useState } from 'react';
import {
  clearCompanionMemory,
  deleteCompanionMemoryFact,
  fetchCompanionMemory,
  updateCompanionMemoryFact
} from '../services/studioService';
import { createMemorySyncManager } from '../utils/companionMemory';

/**
 * Shared React hook managing race-free per-companion memory hydration,
 * fact editing, fact deletion, and Clear All state across Dashboard and Studio views.
 */
export function useCompanionMemory({
  activeCharacterId = null,
  activeThreadKey = null,
  createConversationId,
  initialThreads = {}
}) {
  const [threadsByKey, setThreadsByKey] = useState(initialThreads);
  const [loadingMemoryKey, setLoadingMemoryKey] = useState(null);
  const [memoryErrorByKey, setMemoryErrorByKey] = useState({});
  const [isClearingMemory, setIsClearingMemory] = useState(false);

  const syncRef = useRef(createMemorySyncManager());
  const activeCharIdRef = useRef(activeCharacterId);
  const activeKeyRef = useRef(activeThreadKey);

  activeCharIdRef.current = activeCharacterId;
  activeKeyRef.current = activeThreadKey;

  useEffect(() => {
    const sync = syncRef.current;
    return () => {
      sync.dispose();
    };
  }, []);

  const ensureThread = useCallback(
    (scopeKey, charId) => {
      setThreadsByKey((prev) => {
        if (prev[scopeKey]?.conversationId) return prev;
        return {
          ...prev,
          [scopeKey]: {
            conversationId: createConversationId(charId),
            messages: [],
            facts: [],
            factItems: [],
            hydrated: false
          }
        };
      });
    },
    [createConversationId]
  );

  const hydrateCompanionMemory = useCallback(
    async (charId, scopeKey, { factsOnly = false } = {}) => {
      if (!charId || !scopeKey) return;
      const token = syncRef.current.beginFetch(scopeKey);
      if (!factsOnly) {
        setLoadingMemoryKey(scopeKey);
      }
      setMemoryErrorByKey((prev) => (prev[scopeKey] ? { ...prev, [scopeKey]: null } : prev));

      try {
        const mem = await fetchCompanionMemory(charId);
        if (!syncRef.current.isCurrent(token)) {
          return;
        }
        if (activeCharIdRef.current !== null && activeCharIdRef.current !== charId) {
          return;
        }
        if (!mem.success) {
          setMemoryErrorByKey((prev) => ({
            ...prev,
            [scopeKey]: mem.error || 'Could not load companion memory.'
          }));
          return;
        }

        setThreadsByKey((prev) => {
          const cur = prev[scopeKey] || {
            conversationId: createConversationId(charId),
            messages: [],
            facts: [],
            factItems: []
          };
          const hasLocalTurns = Array.isArray(cur.messages) && cur.messages.length > 0;
          return {
            ...prev,
            [scopeKey]: {
              ...cur,
              messages: factsOnly || hasLocalTurns ? cur.messages : mem.messages,
              facts: mem.facts,
              factItems: mem.factItems,
              hydrated: true
            }
          };
        });
      } finally {
        if (syncRef.current.isCurrent(token)) {
          setLoadingMemoryKey((prev) => (prev === scopeKey ? null : prev));
        }
      }
    },
    [createConversationId]
  );

  const handleMessagesChange = useCallback(
    (scopeKey, charId, nextMessages) => {
      setThreadsByKey((prev) => {
        const existing = prev[scopeKey] || {};
        return {
          ...prev,
          [scopeKey]: {
            ...existing,
            conversationId: existing.conversationId || createConversationId(charId),
            messages: nextMessages,
            facts: existing.facts || [],
            factItems: existing.factItems || []
          }
        };
      });

      const lastTurn = Array.isArray(nextMessages) ? nextMessages[nextMessages.length - 1] : null;
      if (charId && lastTurn?.role === 'assistant') {
        hydrateCompanionMemory(charId, scopeKey, { factsOnly: true });
      }
    },
    [createConversationId, hydrateCompanionMemory]
  );

  const updateMemoryFact = useCallback(async (charId, scopeKey, factId, nextText) => {
    if (!charId || !scopeKey || !factId) {
      return { success: false, error: 'Invalid memory fact reference.' };
    }
    syncRef.current.invalidate(scopeKey);
    const res = await updateCompanionMemoryFact(charId, factId, nextText);
    if (!res.success) {
      return res;
    }

    setThreadsByKey((prev) => {
      const cur = prev[scopeKey];
      if (!cur) return prev;
      const nextItems =
        Array.isArray(res.factItems) && res.factItems.length > 0
          ? res.factItems
          : (cur.factItems || []).map((it) => (it.id === factId && res.fact ? res.fact : it));
      const nextFacts =
        Array.isArray(res.facts) && res.facts.length > 0
          ? res.facts
          : nextItems.map((it) => it.fact_text).filter(Boolean);
      return {
        ...prev,
        [scopeKey]: {
          ...cur,
          facts: nextFacts,
          factItems: nextItems
        }
      };
    });
    return res;
  }, []);

  const deleteMemoryFact = useCallback(async (charId, scopeKey, factId) => {
    if (!charId || !scopeKey || !factId) {
      return { success: false, error: 'Invalid memory fact reference.' };
    }
    const res = await deleteCompanionMemoryFact(charId, factId);
    if (!res.success) {
      return res;
    }

    syncRef.current.invalidate(scopeKey);
    setThreadsByKey((prev) => {
      const cur = prev[scopeKey];
      if (!cur) return prev;
      const nextItems = (cur.factItems || []).filter((it) => it.id !== factId);
      const nextFacts = nextItems.map((it) => it.fact_text).filter(Boolean);
      return {
        ...prev,
        [scopeKey]: {
          ...cur,
          facts: nextFacts,
          factItems: nextItems
        }
      };
    });
    return res;
  }, []);

  const clearMemory = useCallback(
    async (charId, scopeKey) => {
      if (!charId || !scopeKey || isClearingMemory) {
        return { success: false, error: 'Clear memory already in progress.' };
      }
      syncRef.current.invalidate(scopeKey);
      setIsClearingMemory(true);
      try {
        const res = await clearCompanionMemory(charId);
        if (res.success) {
          syncRef.current.invalidate(scopeKey);
          setLoadingMemoryKey((prev) => (prev === scopeKey ? null : prev));
          setMemoryErrorByKey((prev) => ({ ...prev, [scopeKey]: null }));
          setThreadsByKey((prev) => ({
            ...prev,
            [scopeKey]: {
              conversationId: createConversationId(charId),
              messages: [],
              facts: [],
              factItems: [],
              hydrated: true
            }
          }));
        }
        return res;
      } finally {
        setIsClearingMemory(false);
      }
    },
    [createConversationId, isClearingMemory]
  );

  const removeThread = useCallback((scopeKey) => {
    if (!scopeKey) return;
    syncRef.current.invalidate(scopeKey);
    setThreadsByKey((prev) => {
      const next = { ...prev };
      delete next[scopeKey];
      return next;
    });
  }, []);

  const invalidateScope = useCallback((scopeKey) => {
    if (scopeKey) {
      syncRef.current.invalidate(scopeKey);
    }
  }, []);

  return {
    threadsByKey,
    loadingMemoryKey,
    memoryErrorByKey,
    isClearingMemory,
    ensureThread,
    hydrateCompanionMemory,
    handleMessagesChange,
    updateMemoryFact,
    deleteMemoryFact,
    clearMemory,
    removeThread,
    invalidateScope
  };
}

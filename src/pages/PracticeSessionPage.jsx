import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, Plus } from 'lucide-react';
import { useAuth } from '../hooks/useAuth';
import { useCompanionMemory } from '../hooks/useCompanionMemory';
import BrandLogo from '../components/common/BrandLogo';
import CompanionConversationView from '../components/studio/CompanionConversationView';
import { fetchIdentityPreference, fetchUserCharacters } from '../services/studioService';
import {
  readCachedIdentityPreference,
  resolvePracticeInitialTarget,
  resolveTwoCharacterIdentity,
  writeCachedIdentityPreference
} from '../utils/twoCharacterIdentity';

function makeScopedConversationId(userId, charKey) {
  const userPart = (userId || 'anon').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 14) || 'anon';
  const charPart = (charKey || 'default').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 16) || 'default';
  const nonce = Math.random().toString(36).slice(2, 8);
  return `conv_${userPart}_${charPart}_${nonce}`.slice(0, 60);
}

function normalizePracticeLanguage(rawLang) {
  const clean = String(rawLang || '').trim();
  const low = clean.toLowerCase();
  if (!low || low === 'auto') return 'Auto';
  if (low.includes('thanglish')) return 'Thanglish';
  if (low.includes('tamil') && !low.includes('english')) return 'Tamil';
  if (low.includes('english') && !low.includes('tamil')) return 'English';
  return 'Auto';
}

export default function PracticeSessionPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const { sessionId, characterId } = useParams();
  const { user } = useAuth();

  const [characters, setCharacters] = useState([]);
  const [selectedChar, setSelectedChar] = useState(null);
  const [identityState, setIdentityState] = useState(() =>
    resolveTwoCharacterIdentity(readCachedIdentityPreference(user?.id))
  );
  const [activeConversationMode, setActiveConversationMode] = useState(() =>
    resolveTwoCharacterIdentity(readCachedIdentityPreference(user?.id)).configured ? 'two_character' : 'auto'
  );
  const [loading, setLoading] = useState(true);
  const [characterLoadError, setCharacterLoadError] = useState(null);

  const initialMode = location.state?.initialMode === 'message' ? 'message' : 'voice';
  const [viewMode, setViewMode] = useState(initialMode);
  const [language, setLanguage] = useState('Auto');
  const nonceRef = useRef(Math.random().toString(36).slice(2, 8));

  const createScopedConvId = useCallback(
    (charKey) => makeScopedConversationId(user?.id, charKey || 'asteria'),
    [user?.id]
  );

  // Preserve independent threads (conversationId + messages) per companion key across mode toggles
  const [initialThreadsSnapshot] = useState(() => {
    const passed = location.state?.initialThread;
    if (passed?.conversationId) {
      const key =
        characterId ||
        sessionId ||
        (location.state?.conversationMode === 'two_character' ? 'two_character_initial' : 'default_initial');
      return {
        [key]: {
          conversationId: passed.conversationId,
          messages: passed.messages || [],
          facts: passed.facts || [],
          factItems: passed.factItems || []
        }
      };
    }
    return {};
  });

  const isTwoCharSession = activeConversationMode === 'two_character' && Boolean(identityState?.configured);
  const effectiveSelectedChar = isTwoCharSession ? null : selectedChar;
  const activeMemoryScopeId = isTwoCharSession
    ? identityState?.aiCompanion?.template_id
      ? `__two_character__:${identityState.aiCompanion.template_id}`
      : null
    : effectiveSelectedChar?.id || null;
  const resolvedThreadKey =
    effectiveSelectedChar?.id ||
    (isTwoCharSession
      ? initialThreadsSnapshot.two_character_initial
        ? 'two_character_initial'
        : `two_char_${identityState?.aiCompanion?.template_id || 'pair'}`
      : initialThreadsSnapshot.default_initial
        ? 'default_initial'
        : `default_${nonceRef.current}`);

  const {
    threadsByKey,
    loadingMemoryKey,
    memoryErrorByKey,
    isClearingMemory,
    hydrateCompanionMemory,
    handleMessagesChange: updateCompanionMessages,
    updateMemoryFact,
    deleteMemoryFact,
    clearMemory,
    invalidateScope
  } = useCompanionMemory({
    activeCharacterId: activeMemoryScopeId,
    activeThreadKey: resolvedThreadKey,
    createConversationId: createScopedConvId,
    initialThreads: initialThreadsSnapshot
  });

  useEffect(() => {
    let mounted = true;
    setLoading(true);
    setCharacterLoadError(null);

    const requestedId = characterId || sessionId || null;

    Promise.allSettled([fetchUserCharacters(), fetchIdentityPreference()])
      .then(([charsRes, idRes]) => {
        if (!mounted) return;

        let latestIdentity = resolveTwoCharacterIdentity(readCachedIdentityPreference(user?.id));
        if (idRes.status === 'fulfilled' && idRes.value?.success) {
          latestIdentity = idRes.value;
          setIdentityState(idRes.value);
          if (idRes.value.userAvatarGender) {
            writeCachedIdentityPreference(user?.id, idRes.value.userAvatarGender);
          }
        }

        let safeChars = [];
        if (charsRes.status === 'fulfilled') {
          safeChars = Array.isArray(charsRes.value) ? charsRes.value : [];
          setCharacters(safeChars);
        } else {
          setCharacterLoadError('Saved characters could not be loaded; using default ASTERIA companion.');
          setCharacters([]);
        }

        const initialTarget = resolvePracticeInitialTarget({
          characters: safeChars,
          requestedId,
          identityState: latestIdentity,
          navState: location.state
        });
        setSelectedChar(initialTarget.selectedChar);
        setActiveConversationMode(initialTarget.conversationMode);
        setLanguage(normalizePracticeLanguage(initialTarget.selectedChar?.language));
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });

    return () => {
      mounted = false;
    };
  }, [
    characterId,
    sessionId,
    location.state?.useDefaultCompanion,
    location.state?.conversationMode,
    user?.id
  ]);

  const activeThreadKey = resolvedThreadKey;

  const activeConversationId = useMemo(() => {
    if (threadsByKey[activeThreadKey]?.conversationId) {
      return threadsByKey[activeThreadKey].conversationId;
    }
    return makeScopedConversationId(
      user?.id,
      effectiveSelectedChar?.id || (isTwoCharSession ? identityState?.aiCompanion?.template_id : null) || 'asteria'
    );
  }, [threadsByKey, activeThreadKey, user?.id, effectiveSelectedChar?.id, isTwoCharSession, identityState?.aiCompanion?.template_id]);

  const activeMessages = threadsByKey[activeThreadKey]?.messages || [];
  const activeFacts = threadsByKey[activeThreadKey]?.facts || [];
  const activeFactItems = threadsByKey[activeThreadKey]?.factItems || [];

  useEffect(() => {
    if (!activeMemoryScopeId) return undefined;
    hydrateCompanionMemory(activeMemoryScopeId, activeThreadKey);
    return () => {
      invalidateScope(activeThreadKey);
    };
  }, [activeMemoryScopeId, activeThreadKey, hydrateCompanionMemory, invalidateScope]);

  const handleMessagesChange = (nextMessages) => {
    updateCompanionMessages(activeThreadKey, activeMemoryScopeId, nextMessages);
  };

  const handleUpdateFact = async (factId, nextText) => {
    if (!activeMemoryScopeId) return { success: false, error: 'No companion selected.' };
    return updateMemoryFact(activeMemoryScopeId, activeThreadKey, factId, nextText);
  };

  const handleDeleteFact = async (factId) => {
    if (!activeMemoryScopeId) return { success: false, error: 'No companion selected.' };
    return deleteMemoryFact(activeMemoryScopeId, activeThreadKey, factId);
  };

  const handleClearMemory = async () => {
    if (!activeMemoryScopeId) return { success: false, error: 'No companion selected.' };
    return clearMemory(activeMemoryScopeId, activeThreadKey);
  };

  const handleSelectCharacter = (nextChar) => {
    if (activeThreadKey) {
      invalidateScope(activeThreadKey);
    }
    if (!nextChar) {
      setSelectedChar(null);
      setActiveConversationMode(identityState?.configured ? 'two_character' : 'default');
      setLanguage('Auto');
    } else {
      setSelectedChar(nextChar);
      setActiveConversationMode('saved_companion');
      setLanguage(normalizePracticeLanguage(nextChar?.language));
    }
  };

  return (
    <div className={`studio-shell ${isTwoCharSession ? 'studio-shell--cinematic' : ''}`}>
      {/* Studio Header */}
      <header className={`studio-header ${isTwoCharSession ? 'studio-header--cinematic' : ''}`}>
        <div className="studio-header__left">
          <Link to="/dashboard" className="studio-back-link" aria-label="Back to Dashboard">
            <ArrowLeft size={16} />
            <span>Dashboard</span>
          </Link>
          <div className="studio-divider-v" />
          <BrandLogo size="sm" showEmblem={true} asLink={false} />
          <span
            style={{
              fontSize: '0.8125rem',
              fontWeight: 600,
              color: isTwoCharSession ? '#F4F6F0' : 'var(--color-text-main)',
              marginLeft: '0.35rem'
            }}
          >
            • {effectiveSelectedChar?.name || (identityState?.configured && identityState?.aiCompanion ? identityState.aiCompanion.label : 'ASTERIA Companion')}
          </span>
        </div>

        <div className="studio-header__right" style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
          <select
            value={effectiveSelectedChar?.id || ''}
            aria-label="Select companion"
            onChange={(e) => {
              const val = e.target.value;
              if (!val) {
                handleSelectCharacter(null);
              } else {
                const target = characters.find((c) => c.id === val);
                if (target) handleSelectCharacter(target);
              }
            }}
            style={{
              fontSize: '0.8125rem',
              padding: '4px 10px',
              borderRadius: '8px',
              border: isTwoCharSession ? '1px solid rgba(255,255,255,0.22)' : '1px solid var(--color-border)',
              background: isTwoCharSession ? 'rgba(22, 29, 48, 0.85)' : 'var(--color-white)',
              color: isTwoCharSession ? '#F8F9F5' : 'var(--color-text-main)'
            }}
          >
            <option value="">
              {identityState?.configured && identityState?.aiCompanion
                ? `Two-Character Mode — ${identityState.aiCompanion.label} (AI Speaker)`
                : 'ASTERIA (Default Companion)'}
            </option>
            {characters.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({c.language || 'English'})
              </option>
            ))}
          </select>

          <div className="studio-lang-toggle" role="group" aria-label="Language preference">
            {['Auto', 'English', 'Tamil', 'Thanglish'].map((langOpt) => (
              <button
                key={langOpt}
                type="button"
                className={`studio-lang-btn ${language === langOpt ? 'studio-lang-btn--active' : ''}`}
                onClick={() => setLanguage(langOpt)}
              >
                {langOpt === 'Tamil' ? 'தமிழ்' : langOpt}
              </button>
            ))}
          </div>

          {characters.length === 0 && (
            <button
              type="button"
              className="btn btn--secondary"
              onClick={() => navigate('/dashboard')}
              style={{ height: '2rem', padding: '0 0.7rem', fontSize: '0.75rem', borderRadius: '8px' }}
            >
              <Plus size={14} />
              <span>Choose Friend</span>
            </button>
          )}
        </div>
      </header>

      {/* Main Companion Viewport — Accessible with 0 or more saved characters */}
      <main className={`studio-main ${isTwoCharSession ? 'studio-main--cinematic' : ''}`}>
        {characterLoadError && (
          <div
            role="status"
            style={{
              marginBottom: '0.85rem',
              padding: '0.55rem 0.9rem',
              borderRadius: '10px',
              background: '#FFF9E6',
              border: '1px solid #F3DBA2',
              fontSize: '0.8rem',
              color: '#75530A'
            }}
          >
            {characterLoadError}
          </div>
        )}

        {loading ? (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '60vh' }}>
            <div className="btn__spinner" style={{ width: 32, height: 32, borderColor: '#A5AE9B', borderTopColor: '#252623' }} />
          </div>
        ) : (
          <CompanionConversationView
            character={effectiveSelectedChar}
            identityState={identityState}
            conversationMode={activeConversationMode}
            cinematicExperience={isTwoCharSession}
            conversationId={activeConversationId}
            messages={activeMessages}
            onMessagesChange={handleMessagesChange}
            viewMode={viewMode}
            onViewModeChange={setViewMode}
            language={language}
            memoryFacts={activeFacts}
            memoryFactItems={activeFactItems}
            isLoadingMemory={loadingMemoryKey === activeThreadKey}
            memoryError={memoryErrorByKey[activeThreadKey] || null}
            onUpdateMemoryFact={activeMemoryScopeId ? handleUpdateFact : null}
            onDeleteMemoryFact={activeMemoryScopeId ? handleDeleteFact : null}
            onClearMemory={activeMemoryScopeId ? handleClearMemory : null}
            isClearingMemory={isClearingMemory}
          />
        )}
      </main>
    </div>
  );
}

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, Plus } from 'lucide-react';
import { useAuth } from '../hooks/useAuth';
import BrandLogo from '../components/common/BrandLogo';
import CompanionConversationView from '../components/studio/CompanionConversationView';
import { fetchUserCharacters } from '../services/studioService';

function makeScopedConversationId(userId, charKey) {
  const userPart = (userId || 'anon').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 14) || 'anon';
  const charPart = (charKey || 'default').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 16) || 'default';
  const nonce = Math.random().toString(36).slice(2, 8);
  return `conv_${userPart}_${charPart}_${nonce}`.slice(0, 60);
}

export default function PracticeSessionPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const { sessionId, characterId } = useParams();
  const { user } = useAuth();

  const [characters, setCharacters] = useState([]);
  const [selectedChar, setSelectedChar] = useState(null);
  const [loading, setLoading] = useState(true);
  const [characterLoadError, setCharacterLoadError] = useState(null);

  const initialMode = location.state?.initialMode === 'message' ? 'message' : 'voice';
  const [viewMode, setViewMode] = useState(initialMode);
  const [language, setLanguage] = useState('Auto');

  // Preserve independent threads (conversationId + messages) per companion key across mode toggles
  const [threadsByKey, setThreadsByKey] = useState(() => {
    const passed = location.state?.initialThread;
    if (passed?.conversationId) {
      const key = characterId || sessionId || 'default_initial';
      return { [key]: { conversationId: passed.conversationId, messages: passed.messages || [] } };
    }
    return {};
  });
  const nonceRef = useRef(Math.random().toString(36).slice(2, 8));

  useEffect(() => {
    let mounted = true;
    setLoading(true);
    setCharacterLoadError(null);

    fetchUserCharacters()
      .then((chars) => {
        if (!mounted) return;
        const safeChars = Array.isArray(chars) ? chars : [];
        setCharacters(safeChars);

        if (safeChars.length > 0) {
          const requestedId = characterId || sessionId;
          const match = requestedId ? safeChars.find((c) => c.id === requestedId) : null;
          const active = match || (location.state?.useDefaultCompanion ? null : safeChars[0]);
          setSelectedChar(active);
          if (active?.language) {
            setLanguage(String(active.language).includes('Tamil') ? 'Tamil' : 'English');
          } else {
            setLanguage('Auto');
          }
        } else {
          setSelectedChar(null);
          setLanguage('Auto');
        }
      })
      .catch(() => {
        if (mounted) {
          setCharacterLoadError('Saved characters could not be loaded; using default ASTERIA companion.');
          setCharacters([]);
          setSelectedChar(null);
        }
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });

    return () => {
      mounted = false;
    };
  }, [characterId, sessionId, location.state?.useDefaultCompanion]);

  const activeThreadKey = selectedChar?.id || (threadsByKey.default_initial ? 'default_initial' : `default_${nonceRef.current}`);

  const activeConversationId = useMemo(() => {
    if (threadsByKey[activeThreadKey]?.conversationId) {
      return threadsByKey[activeThreadKey].conversationId;
    }
    return makeScopedConversationId(user?.id, selectedChar?.id || 'asteria');
  }, [threadsByKey, activeThreadKey, user?.id, selectedChar?.id]);

  const activeMessages = threadsByKey[activeThreadKey]?.messages || [];

  const handleMessagesChange = (nextMessages) => {
    setThreadsByKey((prev) => ({
      ...prev,
      [activeThreadKey]: {
        conversationId: prev[activeThreadKey]?.conversationId || activeConversationId,
        messages: nextMessages
      }
    }));
  };

  const handleSelectCharacter = (nextChar) => {
    setSelectedChar(nextChar);
    if (nextChar?.language) {
      setLanguage(String(nextChar.language).includes('Tamil') ? 'Tamil' : 'English');
    } else {
      setLanguage('Auto');
    }
  };

  return (
    <div className="studio-shell">
      {/* Studio Header */}
      <header className="studio-header">
        <div className="studio-header__left">
          <Link to="/dashboard" className="studio-back-link" aria-label="Back to Dashboard">
            <ArrowLeft size={16} />
            <span>Dashboard</span>
          </Link>
          <div className="studio-divider-v" />
          <BrandLogo size="sm" showEmblem={true} asLink={false} />
          <span style={{ fontSize: '0.8125rem', fontWeight: 600, color: 'var(--color-text-main)', marginLeft: '0.35rem' }}>
            • {selectedChar?.name || 'ASTERIA Companion'}
          </span>
        </div>

        <div className="studio-header__right" style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
          <select
            value={selectedChar?.id || ''}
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
              border: '1px solid var(--color-border)',
              background: 'var(--color-white)',
              color: 'var(--color-text-main)'
            }}
          >
            <option value="">ASTERIA (Default Companion)</option>
            {characters.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({c.language || 'English'})
              </option>
            ))}
          </select>

          <div className="studio-lang-toggle" role="group" aria-label="Language preference">
            {['Auto', 'English', 'Tamil'].map((langOpt) => (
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
              <span>Create Character</span>
            </button>
          )}
        </div>
      </header>

      {/* Main Companion Viewport — Accessible with 0 or more saved characters */}
      <main className="studio-main">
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
            character={selectedChar}
            conversationId={activeConversationId}
            messages={activeMessages}
            onMessagesChange={handleMessagesChange}
            viewMode={viewMode}
            onViewModeChange={setViewMode}
            language={language}
          />
        )}
      </main>
    </div>
  );
}

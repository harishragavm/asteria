import React, { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../hooks/useAuth';
import { useCompanionMemory } from '../hooks/useCompanionMemory';
import BrandLogo from '../components/common/BrandLogo';
import CharacterCreatorModal from '../components/studio/CharacterCreatorModal';
import CharacterViewer2D, { SUPPORTED_2D_ANIMATION_STATES } from '../components/studio/CharacterViewer2D';
import AuthenticatedConceptImage from '../components/studio/AuthenticatedConceptImage';
import CompanionConversationView from '../components/studio/CompanionConversationView';
import CompanionShowcaseGrid, { DEFAULT_SHOWCASE_TEMPLATES } from '../components/studio/CompanionShowcaseGrid';
import {
  fetchCompanionTemplates,
  fetchIdentityPreference,
  fetchUserCharacters,
  removeCharacterRecord,
  saveIdentityPreference,
  updateCompanionRecord
} from '../services/studioService';
import {
  readCachedIdentityPreference,
  resolveDefaultConversationTarget,
  resolveTwoCharacterIdentity,
  writeCachedIdentityPreference
} from '../utils/twoCharacterIdentity';
import {
  LayoutDashboard,
  Users,
  Settings,
  LogOut,
  Plus,
  Sparkles,
  Menu,
  X,
  Globe,
  MessageSquare,
  Mic,
  Trash2,
  Eye,
  Pencil,
  Check
} from 'lucide-react';

const TEMPLATE_DISPLAY_LABELS = {
  male_friend: 'Male Friend',
  female_friend: 'Female Friend',
  kid_friend: 'Kid Friend',
  dog_friend: 'Dog Friend',
  cat_friend: 'Cat Friend',
  male: 'Male Friend',
  female: 'Female Friend',
  kid: 'Kid Friend',
  dog: 'Dog Friend',
  cat: 'Cat Friend',
  pet: 'Virtual Pet',
  anime: 'Anime Companion',
  chibi: 'Chibi Companion'
};

function formatCompanionCategory(char) {
  if (char?.template_label) return char.template_label;
  const tplKey = String(char?.template_id || '').toLowerCase();
  if (TEMPLATE_DISPLAY_LABELS[tplKey]) return TEMPLATE_DISPLAY_LABELS[tplKey];
  const catKey = String(char?.companion_category || '').toLowerCase();
  if (TEMPLATE_DISPLAY_LABELS[catKey]) return TEMPLATE_DISPLAY_LABELS[catKey];
  if (char?.style_label) return `${char.style_label} Companion`;
  return 'AI Companion';
}

export default function DashboardPage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState('home');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [initialCreateTemplateId, setInitialCreateTemplateId] = useState(null);
  const [showcaseTemplates, setShowcaseTemplates] = useState(DEFAULT_SHOWCASE_TEMPLATES);

  const openCreateCompanionModal = useCallback((templateId = null) => {
    setInitialCreateTemplateId(templateId);
    setCreateModalOpen(true);
  }, []);
  const [selectedLanguage, setSelectedLanguage] = useState(() => {
    try {
      return window?.localStorage?.getItem('asteria_default_language') || 'Auto';
    } catch {
      return 'Auto';
    }
  });

  const handleDefaultLanguageChange = (nextLang) => {
    setSelectedLanguage(nextLang);
    try {
      window?.localStorage?.setItem('asteria_default_language', nextLang);
    } catch {
      // Ignore storage errors in restricted environments
    }
  };

  // Owned user companions loaded from backend
  const [characters, setCharacters] = useState([]);
  const [isLoadingChars, setIsLoadingChars] = useState(true);
  const [loadCharsError, setLoadCharsError] = useState(null);

  // Two-character visual avatar preference (user avatar vs opposite-gender AI companion speaker)
  const [identityState, setIdentityState] = useState(() =>
    resolveTwoCharacterIdentity(readCachedIdentityPreference(user?.id))
  );
  const [isSavingIdentity, setIsSavingIdentity] = useState(false);
  const [identityError, setIdentityError] = useState(null);

  // Active Companion Conversation Modal
  const [companionModalOpen, setCompanionModalOpen] = useState(false);
  const [activeChatChar, setActiveChatChar] = useState(null);
  const [activeConversationMode, setActiveConversationMode] = useState('auto');
  const [companionViewMode, setCompanionViewMode] = useState('voice');

  const getThreadKey = (charOrId, convMode = activeConversationMode, idState = identityState) => {
    if (convMode === 'two_character' && idState?.configured) {
      return `two_char_${idState?.aiCompanion?.template_id || 'pair'}`;
    }
    const id = typeof charOrId === 'string' ? charOrId : charOrId?.id;
    return id ? `char_${id}` : 'default_asteria';
  };

  const createThreadId = useCallback(
    (charOrId, convMode = activeConversationMode, idState = identityState) => {
      const charPartId =
        convMode === 'two_character' && idState?.configured
          ? idState?.aiCompanion?.template_id || 'pair'
          : typeof charOrId === 'string'
            ? charOrId
            : charOrId?.id;
      const userPart = (user?.id || 'anon').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 14) || 'anon';
      const charPart = (charPartId || 'asteria').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 16) || 'asteria';
      const nonce = Math.random().toString(36).slice(2, 8);
      return `dash_${userPart}_${charPart}_${nonce}`.slice(0, 60);
    },
    [user?.id, activeConversationMode, identityState]
  );

  const isTwoCharModalOpen = activeConversationMode === 'two_character' && Boolean(identityState?.configured);
  const activeMemoryScopeId = isTwoCharModalOpen
    ? identityState?.aiCompanion?.template_id
      ? `__two_character__:${identityState.aiCompanion.template_id}`
      : null
    : activeChatChar?.id || null;
  const activeThreadKey = getThreadKey(
    isTwoCharModalOpen ? null : activeChatChar,
    activeConversationMode,
    identityState
  );
  const {
    threadsByKey: companionThreads,
    loadingMemoryKey,
    memoryErrorByKey,
    isClearingMemory,
    ensureThread,
    hydrateCompanionMemory,
    handleMessagesChange: updateCompanionMessages,
    updateMemoryFact,
    deleteMemoryFact,
    clearMemory,
    removeThread,
    invalidateScope
  } = useCompanionMemory({
    activeCharacterId: companionModalOpen ? activeMemoryScopeId : null,
    activeThreadKey,
    createConversationId: createThreadId
  });

  // Inspect 2D Companion Modal
  const [inspectChar, setInspectChar] = useState(null);
  const [inspect2DAnimState, setInspect2DAnimState] = useState('idle');

  // Rename / Customize Modal
  const [renameTarget, setRenameTarget] = useState(null);
  const [renameValue, setRenameValue] = useState('');
  const [renameLanguage, setRenameLanguage] = useState('Auto');
  const [renameError, setRenameError] = useState(null);
  const [isRenaming, setIsRenaming] = useState(false);

  // Deletion confirm state
  const [charToDelete, setCharToDelete] = useState(null);

  const displayName = user?.name || 'Friend';
  const firstName = displayName.split(' ')[0];

  useEffect(() => {
    let mounted = true;
    setIsLoadingChars(true);
    setLoadCharsError(null);

    fetchUserCharacters()
      .then((loadedChars) => {
        if (!mounted) return;
        setCharacters(Array.isArray(loadedChars) ? loadedChars : []);
      })
      .catch((err) => {
        if (mounted) {
          setLoadCharsError(err?.message || 'Could not load your companions.');
          setCharacters([]);
        }
      })
      .finally(() => {
        if (mounted) setIsLoadingChars(false);
      });

    fetchCompanionTemplates().then((res) => {
      if (!mounted) return;
      if (res.success && Array.isArray(res.templates) && res.templates.length === 5) {
        setShowcaseTemplates(res.templates);
      }
    });

    fetchIdentityPreference().then((res) => {
      if (!mounted) return;
      if (res.success) {
        setIdentityState(res);
        if (res.userAvatarGender) {
          writeCachedIdentityPreference(user?.id, res.userAvatarGender);
        }
      }
    });

    return () => {
      mounted = false;
    };
  }, [user?.id]);

  const handleSelectUserAvatar = async (nextGender) => {
    if (isSavingIdentity) return;
    setIsSavingIdentity(true);
    setIdentityError(null);
    const res = await saveIdentityPreference(nextGender);
    if (res.success) {
      invalidateScope('two_char_female_friend');
      invalidateScope('two_char_male_friend');
      removeThread('two_char_female_friend');
      removeThread('two_char_male_friend');
      setIdentityState(res);
      writeCachedIdentityPreference(user?.id, res.userAvatarGender);
    } else {
      setIdentityError(res.error || 'Could not update visual avatar preference.');
    }
    setIsSavingIdentity(false);
  };

  const handleLogout = async () => {
    await logout();
    navigate('/login', { replace: true });
  };

  const navItems = [
    { id: 'home', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'characters', label: 'Your Companions', icon: Users },
    { id: 'companion', label: 'Conversation', icon: MessageSquare, route: '/practice' },
    { id: 'settings', label: 'Settings', icon: Settings }
  ];

  const openConversationFor = (char = null, mode = 'voice', { conversationMode = null } = {}) => {
    const resolvedMode =
      conversationMode || (char?.id ? 'saved_companion' : identityState?.configured ? 'two_character' : 'default');
    const resolvedChar = resolvedMode === 'two_character' ? null : char;
    const prevKey = getThreadKey(
      isTwoCharModalOpen ? null : activeChatChar,
      activeConversationMode,
      identityState
    );
    const key = getThreadKey(resolvedChar, resolvedMode, identityState);
    if (prevKey && prevKey !== key) {
      invalidateScope(prevKey);
    }
    const targetMemScopeId =
      resolvedMode === 'two_character' && identityState?.configured && identityState?.aiCompanion?.template_id
        ? `__two_character__:${identityState.aiCompanion.template_id}`
        : resolvedChar?.id || null;
    ensureThread(key, targetMemScopeId);
    setActiveChatChar(resolvedChar);
    setActiveConversationMode(resolvedMode);
    setCompanionViewMode(mode);
    setCompanionModalOpen(true);

    if (targetMemScopeId) {
      hydrateCompanionMemory(targetMemScopeId, key);
    }
  };

  const openDefaultConversation = (mode = 'voice') => {
    const target = resolveDefaultConversationTarget(identityState, characters);
    openConversationFor(target.character, mode, { conversationMode: target.mode });
  };

  const handleCharacterCreated = (newChar) => {
    if (!newChar?.id) return;
    setCharacters((prev) => [newChar, ...prev.filter((c) => c.id !== newChar.id)]);
  };

  const openInspectModal = (char) => {
    setInspect2DAnimState('idle');
    setInspectChar(char);
  };

  const openRenameModal = (char) => {
    setRenameTarget(char);
    setRenameValue(char?.name || '');
    setRenameLanguage(char?.language || 'Auto');
    setRenameError(null);
  };

  const handleConfirmRename = async (e) => {
    e?.preventDefault();
    if (!renameTarget?.id || isRenaming) return;

    const cleanName = renameValue.trim();
    if (!cleanName) {
      setRenameError('Companion name cannot be empty.');
      return;
    }
    if (cleanName.length > 60) {
      setRenameError('Companion name must be 60 characters or fewer.');
      return;
    }

    setIsRenaming(true);
    setRenameError(null);

    try {
      const updated = await updateCompanionRecord(renameTarget.id, {
        name: cleanName,
        language: renameLanguage
      });
      setCharacters((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
      if (activeChatChar?.id === updated.id) {
        setActiveChatChar(updated);
      }
      if (inspectChar?.id === updated.id) {
        setInspectChar(updated);
      }
      setRenameTarget(null);
    } catch (err) {
      setRenameError(err?.message || 'Failed to update companion.');
    } finally {
      setIsRenaming(false);
    }
  };

  const handleConfirmDelete = async () => {
    if (!charToDelete) return;
    const targetId = charToDelete.id;
    await removeCharacterRecord(targetId);
    setCharacters((prev) => prev.filter((c) => c.id !== targetId));
    removeThread(`char_${targetId}`);
    if (activeChatChar?.id === targetId) {
      setCompanionModalOpen(false);
      setActiveChatChar(null);
    }
    if (inspectChar?.id === targetId) {
      setInspectChar(null);
    }
    setCharToDelete(null);
  };

  const activeThread = companionThreads[activeThreadKey] || {
    conversationId: createThreadId(activeMemoryScopeId),
    messages: [],
    facts: [],
    factItems: []
  };

  const handleCompanionMessagesChange = (nextMessages) => {
    updateCompanionMessages(activeThreadKey, activeMemoryScopeId, nextMessages);
  };

  const handleUpdateActiveMemoryFact = async (factId, nextText) => {
    if (!activeMemoryScopeId) return { success: false, error: 'No companion selected.' };
    return updateMemoryFact(activeMemoryScopeId, activeThreadKey, factId, nextText);
  };

  const handleDeleteActiveMemoryFact = async (factId) => {
    if (!activeMemoryScopeId) return { success: false, error: 'No companion selected.' };
    return deleteMemoryFact(activeMemoryScopeId, activeThreadKey, factId);
  };

  const handleClearActiveMemory = async () => {
    if (!activeMemoryScopeId) return { success: false, error: 'No companion selected.' };
    return clearMemory(activeMemoryScopeId, activeThreadKey);
  };

  const renderCardArtwork = (char) => {
    if (char?.character_type === '2d' && char?.image_url) {
      return (
        <div className="companion-card-artwork">
          <CharacterViewer2D
            character={char}
            variant="stage"
            showMetadataBadge={false}
            compact={true}
            height="100%"
          />
        </div>
      );
    }

    if (char?.concept_preview_url) {
      return (
        <div className="companion-card-artwork" style={{ padding: '0.5rem' }}>
          <AuthenticatedConceptImage
            src={char.concept_preview_url}
            alt={char.name || 'Companion artwork'}
            compactFallbackText={(char?.name || 'C').charAt(0).toUpperCase()}
            style={{ width: '100%', height: '100%', objectFit: 'contain' }}
          />
        </div>
      );
    }

    return (
      <div
        className="companion-card-artwork"
        style={{
          fontFamily: 'var(--font-serif)',
          fontSize: '2rem',
          fontWeight: 600,
          color: '#384632',
          background: char?.avatarColor || char?.avatar_color || '#E8ECE3'
        }}
      >
        {(char?.name || 'C').charAt(0).toUpperCase()}
      </div>
    );
  };

  const renderCompanionCard = (char) => (
    <div
      key={char.id}
      style={{
        background: 'var(--color-white)',
        border: '1px solid var(--color-border)',
        borderRadius: '16px',
        padding: '1.1rem',
        display: 'flex',
        flexDirection: 'column',
        gap: '0.9rem',
        boxShadow: 'var(--shadow-subtle)'
      }}
    >
      {renderCardArtwork(char)}

      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '0.5rem' }}>
        <div style={{ minWidth: 0 }}>
          <span
            style={{
              display: 'inline-block',
              fontSize: '0.6875rem',
              textTransform: 'uppercase',
              letterSpacing: '0.07em',
              color: '#5B6E52',
              fontWeight: 600
            }}
          >
            {formatCompanionCategory(char)}
          </span>
          <h3
            style={{
              fontSize: '1.2rem',
              fontWeight: 600,
              color: 'var(--color-text-main)',
              margin: '0.15rem 0 0',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap'
            }}
          >
            {char?.name || 'AI Companion'}
          </h3>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.2rem', flexShrink: 0 }}>
          <button
            type="button"
            onClick={() => openRenameModal(char)}
            title="Rename Companion"
            aria-label={`Rename ${char?.name || 'companion'}`}
            style={{
              border: 'none',
              background: 'transparent',
              color: '#6A6D63',
              padding: '6px',
              borderRadius: '6px',
              cursor: 'pointer'
            }}
          >
            <Pencil size={15} />
          </button>
          <button
            type="button"
            onClick={() => setCharToDelete(char)}
            title="Remove Companion"
            aria-label={`Delete ${char?.name || 'companion'}`}
            style={{
              border: 'none',
              background: 'transparent',
              color: '#A0A29C',
              padding: '6px',
              borderRadius: '6px',
              cursor: 'pointer'
            }}
          >
            <Trash2 size={15} />
          </button>
        </div>
      </div>

      <p
        style={{
          margin: 0,
          fontSize: '0.8125rem',
          color: 'var(--color-text-secondary)',
          lineHeight: 1.45,
          minHeight: '2.35rem'
        }}
      >
        {char?.personality || 'Friendly, supportive personal companion'}
      </p>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          fontSize: '0.75rem',
          color: '#627052',
          fontWeight: 500,
          borderTop: '1px solid var(--color-border)',
          paddingTop: '0.65rem'
        }}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
          <Globe size={13} />
          {char?.language || 'Auto'}
        </span>
        <button
          type="button"
          onClick={() => openInspectModal(char)}
          style={{
            border: 'none',
            background: 'transparent',
            color: '#4A4B45',
            fontSize: '0.75rem',
            fontWeight: 600,
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.3rem',
            cursor: 'pointer'
          }}
        >
          <Eye size={13} />
          <span>Preview</span>
        </button>
      </div>

      <button
        type="button"
        className="btn btn--primary"
        onClick={() => openConversationFor(char, 'voice')}
        style={{ width: '100%', borderRadius: '10px', height: '2.6rem', fontSize: '0.875rem' }}
      >
        <MessageSquare size={15} />
        <span>Start Conversation</span>
      </button>
    </div>
  );

  return (
    <div className="dash-shell">
      {/* Sidebar Navigation */}
      <aside
        className={`dash-sidebar ${mobileMenuOpen ? 'dash-sidebar--open' : ''}`}
        aria-label="Dashboard Navigation"
      >
        <div className="dash-sidebar__inner">
          <div className="dash-sidebar__header">
            <BrandLogo size="md" showEmblem={true} asLink={false} />
            <button
              type="button"
              className="dash-mobile-close"
              onClick={() => setMobileMenuOpen(false)}
              aria-label="Close navigation menu"
            >
              <X size={18} />
            </button>
          </div>

          <nav className="dash-nav" aria-label="Main Menu">
            <ul className="dash-nav__list">
              {navItems.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={`dash-nav__link ${isActive ? 'dash-nav__link--active' : ''}`}
                      onClick={() => {
                        if (item.route) {
                          setMobileMenuOpen(false);
                          navigate(item.route);
                          return;
                        }
                        setActiveTab(item.id);
                        setMobileMenuOpen(false);
                      }}
                    >
                      <Icon size={18} className="dash-nav__icon" aria-hidden="true" />
                      <span className="dash-nav__label">{item.label}</span>
                      {item.id === 'characters' && characters.length > 0 && (
                        <span
                          style={{
                            background: '#EAEBE6',
                            color: '#252623',
                            fontSize: '0.6875rem',
                            fontWeight: 600,
                            padding: '1px 7px',
                            borderRadius: '10px'
                          }}
                        >
                          {characters.length}
                        </span>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          </nav>

          <div className="dash-sidebar__footer">
            <div className="dash-user-profile">
              <div className="dash-user-avatar" aria-hidden="true">
                {displayName.charAt(0).toUpperCase()}
              </div>
              <div className="dash-user-info">
                <span className="dash-user-name">{displayName}</span>
                <span className="dash-user-email">{user?.email || 'user@asteria.app'}</span>
              </div>
              <button
                type="button"
                className="dash-logout-btn"
                onClick={handleLogout}
                title="Sign out"
                aria-label="Sign out"
              >
                <LogOut size={16} />
              </button>
            </div>
          </div>
        </div>
      </aside>

      {mobileMenuOpen && (
        <div
          className="dash-backdrop"
          onClick={() => setMobileMenuOpen(false)}
          role="presentation"
        />
      )}

      <div className="dash-main-wrap">
        <header className="dash-mobile-bar">
          <button
            type="button"
            className="dash-hamburger"
            onClick={() => setMobileMenuOpen(true)}
            aria-label="Open menu"
          >
            <Menu size={20} />
          </button>
          <BrandLogo size="sm" showEmblem={true} asLink={false} />
          <div style={{ width: 20 }} />
        </header>

        <main className="dash-viewport">
          {/* 1. DASHBOARD HOME TAB */}
          {activeTab === 'home' && (
            <div className="dash-content">
              <section className="dash-mascot-banner" aria-label="Welcome greeting">
                <div className="dash-mascot-banner__decor" aria-hidden="true" />
                <div className="dash-mascot-banner__content">
                  <span
                    style={{
                      display: 'inline-block',
                      fontSize: '0.72rem',
                      fontWeight: 600,
                      letterSpacing: '0.08em',
                      textTransform: 'uppercase',
                      color: '#5B6E52',
                      marginBottom: '0.4rem'
                    }}
                  >
                    Your Personal Anime AI Friend
                  </span>
                  <h1 className="dash-mascot-banner__title">
                    Welcome back, {firstName}.
                  </h1>
                  <p className="dash-mascot-banner__subtitle">
                    Choose from ASTERIA&apos;s five anime AI companions, name them your way, and start natural conversations in English, Tamil, or Thanglish.
                  </p>
                  <div style={{ marginTop: '0.9rem', display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn--primary"
                      onClick={() => openCreateCompanionModal(null)}
                      style={{ height: '2.75rem', borderRadius: '10px' }}
                    >
                      <Plus size={16} aria-hidden="true" />
                      <span>Choose your Friend</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary"
                      onClick={() => openDefaultConversation('voice')}
                      style={{ height: '2.75rem', borderRadius: '10px' }}
                    >
                      <Mic size={16} aria-hidden="true" />
                      <span>
                        {identityState?.configured && identityState?.aiCompanion
                          ? `Talk to ${identityState.aiCompanion.label}`
                          : characters[0]
                            ? `Talk to ${characters[0].name}`
                            : 'Talk to ASTERIA'}
                      </span>
                    </button>
                    {characters.length > 0 && (
                      <button
                        type="button"
                        className="btn btn--secondary"
                        onClick={() => setActiveTab('characters')}
                        style={{ height: '2.75rem', borderRadius: '10px' }}
                      >
                        <span>Your Companions ({characters.length})</span>
                      </button>
                    )}
                  </div>
                </div>
              </section>

              {loadCharsError && (
                <div
                  role="alert"
                  style={{
                    background: '#FDF5F4',
                    border: '1px solid #EAD0CC',
                    borderRadius: '12px',
                    padding: '0.9rem 1.1rem',
                    fontSize: '0.875rem',
                    color: '#732A20'
                  }}
                >
                  {loadCharsError}
                </div>
              )}

              <CompanionShowcaseGrid
                templates={showcaseTemplates}
                onSelectTemplate={openCreateCompanionModal}
              />

              {isLoadingChars ? (
                <div style={{ display: 'flex', justifyContent: 'center', padding: '1.75rem' }}>
                  <div className="btn__spinner" style={{ width: 28, height: 28, borderTopColor: '#252623' }} />
                </div>
              ) : characters.length === 0 ? (
                <section
                  aria-label="Your saved companions"
                  style={{
                    background: 'var(--color-white)',
                    border: '1px solid var(--color-border)',
                    borderRadius: '14px',
                    padding: '1.15rem 1.35rem',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '1rem',
                    flexWrap: 'wrap'
                  }}
                >
                  <div>
                    <h2 className="font-serif" style={{ fontSize: '1.2rem', fontWeight: 600, margin: 0, color: 'var(--color-text-main)' }}>
                      Your Companions (0)
                    </h2>
                    <p style={{ margin: '0.2rem 0 0', fontSize: '0.84rem', color: 'var(--color-text-secondary)' }}>
                      Pick any of the five starter templates above and customize their name to create your first companion.
                    </p>
                  </div>
                  <button
                    type="button"
                    className="btn btn--primary"
                    onClick={() => openCreateCompanionModal('male_friend')}
                    style={{ borderRadius: '10px' }}
                  >
                    <Plus size={16} aria-hidden="true" />
                    <span>Choose your Friend</span>
                  </button>
                </section>
              ) : (
                <section aria-label="Your saved companions" style={{ marginTop: '0.35rem' }}>
                  <div className="dash-header-row" style={{ marginBottom: '1.1rem' }}>
                    <div>
                      <span className="showcase-eyebrow">Saved Personal Companions</span>
                      <h2 className="font-serif" style={{ fontSize: '1.45rem', fontWeight: 600, color: 'var(--color-text-main)', margin: 0 }}>
                        Your Companions ({characters.length})
                      </h2>
                      <p style={{ fontSize: '0.84rem', color: 'var(--color-text-secondary)', marginTop: '0.2rem' }}>
                        Select any saved friend to converse, preview reactions, rename, or remove.
                      </p>
                    </div>
                    <button
                      type="button"
                      className="btn btn--secondary"
                      onClick={() => openCreateCompanionModal(null)}
                      style={{ borderRadius: '10px' }}
                    >
                      <Plus size={16} aria-hidden="true" />
                      <span>Add Companion</span>
                    </button>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: '1.25rem' }}>
                    {characters.map((char) => renderCompanionCard(char))}
                  </div>
                </section>
              )}
            </div>
          )}

          {/* 2. YOUR COMPANIONS TAB */}
          {activeTab === 'characters' && (
            <div className="dash-content">
              <div className="dash-header-row">
                <div>
                  <h1 className="dash-welcome__title font-serif">Your Companions</h1>
                  <p className="dash-welcome__subtitle">
                    Manage your personal anime AI friends, customize names, and start conversations.
                  </p>
                </div>

                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => setCreateModalOpen(true)}
                  style={{ borderRadius: '10px' }}
                >
                  <Plus size={16} aria-hidden="true" />
                  <span>Choose your Friend</span>
                </button>
              </div>

              {isLoadingChars ? (
                <div style={{ display: 'flex', justifyContent: 'center', padding: '4rem' }}>
                  <div className="btn__spinner" style={{ width: 32, height: 32, borderTopColor: '#252623' }} />
                </div>
              ) : characters.length === 0 ? (
                <div className="character-create-card">
                  <div className="character-create-card__inner">
                    <h2 className="character-create-card__headline font-serif">No Companions Yet</h2>
                    <p className="character-create-card__description">
                      Choose one of ASTERIA&apos;s five predefined companions and name your AI friend to get started.
                    </p>
                    <button
                      type="button"
                      className="btn btn--primary"
                      onClick={() => setCreateModalOpen(true)}
                    >
                      <Plus size={18} />
                      <span>Choose your Friend</span>
                    </button>
                  </div>
                </div>
              ) : (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: '1.35rem' }}>
                  {characters.map((char) => renderCompanionCard(char))}
                </div>
              )}
            </div>
          )}

          {/* 3. SETTINGS TAB */}
          {activeTab === 'settings' && (
            <div className="dash-content">
              <div>
                <h1 className="dash-welcome__title font-serif">Settings</h1>
                <p className="dash-welcome__subtitle">
                  Configure your conversational language preferences and account settings.
                </p>
              </div>

              <div className="settings-card">
                <h3 className="settings-section-title">Your Visual Avatar (Two-Character Mode)</h3>
                <p className="settings-section-desc">
                  Choose Male or Female as your visual avatar. Your opposite-gender companion serves as the sole AI speaker with their own voice, personality, and memory.
                </p>

                <div className="language-selector" role="group" aria-label="Select your visual avatar">
                  <button
                    type="button"
                    className={`language-pill ${identityState.userAvatarGender === 'male' ? 'language-pill--active' : ''}`}
                    onClick={() => handleSelectUserAvatar('male')}
                    disabled={isSavingIdentity}
                    aria-pressed={identityState.userAvatarGender === 'male'}
                  >
                    <span>Male Avatar</span>
                  </button>
                  <button
                    type="button"
                    className={`language-pill ${identityState.userAvatarGender === 'female' ? 'language-pill--active' : ''}`}
                    onClick={() => handleSelectUserAvatar('female')}
                    disabled={isSavingIdentity}
                    aria-pressed={identityState.userAvatarGender === 'female'}
                  >
                    <span>Female Avatar</span>
                  </button>
                </div>

                {identityState.configured && identityState.aiCompanion && (
                  <p style={{ fontSize: '0.8rem', color: '#384632', margin: '0.55rem 0 0' }}>
                    Your Avatar: <strong>{identityState.userAvatar?.label}</strong> • AI Companion (Sole Speaker):{' '}
                    <strong>{identityState.aiCompanion.label}</strong>
                  </p>
                )}

                {identityError && (
                  <p role="alert" style={{ fontSize: '0.8rem', color: '#732A20', margin: '0.45rem 0 0' }}>
                    {identityError}
                  </p>
                )}

                <div className="settings-divider" />

                <h3 className="settings-section-title">Default Conversation Language</h3>
                <p className="settings-section-desc">
                  Choose your default language for companion dialogues.
                </p>

                <div className="language-selector">
                  <button
                    type="button"
                    className={`language-pill ${selectedLanguage === 'Auto' ? 'language-pill--active' : ''}`}
                    onClick={() => handleDefaultLanguageChange('Auto')}
                  >
                    <Globe size={16} aria-hidden="true" />
                    <span>Auto</span>
                  </button>
                  <button
                    type="button"
                    className={`language-pill ${selectedLanguage === 'English' ? 'language-pill--active' : ''}`}
                    onClick={() => handleDefaultLanguageChange('English')}
                  >
                    <Globe size={16} aria-hidden="true" />
                    <span>English</span>
                  </button>
                  <button
                    type="button"
                    className={`language-pill ${selectedLanguage === 'Tamil' ? 'language-pill--active' : ''}`}
                    onClick={() => handleDefaultLanguageChange('Tamil')}
                  >
                    <Globe size={16} aria-hidden="true" />
                    <span>தமிழ் (Tamil)</span>
                  </button>
                  <button
                    type="button"
                    className={`language-pill ${selectedLanguage === 'Thanglish' ? 'language-pill--active' : ''}`}
                    onClick={() => handleDefaultLanguageChange('Thanglish')}
                  >
                    <Globe size={16} aria-hidden="true" />
                    <span>Thanglish</span>
                  </button>
                </div>

                <div className="settings-divider" />

                <h3 className="settings-section-title">Account Information</h3>
                <div className="settings-info-grid">
                  <div className="settings-info-item">
                    <span className="settings-info-label">Name</span>
                    <span className="settings-info-value">{displayName}</span>
                  </div>
                  <div className="settings-info-item">
                    <span className="settings-info-label">Email</span>
                    <span className="settings-info-value">{user?.email || 'user@asteria.app'}</span>
                  </div>
                </div>

                <div className="settings-divider" />

                <div className="settings-action-row">
                  <button
                    type="button"
                    className="btn btn--secondary"
                    onClick={handleLogout}
                  >
                    <LogOut size={16} aria-hidden="true" />
                    <span>Sign Out</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>

      {/* PREDEFINED COMPANION SELECTOR MODAL */}
      <CharacterCreatorModal
        isOpen={createModalOpen}
        onClose={() => {
          setCreateModalOpen(false);
          setInitialCreateTemplateId(null);
        }}
        onCharacterCreated={handleCharacterCreated}
        defaultLanguage={selectedLanguage}
        initialTemplateId={initialCreateTemplateId}
      />

      {/* RENAME / CUSTOMIZE COMPANION MODAL */}
      {renameTarget && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="rename-dialog-title">
          <div className="modal-card" style={{ maxWidth: 460 }}>
            <div className="modal-header">
              <div>
                <h3 id="rename-dialog-title" className="modal-title font-serif" style={{ fontSize: '1.25rem' }}>
                  Rename Companion
                </h3>
                <p className="modal-subtitle">
                  {formatCompanionCategory(renameTarget)} • Personalize your AI friend&apos;s name
                </p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setRenameTarget(null)}
                disabled={isRenaming}
                aria-label="Cancel rename"
              >
                <X size={18} />
              </button>
            </div>

            <form onSubmit={handleConfirmRename}>
              <div className="modal-body" style={{ gap: '0.9rem' }}>
                <div>
                  <label
                    htmlFor="rename-companion-input"
                    style={{ display: 'block', fontSize: '0.8125rem', fontWeight: 600, color: '#252623', marginBottom: '0.35rem' }}
                  >
                    Companion Name
                  </label>
                  <input
                    id="rename-companion-input"
                    type="text"
                    className="form-field__input"
                    value={renameValue}
                    onChange={(e) => {
                      setRenameValue(e.target.value);
                      if (renameError) setRenameError(null);
                    }}
                    maxLength={60}
                    autoFocus
                  />
                </div>

                <div>
                  <label
                    htmlFor="rename-companion-language"
                    style={{ display: 'block', fontSize: '0.8125rem', fontWeight: 600, color: '#252623', marginBottom: '0.35rem' }}
                  >
                    Language
                  </label>
                  <select
                    id="rename-companion-language"
                    className="form-field__input"
                    value={renameLanguage}
                    onChange={(e) => setRenameLanguage(e.target.value)}
                  >
                    <option value="Auto">Auto (English / தமிழ் / Thanglish)</option>
                    <option value="English">English</option>
                    <option value="Tamil">Tamil (தமிழ்)</option>
                    <option value="Thanglish">Thanglish</option>
                  </select>
                </div>

                {renameError && (
                  <div role="alert" style={{ fontSize: '0.8rem', color: '#8B2C21', background: '#FDF5F4', border: '1px solid #EAD0CC', padding: '0.6rem 0.8rem', borderRadius: '8px' }}>
                    {renameError}
                  </div>
                )}
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => setRenameTarget(null)}
                  disabled={isRenaming}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn--primary"
                  disabled={isRenaming || !renameValue.trim() || renameValue.trim().length > 60}
                  style={{ borderRadius: '10px' }}
                >
                  <Check size={15} />
                  <span>{isRenaming ? 'Saving...' : 'Save Name'}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* 2D COMPANION INSPECTION MODAL */}
      {inspectChar && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="inspect-title">
          <div className="modal-card" style={{ maxWidth: 640 }}>
            <div className="modal-header">
              <div>
                <h3 id="inspect-title" style={{ margin: 0, fontSize: '1.25rem', fontWeight: 600 }}>
                  {inspectChar?.name || 'AI Companion'}
                </h3>
                <span style={{ fontSize: '0.75rem', color: '#627052', fontWeight: 500 }}>
                  {formatCompanionCategory(inspectChar)} • {inspectChar?.language || 'Auto'}
                </span>
              </div>

              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setInspectChar(null)}
                aria-label="Close inspection"
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-body" style={{ padding: '1rem' }}>
              {inspectChar.character_type === '2d' && inspectChar.image_url ? (
                <>
                  <CharacterViewer2D
                    character={inspectChar}
                    isSpeaking={inspect2DAnimState === 'speaking'}
                    animationState={inspect2DAnimState}
                    speechAmplitude={inspect2DAnimState === 'speaking' ? 0.45 : 0}
                    expression={['happy', 'sad', 'surprised'].includes(inspect2DAnimState) ? inspect2DAnimState : 'neutral'}
                    height="330px"
                  />

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.75rem', marginTop: '1rem' }}>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Template</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {formatCompanionCategory(inspectChar)}
                      </strong>
                    </div>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Language</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {inspectChar.language || 'Auto'}
                      </strong>
                    </div>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Personality</span>
                      <strong style={{ fontSize: '0.8rem', color: '#2B4223' }}>
                        {inspectChar.personality || 'Friendly'}
                      </strong>
                    </div>
                  </div>

                  <div style={{ marginTop: '0.85rem', background: '#F7F6F2', border: '1px solid var(--color-border)', borderRadius: '10px', padding: '0.85rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
                    <span style={{ fontSize: '0.75rem', fontWeight: 600, color: '#252623' }}>
                      Expressions
                    </span>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                      {SUPPORTED_2D_ANIMATION_STATES.map((stateName) => (
                        <button
                          key={stateName}
                          type="button"
                          onClick={() => setInspect2DAnimState(stateName)}
                          style={{
                            fontSize: '0.72rem',
                            padding: '0.24rem 0.6rem',
                            borderRadius: '999px',
                            border: '1px solid var(--color-border)',
                            background: inspect2DAnimState === stateName ? '#252623' : '#FFFFFF',
                            color: inspect2DAnimState === stateName ? '#FFFFFF' : '#252623',
                            cursor: 'pointer',
                            textTransform: 'capitalize'
                          }}
                        >
                          {stateName}
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              ) : (
                <div style={{ padding: '2rem', textAlign: 'center', color: '#77786F', fontSize: '0.875rem' }}>
                  No 2D companion artwork is attached to this record.
                </div>
              )}
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="btn btn--secondary"
                onClick={() => setInspectChar(null)}
              >
                Close
              </button>
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => {
                  const target = inspectChar;
                  setInspectChar(null);
                  openConversationFor(target, 'voice');
                }}
                style={{ borderRadius: '10px' }}
              >
                <MessageSquare size={16} />
                <span>Start Conversation</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* VOICE-FIRST & MESSAGE COMPANION MODAL */}
      {companionModalOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="chat-title">
          <div
            className="modal-card"
            style={{
              maxWidth: 880,
              width: '95vw',
              height: '84vh',
              display: 'flex',
              flexDirection: 'column',
              padding: 0,
              overflow: 'hidden'
            }}
          >
            <div
              className="modal-header"
              style={{ padding: '0.9rem 1.5rem', borderBottom: '1px solid var(--color-border)' }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div
                  style={{
                    width: 40,
                    height: 40,
                    borderRadius: '50%',
                    overflow: 'hidden',
                    background: activeChatChar?.avatarColor || activeChatChar?.avatar_color || '#E8ECE3',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontWeight: 600,
                    fontSize: '1.1rem',
                    fontFamily: 'var(--font-serif)'
                  }}
                >
                  {(() => {
                    const modalDisplayChar = isTwoCharModalOpen ? identityState?.aiCompanion : activeChatChar;
                    return modalDisplayChar?.character_type === '2d' && modalDisplayChar?.image_url ? (
                      <CharacterViewer2D
                        character={modalDisplayChar}
                        variant="avatar"
                        showMetadataBadge={false}
                        height="100%"
                      />
                    ) : modalDisplayChar?.image_url ? (
                      <CharacterViewer2D
                        character={{ ...modalDisplayChar, character_type: '2d' }}
                        variant="avatar"
                        showMetadataBadge={false}
                        height="100%"
                      />
                    ) : modalDisplayChar?.concept_preview_url ? (
                      <AuthenticatedConceptImage
                        src={modalDisplayChar.concept_preview_url}
                        alt={modalDisplayChar?.name || modalDisplayChar?.label || 'Companion'}
                        compactFallbackText={(modalDisplayChar?.name || modalDisplayChar?.label || 'A').charAt(0).toUpperCase()}
                        style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                      />
                    ) : (
                      (modalDisplayChar?.name || modalDisplayChar?.label || 'ASTERIA').charAt(0).toUpperCase()
                    );
                  })()}
                </div>
                <div>
                  <h3 id="chat-title" style={{ margin: 0, fontSize: '1.125rem', fontWeight: 600 }}>
                    {isTwoCharModalOpen
                      ? identityState?.aiCompanion?.label || 'AI Companion'
                      : activeChatChar?.name || 'ASTERIA Companion'}
                  </h3>
                  <span style={{ fontSize: '0.75rem', color: '#627052', fontWeight: 500 }}>
                    {isTwoCharModalOpen
                      ? 'Two-Character Park Bench • Sole AI Speaker'
                      : activeChatChar
                        ? `${formatCompanionCategory(activeChatChar)} • ${activeChatChar?.language || 'Auto'}`
                        : 'Personal AI Friend • English, தமிழ் & Thanglish'}
                  </span>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => {
                    const targetRoute = !isTwoCharModalOpen && activeChatChar?.id
                      ? `/practice/character/${activeChatChar.id}`
                      : '/practice';
                    setCompanionModalOpen(false);
                    navigate(targetRoute, {
                      state: {
                        initialMode: companionViewMode,
                        conversationMode: isTwoCharModalOpen
                          ? 'two_character'
                          : activeChatChar?.id
                            ? 'saved_companion'
                            : 'default',
                        useDefaultCompanion: isTwoCharModalOpen || !activeChatChar,
                        initialThread: activeThread
                      }
                    });
                  }}
                  style={{ height: '2rem', padding: '0 0.7rem', fontSize: '0.75rem', borderRadius: '8px' }}
                >
                  Full Screen
                </button>
                <button
                  type="button"
                  className="modal-close-btn"
                  onClick={() => {
                    invalidateScope(activeThreadKey);
                    setCompanionModalOpen(false);
                  }}
                  aria-label="Close conversation"
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
              <CompanionConversationView
                character={isTwoCharModalOpen ? null : activeChatChar}
                identityState={identityState}
                conversationMode={activeConversationMode}
                conversationId={activeThread.conversationId}
                messages={activeThread.messages}
                onMessagesChange={handleCompanionMessagesChange}
                viewMode={companionViewMode}
                onViewModeChange={setCompanionViewMode}
                compact={true}
                memoryFacts={activeThread.facts || []}
                memoryFactItems={activeThread.factItems || []}
                isLoadingMemory={loadingMemoryKey === activeThreadKey}
                memoryError={memoryErrorByKey[activeThreadKey] || null}
                onUpdateMemoryFact={activeMemoryScopeId ? handleUpdateActiveMemoryFact : null}
                onDeleteMemoryFact={activeMemoryScopeId ? handleDeleteActiveMemoryFact : null}
                onClearMemory={activeMemoryScopeId ? handleClearActiveMemory : null}
                isClearingMemory={isClearingMemory}
              />
            </div>
          </div>
        </div>
      )}

      {/* DELETE CONFIRMATION DIALOG */}
      {charToDelete && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="delete-dialog-title">
          <div className="modal-card" style={{ maxWidth: 440 }}>
            <div className="modal-header">
              <h3 id="delete-dialog-title" style={{ margin: 0, fontSize: '1.25rem', fontWeight: 600 }}>
                Remove Companion
              </h3>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setCharToDelete(null)}
                aria-label="Cancel removal"
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-body" style={{ padding: '1.25rem 0' }}>
              <p style={{ margin: 0, fontSize: '0.9375rem', color: '#55564E', lineHeight: 1.5 }}>
                Are you sure you want to remove <strong>{charToDelete.name}</strong> from your companions?
              </p>
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="btn btn--secondary"
                onClick={() => setCharToDelete(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn"
                onClick={handleConfirmDelete}
                style={{ background: '#D9534F', color: '#FFFFFF', borderRadius: '10px' }}
              >
                <Trash2 size={15} />
                <span>Remove Companion</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

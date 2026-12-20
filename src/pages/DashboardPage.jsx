import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../hooks/useAuth';
import BrandLogo from '../components/common/BrandLogo';
import AsteriaMascot from '../components/mascot/AsteriaMascot';
import CharacterCreatorModal from '../components/studio/CharacterCreatorModal';
import CharacterViewer3D from '../components/studio/CharacterViewer3D';
import AuthenticatedConceptImage from '../components/studio/AuthenticatedConceptImage';
import CompanionConversationView from '../components/studio/CompanionConversationView';
import {
  fetchUserCharacters,
  fetchUserConcepts,
  saveConceptCharacter,
  removeCharacterRecord
} from '../services/studioService';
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
  Volume2,
  Smile,
  Trash2,
  Eye,
  CheckCircle2,
  Sliders,
  Play
} from 'lucide-react';

export default function DashboardPage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState('home');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [selectedLanguage, setSelectedLanguage] = useState('English');
  const [mascotMood, setMascotMood] = useState('sitting');
  const [mascotQuote, setMascotQuote] = useState('Ready to create your 3D character?');

  // Real user-created characters loaded from backend / persistent storage
  const [characters, setCharacters] = useState([]);
  const [isLoadingChars, setIsLoadingChars] = useState(true);

  // Active Companion Conversation Modal (Voice-First + Message)
  const [companionModalOpen, setCompanionModalOpen] = useState(false);
  const [activeChatChar, setActiveChatChar] = useState(null);
  const [companionViewMode, setCompanionViewMode] = useState('voice');
  const [companionThreads, setCompanionThreads] = useState({});

  // 3D Model Inspection Modal
  const [inspectChar, setInspectChar] = useState(null);

  // Deletion confirm state
  const [charToDelete, setCharToDelete] = useState(null);

  const displayName = user?.name || 'Julian Vance';
  const firstName = displayName.split(' ')[0];

  // ----------------------------------------------------------------------------
  // Load real user characters & recover any previously approved owned concepts
  // ----------------------------------------------------------------------------
  useEffect(() => {
    let mounted = true;
    setIsLoadingChars(true);

    Promise.all([fetchUserCharacters(), fetchUserConcepts()])
      .then(async ([loadedChars, loadedConcepts]) => {
        if (!mounted) return;
        let nextChars = Array.isArray(loadedChars) ? [...loadedChars] : [];

        if (Array.isArray(loadedConcepts) && loadedConcepts.length > 0) {
          const unpromoted = loadedConcepts.filter(
            (cpt) =>
              cpt?.concept_id &&
              cpt.approved_for_phase4 &&
              cpt.image_exists &&
              !cpt.saved_character_id &&
              !nextChars.some((c) => c.concept_id === cpt.concept_id)
          );

          for (const cpt of unpromoted) {
            const recovered = await saveConceptCharacter(cpt.concept_id, {
              characterName: cpt.character_name || undefined
            });
            if (mounted && recovered?.success && recovered?.character) {
              const rc = recovered.character;
              nextChars = [
                rc,
                ...nextChars.filter((c) => c.id !== rc.id && c.concept_id !== rc.concept_id)
              ];
            }
          }
        }

        if (mounted) {
          setCharacters(nextChars);
        }
      })
      .catch((err) => {
        console.warn('Could not load characters:', err);
      })
      .finally(() => {
        if (mounted) setIsLoadingChars(false);
      });

    return () => {
      mounted = false;
    };
  }, []);

  const handleLogout = async () => {
    await logout();
    navigate('/login', { replace: true });
  };

  const navItems = [
    { id: 'home', label: 'Studio Overview', icon: LayoutDashboard },
    { id: 'characters', label: 'My Characters', icon: Users },
    { id: 'companion', label: 'Companion', icon: MessageSquare, route: '/practice' },
    { id: 'settings', label: 'Settings', icon: Settings }
  ];

  const getThreadKey = (char) => (char?.id ? `char_${char.id}` : 'default_asteria');

  const createThreadId = (char) => {
    const userPart = (user?.id || 'anon').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 14) || 'anon';
    const charPart = (char?.id || 'asteria').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 16) || 'asteria';
    const nonce = Math.random().toString(36).slice(2, 8);
    return `dash_${userPart}_${charPart}_${nonce}`.slice(0, 60);
  };

  const openConversationFor = (char = null, mode = 'voice') => {
    const key = getThreadKey(char);
    setCompanionThreads((prev) => {
      if (prev[key]?.conversationId) return prev;
      return {
        ...prev,
        [key]: {
          conversationId: createThreadId(char),
          messages: []
        }
      };
    });
    setActiveChatChar(char);
    setCompanionViewMode(mode);
    setCompanionModalOpen(true);
  };

  // ----------------------------------------------------------------------------
  // Character Creation Handler
  // ----------------------------------------------------------------------------
  const handleCharacterCreated = (newChar) => {
    if (!newChar?.id) return;
    setCharacters((prev) => [
      newChar,
      ...prev.filter(
        (c) => c.id !== newChar.id && (!newChar.concept_id || c.concept_id !== newChar.concept_id)
      )
    ]);
    setMascotMood('celebrating');
    setMascotQuote(`Welcome, ${newChar.name || 'Character'}! Character saved! ✦`);
    setTimeout(() => {
      setMascotMood('sitting');
    }, 4000);
  };

  // ----------------------------------------------------------------------------
  // Character Deletion Handler
  // ----------------------------------------------------------------------------
  const handleConfirmDelete = async () => {
    if (!charToDelete) return;
    const targetId = charToDelete.id;
    await removeCharacterRecord(targetId);
    setCharacters((prev) => prev.filter((c) => c.id !== targetId));
    setCharToDelete(null);
    setMascotMood('idle');
    setMascotQuote('Character removed. You can create another anytime! ✦');
  };

  const activeThreadKey = getThreadKey(activeChatChar);
  const activeThread = companionThreads[activeThreadKey] || {
    conversationId: createThreadId(activeChatChar),
    messages: []
  };

  const handleCompanionMessagesChange = (nextMessages) => {
    const key = getThreadKey(activeChatChar);
    setCompanionThreads((prev) => ({
      ...prev,
      [key]: {
        conversationId: prev[key]?.conversationId || activeThread.conversationId,
        messages: nextMessages
      }
    }));
  };

  return (
    <div className="dash-shell">
      {/* ====================================================================
          SIDEBAR
          ==================================================================== */}
      <aside className={`dash-sidebar ${mobileMenuOpen ? 'dash-sidebar--open' : ''}`}>
        <div className="dash-sidebar__inner">
          {/* ASTERIA Logo with 4-Point Star at top left */}
          <div className="dash-sidebar__header">
            <BrandLogo size="md" showEmblem={true} asLink={false} />
            <button
              type="button"
              className="dash-mobile-close"
              onClick={() => setMobileMenuOpen(false)}
              aria-label="Close navigation"
            >
              <X size={18} />
            </button>
          </div>

          {/* Navigation Links */}
          <nav className="dash-nav" aria-label="Main Navigation">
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

          {/* User Profile at bottom */}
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

      {/* Mobile Backdrop */}
      {mobileMenuOpen && (
        <div
          className="dash-backdrop"
          onClick={() => setMobileMenuOpen(false)}
          role="presentation"
        />
      )}

      {/* ====================================================================
          MAIN VIEWPORT
          ==================================================================== */}
      <div className="dash-main-wrap">
        {/* Mobile Header Bar */}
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
          {/* 1. HOME / STUDIO OVERVIEW TAB */}
          {activeTab === 'home' && (
            <div className="dash-content">
              {/* Mascot Companion Welcome Banner */}
              <section className="dash-mascot-banner" aria-label="Welcome greeting">
                <div className="dash-mascot-banner__decor" aria-hidden="true" />
                <div className="dash-mascot-banner__content">
                  <h1 className="dash-mascot-banner__title">
                    Welcome back, {firstName}.
                  </h1>
                  <p className="dash-mascot-banner__subtitle">
                    ASTERIA 3D Digital Human Studio. Upload reference photos, synthesize lifelike 3D characters, and engage in real-time voice and animated conversations in Tamil or English.
                  </p>
                  <div style={{ marginTop: '0.75rem', display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn--primary"
                      onClick={() => openConversationFor(null, 'voice')}
                      style={{ height: '2.75rem', borderRadius: '10px' }}
                    >
                      <Mic size={16} aria-hidden="true" />
                      <span>Talk to ASTERIA</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary"
                      onClick={() => openConversationFor(null, 'message')}
                      style={{ height: '2.75rem', borderRadius: '10px' }}
                    >
                      <MessageSquare size={16} aria-hidden="true" />
                      <span>Message</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary"
                      onClick={() => setCreateModalOpen(true)}
                      style={{ height: '2.75rem', borderRadius: '10px' }}
                    >
                      <Plus size={16} aria-hidden="true" />
                      <span>Create Character</span>
                    </button>
                    {characters.length > 0 && (
                      <button
                        type="button"
                        className="btn btn--secondary"
                        onClick={() => setActiveTab('characters')}
                        style={{ height: '2.75rem', borderRadius: '10px' }}
                      >
                        <span>View My Characters ({characters.length})</span>
                      </button>
                    )}
                  </div>
                </div>

                <div className="dash-mascot-banner__mascot">
                  <AsteriaMascot
                    page="dashboard"
                    variant="companion"
                    mood={mascotMood}
                    speechText={mascotQuote}
                    onInteract={() => {
                      setMascotMood('celebrating');
                      setMascotQuote('Bark! ✦ Ready to converse!');
                    }}
                  />
                </div>
              </section>

              {/* Prominent Create Your Character Section */}
              <section className="character-create-card" aria-label="Create your character">
                <div className="character-create-card__inner">
                  <div className="character-create-card__icon-wrap" aria-hidden="true">
                    <Sparkles size={28} className="character-create-card__icon" />
                  </div>

                  <h2 className="character-create-card__headline font-serif" style={{ fontSize: '1.875rem' }}>
                    Generate a Realistic 3D Human
                  </h2>
                  <p className="character-create-card__description">
                    Upload your portraits to craft a lifelike digital human with authentic voice synthesis in Tamil or English and expressive speech blendshapes.
                  </p>

                  <button
                    type="button"
                    className="btn btn--primary character-create-btn"
                    onClick={() => setCreateModalOpen(true)}
                    style={{ borderRadius: '12px', height: '3rem' }}
                  >
                    <Plus size={18} aria-hidden="true" />
                    <span>Launch Character Creator</span>
                  </button>
                </div>
              </section>

              {/* Characters Section (Real User Characters Only) */}
              {characters.length > 0 && (
                <div style={{ marginTop: '2rem' }}>
                  <div className="dash-header-row" style={{ marginBottom: '1.25rem' }}>
                    <div>
                      <h3 className="font-serif" style={{ fontSize: '1.5rem', fontWeight: 600, color: 'var(--color-text-main)' }}>
                        Your Characters ({characters.length})
                      </h3>
                      <p style={{ fontSize: '0.875rem', color: 'var(--color-text-secondary)', marginTop: '0.2rem' }}>
                        Ready for real-time bilingual voice and animated speech conversations
                      </p>
                    </div>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))', gap: '1.25rem' }}>
                    {characters.map((char) => (
                      <div
                        key={char.id}
                        style={{
                          background: 'var(--color-white)',
                          border: '1px solid var(--color-border)',
                          borderRadius: '16px',
                          padding: '1.5rem',
                          display: 'flex',
                          flexDirection: 'column',
                          justifyContent: 'space-between',
                          gap: '1rem',
                          boxShadow: 'var(--shadow-subtle)'
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                          <div
                            style={{
                              width: 52,
                              height: 52,
                              borderRadius: '50%',
                              overflow: 'hidden',
                              background: char.avatarColor || char.avatar_color || '#D8DFD2',
                              color: '#252623',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              fontWeight: 600,
                              fontSize: '1.25rem',
                              fontFamily: 'var(--font-serif)',
                              flexShrink: 0
                            }}
                          >
                            {char.concept_preview_url ? (
                              <AuthenticatedConceptImage
                                src={char.concept_preview_url}
                                alt={char.name || 'Character preview'}
                                compactFallbackText={(char?.name || 'C').charAt(0).toUpperCase()}
                                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                              />
                            ) : (
                              (char?.name || 'C').charAt(0).toUpperCase()
                            )}
                          </div>
                          <div style={{ flex: 1, minWidth: 0 }}>
                            <h4 style={{ fontSize: '1.125rem', fontWeight: 600, color: 'var(--color-text-main)', margin: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {char?.name || 'Untitled Character'}
                            </h4>
                            <span style={{ fontSize: '0.75rem', color: '#627052', fontWeight: 500 }}>
                              {char?.language || 'English'}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setCharToDelete(char)}
                            title="Delete Character"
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

                        <div style={{ fontSize: '0.8125rem', color: 'var(--color-text-secondary)', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                            <Volume2 size={14} />
                            <span>Voice: {char?.voice || 'Warm & Lifelike'}</span>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                            <Smile size={14} />
                            <span>
                              {char.model_url
                                ? `3D Asset: ${char.num_vertices ? `${char.num_vertices.toLocaleString()} Vertices` : (char.style ? `${char.style} 3D` : 'GLB Mesh')}`
                                : `Asset: ${char.style_label ? `${char.style_label} 2D Concept` : 'Approved 2D Concept'}`}
                            </span>
                          </div>
                        </div>

                        <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.25rem' }}>
                          <button
                            type="button"
                            className="btn btn--secondary"
                            onClick={() => setInspectChar(char)}
                            style={{ flex: 1, borderRadius: '10px', height: '2.5rem', fontSize: '0.8125rem' }}
                            title={char.model_url ? 'Inspect 3D Geometry' : 'Inspect Approved Concept'}
                          >
                            <Eye size={14} />
                            <span>{char.model_url ? 'Inspect 3D' : 'Inspect Concept'}</span>
                          </button>
                          <button
                            type="button"
                            className="btn btn--primary"
                            onClick={() => openConversationFor(char, 'voice')}
                            style={{ flex: 1.2, borderRadius: '10px', height: '2.5rem', fontSize: '0.8125rem' }}
                          >
                            <MessageSquare size={14} />
                            <span>Talk Now</span>
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 2. MY CHARACTERS TAB */}
          {activeTab === 'characters' && (
            <div className="dash-content">
              <div className="dash-header-row">
                <div>
                  <h1 className="dash-welcome__title font-serif">My Characters</h1>
                  <p className="dash-welcome__subtitle">
                    Manage and converse with your realistic 3D digital human characters.
                  </p>
                </div>

                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => setCreateModalOpen(true)}
                  style={{ borderRadius: '10px' }}
                >
                  <Plus size={16} aria-hidden="true" />
                  <span>New Character</span>
                </button>
              </div>

              {characters.length === 0 ? (
                /* Clean Empty State with Mascot Guide */
                <div className="characters-empty-state">
                  <AsteriaMascot
                    page="characters"
                    variant="guide"
                    mood="guiding"
                    speechText="Let’s create your first 3D character! ✦"
                  />
                  <h3 className="characters-empty-title font-serif" style={{ fontSize: '1.5rem', marginTop: '1rem' }}>
                    No characters created yet
                  </h3>
                  <p className="characters-empty-subtitle" style={{ maxWidth: 420 }}>
                    Upload reference photos to synthesize your first lifelike 3D digital human in Tamil or English.
                  </p>
                  <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', justifyContent: 'center', marginTop: '0.5rem' }}>
                    <button
                      type="button"
                      className="btn btn--primary"
                      onClick={() => navigate('/practice')}
                      style={{ borderRadius: '12px', height: '2.85rem' }}
                    >
                      <MessageSquare size={16} aria-hidden="true" />
                      <span>Talk or Message ASTERIA</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary"
                      onClick={() => setCreateModalOpen(true)}
                      style={{ borderRadius: '12px', height: '2.85rem' }}
                    >
                      <Plus size={16} aria-hidden="true" />
                      <span>Create Your First Character</span>
                    </button>
                  </div>
                </div>
              ) : (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))', gap: '1.5rem' }}>
                  {characters.map((char) => (
                    <div
                      key={char.id}
                      style={{
                        background: 'var(--color-white)',
                        border: '1px solid var(--color-border)',
                        borderRadius: '16px',
                        padding: '1.75rem',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '1.25rem',
                        boxShadow: 'var(--shadow-card)'
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '1.25rem' }}>
                        <div
                          style={{
                            width: 64,
                            height: 64,
                            borderRadius: '50%',
                            overflow: 'hidden',
                            background: char.avatarColor || char.avatar_color || '#D8DFD2',
                            color: '#252623',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            fontWeight: 600,
                            fontSize: '1.5rem',
                            fontFamily: 'var(--font-serif)',
                            boxShadow: '0 4px 12px rgba(0,0,0,0.04)',
                            flexShrink: 0
                          }}
                        >
                          {char.concept_preview_url ? (
                            <AuthenticatedConceptImage
                              src={char.concept_preview_url}
                              alt={char.name || 'Character preview'}
                              compactFallbackText={(char?.name || 'C').charAt(0).toUpperCase()}
                              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                            />
                          ) : (
                            (char?.name || 'C').charAt(0).toUpperCase()
                          )}
                        </div>
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <span style={{ fontSize: '0.6875rem', textTransform: 'uppercase', letterSpacing: '0.08em', color: '#77786F', fontWeight: 600 }}>
                            {char.tag || (char.model_url ? '3D Digital Human' : 'Approved Mascot Concept')}
                          </span>
                          <h3 style={{ fontSize: '1.25rem', fontWeight: 600, color: 'var(--color-text-main)', margin: '0.2rem 0', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {char?.name || 'Untitled Character'}
                          </h3>
                          <span style={{ fontSize: '0.8125rem', color: '#627052', fontWeight: 500, display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                            <Globe size={13} />
                            {char?.language || 'English'}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={() => setCharToDelete(char)}
                          title="Delete Character"
                          style={{
                            border: 'none',
                            background: 'transparent',
                            color: '#A0A29C',
                            padding: '6px',
                            borderRadius: '6px',
                            cursor: 'pointer'
                          }}
                        >
                          <Trash2 size={16} />
                        </button>
                      </div>

                      <div style={{ borderTop: '1px solid var(--color-border)', paddingTop: '1rem', fontSize: '0.875rem', color: 'var(--color-text-secondary)', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span>Voice Profile:</span>
                          <strong style={{ color: 'var(--color-text-main)' }}>{char?.voice || 'Warm & Lifelike'}</strong>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span>Personality:</span>
                          <strong style={{ color: 'var(--color-text-main)' }}>{char?.personality || 'Friendly & Conversational'}</strong>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span>{char.model_url ? '3D Geometry:' : 'Character Asset:'}</span>
                          <strong style={{ color: 'var(--color-text-main)' }}>
                            {char.model_url
                              ? (char.num_vertices ? `${char.num_vertices.toLocaleString()} verts` : 'Neural 3D GLB')
                              : (char.style_label ? `${char.style_label} 2D Concept` : 'Approved Concept (2D)')}
                          </strong>
                        </div>
                      </div>

                      <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.25rem' }}>
                        <button
                          type="button"
                          className="btn btn--secondary"
                          onClick={() => setInspectChar(char)}
                          style={{ flex: 1, borderRadius: '10px' }}
                        >
                          <Eye size={16} />
                          <span>{char.model_url ? 'Inspect 3D' : 'Inspect Concept'}</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn--primary"
                          onClick={() => openConversationFor(char, 'voice')}
                          style={{ flex: 1.3, borderRadius: '10px' }}
                        >
                          <MessageSquare size={16} />
                          <span>Talk Now</span>
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 3. SETTINGS TAB */}
          {activeTab === 'settings' && (
            <div className="dash-content">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <h1 className="dash-welcome__title font-serif">Settings</h1>
                  <p className="dash-welcome__subtitle">
                    Configure your conversational language preferences and account settings.
                  </p>
                </div>
                <AsteriaMascot
                  page="settings"
                  variant="small"
                  mood="idle"
                  speechText="Preferences saved! ✦"
                />
              </div>

              <div className="settings-card">
                <h3 className="settings-section-title">Default Conversation Language</h3>
                <p className="settings-section-desc">
                  Choose your default language for 3D character dialogues and responses.
                </p>

                <div className="language-selector">
                  <button
                    type="button"
                    className={`language-pill ${selectedLanguage === 'English' ? 'language-pill--active' : ''}`}
                    onClick={() => setSelectedLanguage('English')}
                  >
                    <Globe size={16} aria-hidden="true" />
                    <span>English</span>
                  </button>
                  <button
                    type="button"
                    className={`language-pill ${selectedLanguage === 'Tamil' ? 'language-pill--active' : ''}`}
                    onClick={() => setSelectedLanguage('Tamil')}
                  >
                    <Globe size={16} aria-hidden="true" />
                    <span>தமிழ் (Tamil)</span>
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

      {/* ====================================================================
          ASYNCHRONOUS 3D CHARACTER CREATOR STUDIO WIZARD MODAL
          ==================================================================== */}
      <CharacterCreatorModal
        isOpen={createModalOpen}
        onClose={() => setCreateModalOpen(false)}
        onCharacterCreated={handleCharacterCreated}
      />

      {/* ====================================================================
          3D MODEL / APPROVED CONCEPT INSPECTION MODAL
          ==================================================================== */}
      {inspectChar && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="inspect-title">
          <div className="modal-card" style={{ maxWidth: 680 }}>
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div
                  style={{
                    width: 40,
                    height: 40,
                    borderRadius: '50%',
                    overflow: 'hidden',
                    background: inspectChar.avatarColor || inspectChar.avatar_color || '#D8DFD2',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontWeight: 600,
                    fontFamily: 'var(--font-serif)'
                  }}
                >
                  {inspectChar.concept_preview_url ? (
                    <AuthenticatedConceptImage
                      src={inspectChar.concept_preview_url}
                      alt={inspectChar.name || 'Character'}
                      compactFallbackText={(inspectChar?.name || 'C').charAt(0).toUpperCase()}
                      style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                    />
                  ) : (
                    (inspectChar?.name || 'C').charAt(0).toUpperCase()
                  )}
                </div>
                <div>
                  <h3 id="inspect-title" style={{ margin: 0, fontSize: '1.25rem', fontWeight: 600 }}>
                    {inspectChar?.name || 'Character'} — {inspectChar.model_url ? '3D Geometry' : 'Approved Concept'}
                  </h3>
                  <span style={{ fontSize: '0.75rem', color: '#627052', fontWeight: 500 }}>
                    {inspectChar?.language || 'English'} • {inspectChar?.voice || 'Warm & Lifelike'}
                  </span>
                </div>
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
              {inspectChar.model_url ? (
                <>
                  <CharacterViewer3D
                    modelUrl={inspectChar.model_url}
                    characterName={inspectChar?.name || 'Character'}
                    height="380px"
                  />

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.75rem', marginTop: '1rem' }}>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Topology</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {inspectChar.num_vertices ? `${inspectChar.num_vertices.toLocaleString()} Vertices` : 'Neural 3D Mesh'}
                      </strong>
                    </div>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Polygons</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {inspectChar.num_triangles ? `${inspectChar.num_triangles.toLocaleString()} Triangles` : 'GLB Mesh'}
                      </strong>
                    </div>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Texture</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {inspectChar.texture_mode === 'ai_multiview_pbr' ? '360° AI PBR' : 'PBR Mapped'}
                      </strong>
                    </div>
                  </div>
                </>
              ) : inspectChar.concept_preview_url ? (
                <>
                  <div
                    style={{
                      background: '#F7F6F2',
                      border: '1px solid var(--color-border)',
                      borderRadius: '12px',
                      padding: '0.75rem',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      minHeight: 340
                    }}
                  >
                    <AuthenticatedConceptImage
                      src={inspectChar.concept_preview_url}
                      alt={`${inspectChar?.name || 'Character'} approved 2D concept`}
                      style={{ width: '100%', maxHeight: 380, objectFit: 'contain', display: 'block', borderRadius: '8px' }}
                    />
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.75rem', marginTop: '1rem' }}>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Style</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {inspectChar.style_label || inspectChar.style || 'Mascot'}
                      </strong>
                    </div>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>Reference</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        {inspectChar.image_type || 'PORTRAIT'}
                      </strong>
                    </div>
                    <div style={{ background: '#F7F6F2', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.6875rem', color: '#77786F', display: 'block' }}>3D Status</span>
                      <strong style={{ fontSize: '0.875rem', color: '#252623' }}>
                        Awaiting Phase 4
                      </strong>
                    </div>
                  </div>
                </>
              ) : (
                <div style={{ padding: '2rem', textAlign: 'center', color: '#77786F', fontSize: '0.875rem' }}>
                  No 3D model or concept image asset is currently attached to this character.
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
                <span>Talk With {inspectChar?.name || 'Character'}</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ====================================================================
          VOICE-FIRST & MESSAGE COMPANION MODAL
          ==================================================================== */}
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
            {/* Header */}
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
                    background: activeChatChar?.avatarColor || activeChatChar?.avatar_color || '#D8DFD2',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontWeight: 600,
                    fontSize: '1.1rem',
                    fontFamily: 'var(--font-serif)'
                  }}
                >
                  {activeChatChar?.concept_preview_url ? (
                    <AuthenticatedConceptImage
                      src={activeChatChar.concept_preview_url}
                      alt={activeChatChar?.name || 'Character'}
                      compactFallbackText={(activeChatChar?.name || 'A').charAt(0).toUpperCase()}
                      style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                    />
                  ) : (
                    (activeChatChar?.name || 'ASTERIA').charAt(0).toUpperCase()
                  )}
                </div>
                <div>
                  <h3 id="chat-title" style={{ margin: 0, fontSize: '1.125rem', fontWeight: 600 }}>
                    {activeChatChar?.name || 'ASTERIA Companion'}
                  </h3>
                  <span style={{ fontSize: '0.75rem', color: '#627052', fontWeight: 500 }}>
                    {activeChatChar
                      ? `${activeChatChar?.language || 'English'} • ${activeChatChar?.voice || 'Warm & Lifelike'}`
                      : 'Default Companion • English, தமிழ் & Thanglish'}
                  </span>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => {
                    const targetRoute = activeChatChar?.id
                      ? `/practice/character/${activeChatChar.id}`
                      : '/practice';
                    setCompanionModalOpen(false);
                    navigate(targetRoute, {
                      state: {
                        initialMode: companionViewMode,
                        useDefaultCompanion: !activeChatChar,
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
                  onClick={() => setCompanionModalOpen(false)}
                  aria-label="Close conversation"
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
              <CompanionConversationView
                character={activeChatChar}
                conversationId={activeThread.conversationId}
                messages={activeThread.messages}
                onMessagesChange={handleCompanionMessagesChange}
                viewMode={companionViewMode}
                onViewModeChange={setCompanionViewMode}
                compact={true}
              />
            </div>
          </div>
        </div>
      )}

      {/* ====================================================================
          DELETE CONFIRMATION DIALOG
          ==================================================================== */}
      {charToDelete && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="delete-dialog-title">
          <div className="modal-card" style={{ maxWidth: 440 }}>
            <div className="modal-header">
              <h3 id="delete-dialog-title" style={{ margin: 0, fontSize: '1.25rem', fontWeight: 600 }}>
                Delete Character
              </h3>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setCharToDelete(null)}
                aria-label="Cancel deletion"
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-body" style={{ padding: '1.25rem 0' }}>
              <p style={{ margin: 0, fontSize: '0.9375rem', color: '#55564E', lineHeight: 1.5 }}>
                Are you sure you want to delete <strong>{charToDelete.name}</strong>? Its 3D model geometry and conversation history will be permanently removed.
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
                <span>Delete Character</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

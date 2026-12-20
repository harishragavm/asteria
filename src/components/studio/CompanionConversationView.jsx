import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  Globe,
  MessageSquare,
  Mic,
  Send,
  Sparkles
} from 'lucide-react';
import AsteriaMascot from '../mascot/AsteriaMascot';
import CharacterViewer3D from './CharacterViewer3D';
import AuthenticatedConceptImage from './AuthenticatedConceptImage';
import { sendCompanionMessage } from '../../services/studioService';

/**
 * Shared Voice-First & Text Companion Conversation View.
 * Preserves conversationId, selected character (or default ASTERIA persona),
 * and active message history seamlessly when switching between Voice-First and Message views.
 */
export default function CompanionConversationView({
  character = null,
  conversationId,
  messages = [],
  onMessagesChange,
  viewMode = 'voice',
  onViewModeChange,
  language = null,
  compact = false
}) {
  const [inputValue, setInputValue] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [voiceNotice, setVoiceNotice] = useState(false);
  const [lastDetectedLang, setLastDetectedLang] = useState(null);

  const pendingRequestRef = useRef(false);
  const messagesEndRef = useRef(null);

  const displayName = character?.name || 'ASTERIA';
  const activeLanguageLabel = language || character?.language || 'English • தமிழ் • Thanglish';
  const isCharacterSelected = Boolean(character?.id);

  useEffect(() => {
    setChatError(null);
  }, [conversationId, character?.id]);

  useEffect(() => {
    if (viewMode === 'message' && messagesEndRef.current?.scrollIntoView) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages.length, viewMode, isSending]);

  const handleSetViewMode = (nextMode) => {
    setVoiceNotice(false);
    onViewModeChange?.(nextMode);
  };

  const handleSendText = async (e) => {
    e?.preventDefault();
    const userText = inputValue.trim();
    if (!userText || pendingRequestRef.current || isSending) return;

    pendingRequestRef.current = true;
    setIsSending(true);
    setChatError(null);
    setVoiceNotice(false);

    const priorHistory = Array.isArray(messages) ? [...messages] : [];
    const optimisticHistory = [...priorHistory, { role: 'user', content: userText }];
    onMessagesChange?.(optimisticHistory);
    setInputValue('');

    try {
      const res = await sendCompanionMessage({
        message: userText,
        history: priorHistory.slice(-12),
        conversationId,
        character,
        language
      });

      if (res.success && res.data?.reply) {
        const replyTurn = {
          role: 'assistant',
          content: res.data.reply,
          language: res.data.language || null
        };
        if (res.data.language) {
          setLastDetectedLang(res.data.language);
        }
        onMessagesChange?.([...optimisticHistory, replyTurn]);
      } else {
        setChatError(
          res.error || 'AI conversation service is currently unavailable. Please try again.'
        );
      }
    } catch {
      setChatError('Unable to reach the AI conversation service. Please verify backend connectivity.');
    } finally {
      pendingRequestRef.current = false;
      setIsSending(false);
    }
  };

  const handleVoiceMicClick = () => {
    setVoiceNotice((prev) => !prev);
  };

  const renderVisualAnchor = () => {
    if (character?.model_url) {
      return (
        <div style={{ width: '100%', height: compact ? 280 : 340, minHeight: 240 }}>
          <CharacterViewer3D
            modelUrl={character.model_url}
            characterName={displayName}
            isSpeaking={false}
            height="100%"
          />
        </div>
      );
    }

    if (character?.concept_preview_url) {
      return (
        <div
          style={{
            width: '100%',
            height: compact ? 260 : 320,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            background: '#F7F6F2',
            borderRadius: '14px',
            border: '1px solid var(--color-border)',
            padding: '0.75rem',
            overflow: 'hidden'
          }}
        >
          <AuthenticatedConceptImage
            src={character.concept_preview_url}
            alt={`${displayName} concept`}
            style={{ width: '100%', maxHeight: '100%', objectFit: 'contain', borderRadius: '10px' }}
          />
        </div>
      );
    }

    return (
      <div className="companion-mascot-stage">
        <AsteriaMascot
          page="dashboard"
          variant="companion"
          mood={isSending ? 'observing' : 'welcome'}
          speechText={
            messages.length > 0
              ? `Continuing chat with ${displayName}`
              : "Hi, I'm ASTERIA. Talk or message anytime."
          }
        />
      </div>
    );
  };

  const lastAssistantTurn = [...messages].reverse().find((m) => m.role === 'assistant');

  if (viewMode === 'voice') {
    return (
      <div className={`companion-voice-shell ${compact ? 'companion-voice-shell--compact' : ''}`}>
        {/* Top Context Bar */}
        <div className="companion-voice-topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
            <span className="companion-pill companion-pill--identity">
              <Sparkles size={13} aria-hidden="true" />
              <span>{isCharacterSelected ? 'Saved Character' : 'Default ASTERIA Companion'}</span>
            </span>
            <span className="companion-pill">
              <Globe size={13} aria-hidden="true" />
              <span>{lastDetectedLang || activeLanguageLabel}</span>
            </span>
          </div>

          <span
            className={`companion-status-badge ${chatError ? 'companion-status-badge--error' : ''}`}
            aria-live="polite"
          >
            {isSending ? 'Thinking...' : chatError ? 'Connection Attention' : 'Voice Ready Preview'}
          </span>
        </div>

        {/* Central Voice-First Companion Stage */}
        <div className="companion-voice-center">
          <div className="companion-visual-frame">{renderVisualAnchor()}</div>

          <div className="companion-identity-block">
            <h2 className="font-serif companion-title">{displayName}</h2>
            <p className="companion-subtitle">
              {character?.personality
                ? `${character.personality} • Real-time Tamil, English & Thanglish companion`
                : 'Your ASTERIA conversational companion — chat naturally in English, தமிழ் (Tamil), or Thanglish.'}
            </p>
          </div>

          {/* Active Session Continuity Preview */}
          {messages.length > 0 && (
            <div className="companion-continuity-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem' }}>
                <strong style={{ fontSize: '0.75rem', color: '#384632' }}>
                  Active Conversation ({messages.length} {messages.length === 1 ? 'turn' : 'turns'})
                </strong>
                <span style={{ fontSize: '0.6875rem', color: '#77786F', fontFamily: 'var(--font-mono, monospace)' }}>
                  Session preserved
                </span>
              </div>
              {lastAssistantTurn?.content && (
                <p
                  style={{
                    margin: '0.35rem 0 0',
                    fontSize: '0.8125rem',
                    color: '#4A4B45',
                    lineHeight: 1.45,
                    display: '-webkit-box',
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: 'vertical',
                    overflow: 'hidden'
                  }}
                >
                  {lastAssistantTurn.content}
                </p>
              )}
            </div>
          )}

          {/* Primary Controls: Distinct Microphone Control + Accessible Message Button */}
          <div className="companion-controls-row">
            <button
              type="button"
              className="companion-mic-control"
              onClick={handleVoiceMicClick}
              aria-label="Live voice interaction (coming soon)"
              title="Live voice interaction is not yet available"
            >
              <Mic size={22} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="btn btn--primary companion-message-btn"
              onClick={() => handleSetViewMode('message')}
            >
              <MessageSquare size={17} aria-hidden="true" />
              <span>{messages.length > 0 ? 'Continue Message' : 'Message'}</span>
            </button>
          </div>

          {/* Honest Voice Availability Notice */}
          <p className="companion-voice-hint" role="status">
            {voiceNotice
              ? `Live voice streaming is not yet enabled. Use Message to converse with ${displayName} right now.`
              : 'Voice interaction coming soon — click Message to start or continue a text conversation.'}
          </p>
        </div>
      </div>
    );
  }

  /* ============================================================================
     TEXT CONVERSATION INTERFACE (mode === 'message')
     ============================================================================ */
  return (
    <div className={`companion-chat-shell ${compact ? 'companion-chat-shell--compact' : ''}`}>
      {/* Left Visual Column on Wide Screens */}
      <div className="companion-chat-sidebar">
        {renderVisualAnchor()}
        <div style={{ textAlign: 'center', marginTop: '0.5rem' }}>
          <div style={{ fontSize: '0.9375rem', fontWeight: 600, color: '#252623' }}>{displayName}</div>
          <div style={{ fontSize: '0.75rem', color: '#77786F', marginTop: '0.15rem' }}>
            {isCharacterSelected ? `${activeLanguageLabel}` : 'Default ASTERIA Companion'}
          </div>
        </div>
        <button
          type="button"
          className="btn btn--secondary"
          onClick={() => handleSetViewMode('voice')}
          style={{ width: '100%', borderRadius: '10px', marginTop: 'auto' }}
        >
          <ArrowLeft size={15} aria-hidden="true" />
          <span>Voice View</span>
        </button>
      </div>

      {/* Right Chat Thread & Composer */}
      <div className="studio-chat-panel" style={{ border: 'none', borderRadius: 0, boxShadow: 'none', minHeight: 0, height: '100%' }}>
        <div className="studio-chat-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', minWidth: 0 }}>
            <button
              type="button"
              className="companion-mobile-voice-back"
              onClick={() => handleSetViewMode('voice')}
              aria-label="Back to voice-first view"
              title="Back to Voice View"
            >
              <ArrowLeft size={16} />
            </button>
            <div style={{ minWidth: 0 }}>
              <h4 className="studio-chat-title" style={{ margin: 0 }}>
                {displayName}
              </h4>
              <span style={{ fontSize: '0.75rem', color: '#627052' }}>
                {lastDetectedLang || activeLanguageLabel}
              </span>
            </div>
          </div>

          <button
            type="button"
            className="btn btn--secondary"
            onClick={() => handleSetViewMode('voice')}
            style={{ height: '2rem', padding: '0 0.75rem', fontSize: '0.75rem', borderRadius: '8px' }}
          >
            <Mic size={13} aria-hidden="true" />
            <span>Voice View</span>
          </button>
        </div>

        <div className="studio-chat-messages" aria-live="polite">
          {messages.length === 0 && !isSending && (
            <div className="companion-empty-transcript">
              <Sparkles size={20} color="#627052" aria-hidden="true" />
              <strong style={{ color: '#252623', fontSize: '0.9375rem' }}>
                Start a conversation with {displayName}
              </strong>
              <span style={{ fontSize: '0.8125rem', color: '#77786F', maxWidth: 360 }}>
                Write naturally in English, தமிழ் (Tamil), or Thanglish. Your conversation stays active when switching between Voice and Message views.
              </span>
            </div>
          )}

          {messages.map((msg, idx) => (
            <div
              key={idx}
              className={`chat-bubble ${msg.role === 'user' ? 'chat-bubble--user' : 'chat-bubble--assistant'}`}
            >
              <p style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{msg.content}</p>
              {msg.role === 'assistant' && msg.language && (
                <span
                  style={{
                    display: 'inline-block',
                    marginTop: '0.35rem',
                    fontSize: '0.65rem',
                    color: '#77786F',
                    fontWeight: 500
                  }}
                >
                  {msg.language}
                </span>
              )}
            </div>
          ))}

          {isSending && (
            <div
              className="chat-bubble chat-bubble--assistant"
              style={{ fontStyle: 'italic', opacity: 0.85, display: 'flex', alignItems: 'center', gap: '0.5rem' }}
            >
              <div className="btn__spinner" style={{ width: 12, height: 12, borderTopColor: '#252623' }} />
              <span>{displayName} is thinking...</span>
            </div>
          )}

          {chatError && (
            <div
              role="alert"
              style={{
                background: '#FDF5F4',
                border: '1px solid #EAD0CC',
                borderRadius: '10px',
                padding: '0.7rem 0.9rem',
                fontSize: '0.8125rem',
                color: '#732A20',
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem'
              }}
            >
              <AlertCircle size={16} color="#B84A3A" style={{ flexShrink: 0 }} />
              <span>{chatError}</span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {voiceNotice && (
          <div
            role="status"
            style={{
              padding: '0.45rem 1.25rem',
              fontSize: '0.75rem',
              color: '#5E6454',
              background: '#F4F6F1',
              borderTop: '1px solid var(--color-border)'
            }}
          >
            Voice input is not yet enabled. Type your message below to converse.
          </div>
        )}

        <form onSubmit={handleSendText} className="studio-chat-input-bar">
          <input
            type="text"
            className="studio-input"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            disabled={isSending}
            placeholder="Message in English, தமிழ், or Thanglish..."
            aria-label="Conversation message input"
            autoFocus
          />

          <button
            type="button"
            className="studio-mic-btn"
            onClick={handleVoiceMicClick}
            disabled={isSending}
            title="Live voice input is coming soon"
            aria-label="Live voice input is coming soon"
          >
            <Mic size={16} aria-hidden="true" />
          </button>

          <button
            type="submit"
            className="btn btn--primary studio-send-btn"
            disabled={!inputValue.trim() || isSending}
          >
            <Send size={14} aria-hidden="true" />
            <span>{isSending ? 'Sending...' : 'Send'}</span>
          </button>
        </form>
      </div>
    </div>
  );
}

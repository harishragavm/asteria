import React, { useState, useEffect } from 'react';
import '../../styles/mascot.css';

export default function AsteriaMascot({
  page = 'login', // 'login' | 'register' | 'forgot-password' | 'dashboard' | 'characters' | 'settings'
  variant = 'hero', // 'hero' | 'companion' | 'guide' | 'small'
  mood = null, // 'idle' | 'sitting' | 'welcome' | 'observing' | 'guiding' | 'celebrating'
  speechText = null,
  showSpeechBubble = false,
  onInteract = null,
  className = ''
}) {
  const [hasEntered, setHasEntered] = useState(false);
  const [internalMood, setInternalMood] = useState(null);
  const [isHovered, setIsHovered] = useState(false);
  const [clickedQuote, setClickedQuote] = useState(null);

  // Play coordinated walk-in entrance on mount
  useEffect(() => {
    const timer = setTimeout(() => {
      setHasEntered(true);
    }, 1100);
    return () => clearTimeout(timer);
  }, [page]);

  // Determine active mood
  const defaultMoodByPage = {
    login: 'sitting',
    register: 'welcome',
    'forgot-password': 'idle',
    dashboard: 'sitting',
    characters: 'guiding',
    settings: 'idle'
  };

  const activeMood = internalMood || mood || defaultMoodByPage[page] || 'sitting';
  const animationClass = !hasEntered ? 'asteria-mascot--walk-in' : `asteria-mascot--${activeMood}`;

  const defaultQuotes = {
    login: "Hi, I'm ASTERIA! ✦",
    register: 'Welcome! Great to meet you! ✦',
    'forgot-password': 'Don’t worry, I’ll help you back in!',
    dashboard: 'Ready to create your next 3D character?',
    characters: 'Let’s create your first 3D character! ✦',
    settings: 'Here to help whenever you need!'
  };

  const handlePointerDown = () => {
    setInternalMood('celebrating');
    const funQuotes = [
      "Bark! ✦ Ready to converse!",
      "I'm ASTERIA, your character companion!",
      "Let's create lifelike 3D characters!",
      "Tamil or English? I love both! ✦"
    ];
    const randomQuote = funQuotes[Math.floor(Math.random() * funQuotes.length)];
    setClickedQuote(randomQuote);

    setTimeout(() => {
      setInternalMood(null);
      setClickedQuote(null);
    }, 2800);

    if (onInteract) {
      onInteract();
    }
  };

  const displayQuote = clickedQuote || speechText || (isHovered ? defaultQuotes[page] || defaultQuotes.login : null);

  return (
    <div
      className={`asteria-mascot-container asteria-mascot--${variant} ${animationClass} ${className}`}
      onPointerDown={handlePointerDown}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      tabIndex={0}
      role="img"
      aria-label="ASTERIA original fluffy golden dog mascot companion"
      title="Click me for a friendly reaction!"
    >
      {/* Speech Bubble */}
      {displayQuote && (
        <div
          className={`asteria-speech-bubble ${
            showSpeechBubble || isHovered || clickedQuote ? 'asteria-speech-bubble--visible' : ''
          }`}
          role="status"
        >
          <span className="asteria-speech-bubble__star" aria-hidden="true">✦</span>
          <span>{displayQuote}</span>
        </div>
      )}

      <div className="asteria-mascot-wrapper">
        {/* Mascot Main Character Image (100% Genuine Transparent PNG) */}
        <img
          src="/mascot/asteria-dog.png"
          alt="ASTERIA golden-yellow dog mascot"
          className="asteria-mascot__img"
          loading="eager"
          decoding="async"
        />

        {/* Blinking Eyelid Layer (Precisely mapped to cartoon eyes in 344x476) */}
        {variant !== 'small' && (
          <svg
            className="asteria-eyelids-overlay"
            viewBox="0 0 344 476"
            fill="none"
            xmlns="http://www.w3.org/2008/svg"
            aria-hidden="true"
          >
            {/* Viewer's Left Eye Eyelid */}
            <g className="asteria-eyelid">
              <ellipse
                cx="188"
                cy="198"
                rx="14"
                ry="18"
                fill="#F2C75B"
              />
              <path
                d="M174 198 Q188 209 202 198"
                stroke="#684A22"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
            </g>

            {/* Viewer's Right Eye Eyelid */}
            <g className="asteria-eyelid asteria-eyelid--delayed">
              <ellipse
                cx="240"
                cy="206"
                rx="15"
                ry="19"
                fill="#F2C75B"
              />
              <path
                d="M225 206 Q240 217 255 206"
                stroke="#684A22"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
            </g>
          </svg>
        )}

        {/* Celebration / Welcome Star Sparkles */}
        {(activeMood === 'celebrating' || activeMood === 'welcome') && (
          <div className="asteria-sparkles-layer" aria-hidden="true">
            <span className="asteria-sparkle asteria-sparkle--1">✦</span>
            <span className="asteria-sparkle asteria-sparkle--2">✦</span>
            <span className="asteria-sparkle asteria-sparkle--3">✦</span>
          </div>
        )}
      </div>
    </div>
  );
}

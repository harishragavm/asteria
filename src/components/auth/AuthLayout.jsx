import React, { useState } from 'react';
import BrandLogo from '../common/BrandLogo';
import AsteriaMascot from '../mascot/AsteriaMascot';
import { Sun } from 'lucide-react';

export default function AuthLayout({
  children,
  page = 'login',
  greeting = "Hi, I'm",
  brandName = "ASTERIA.",
  mascotMood = null,
  mascotSpeech = null,
  showMascot = true,
  onMascotInteract = null
}) {
  const [themeHint, setThemeHint] = useState(false);

  return (
    <div className="auth-layout">
      {/* Decorative Organic Background Curves (Matching Reference) */}
      <div className="auth-bg-decorations" aria-hidden="true">
        {/* Soft sage curved sweep in top-right */}
        <div className="auth-bg-decor__curve-top-right" />
        {/* Soft sage curved sweep in bottom-left */}
        <div className="auth-bg-decor__curve-bottom-left" />
        {/* Subtle background star sparkles */}
        <div className="auth-bg-decor__sparkle auth-bg-decor__sparkle--1">✦</div>
        <div className="auth-bg-decor__sparkle auth-bg-decor__sparkle--2">✦</div>
      </div>

      {/* Top Header */}
      <header className="auth-header">
        <BrandLogo size="md" showEmblem={true} asLink={true} />

        {/* Top Right Subtle Theme Icon matching reference */}
        <button
          type="button"
          className="auth-theme-toggle"
          aria-label="Theme mode"
          onClick={() => setThemeHint((prev) => !prev)}
          title="Warm Minimal Theme"
        >
          <Sun size={19} strokeWidth={1.5} />
        </button>
      </header>

      {/* Main Split Layout */}
      <main className="auth-main">
        {/* Left Side: Mascot + Brand Greeting + Star Divider */}
        {showMascot && (
          <div className="auth-hero-column">
            <div className="auth-hero-lockup">
              {/* Golden Dog Mascot */}
              <div className="auth-hero-mascot">
                <AsteriaMascot
                  page={page}
                  variant="hero"
                  mood={mascotMood}
                  speechText={mascotSpeech}
                  onInteract={onMascotInteract}
                />
              </div>

              {/* Serif Headline + Star Divider */}
              <div className="auth-hero-typography">
                <h1 className="auth-hero-title font-serif">
                  <span className="auth-hero-title__greeting">{greeting}</span>
                  <span className="auth-hero-title__brand">{brandName}</span>
                </h1>

                {/* Star Divider: —— ✦ —— */}
                <div className="auth-star-divider">
                  <span className="auth-star-divider__line" />
                  <span className="auth-star-divider__star">✦</span>
                  <span className="auth-star-divider__line" />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Right Side: Floating Clean Form Card */}
        <div className="auth-form-column">
          <div className="auth-form-card">
            {children}
          </div>
        </div>
      </main>

      {/* Minimal Footer */}
      <footer className="auth-footer">
        <span className="auth-footer__copyright">
          &copy; {new Date().getFullYear()} ASTERIA. 3D Character Conversational Platform.
        </span>
      </footer>
    </div>
  );
}

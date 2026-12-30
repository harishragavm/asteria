import React from 'react';
import { isPublicCompanionAssetUrl } from './CharacterViewer2D';
import '../../styles/park-bench-stage.css';

/**
 * GPU-free 2D SVG + CSS Park & Stone Bench scene for ASTERIA.
 * Renders a sunlit editorial park backdrop and carved stone bench.
 * - When `userAvatar` is provided (Two-Character Mode), places the human user's visual avatar
 *   cleanly on the left seat as a strictly non-AI listener (`is_ai_speaker: false`)
 *   while placing the sole AI companion (`children`) on the right seat.
 * - When `userAvatar` is null (single-companion / legacy mode), centers the AI companion
 *   on the stone bench without fabricating a user avatar.
 */
export default function ParkBenchStage({
  userAvatar = null,
  aiCompanionLabel = 'AI Companion',
  isAiSpeaking = false,
  aiAnimationState = 'idle',
  compact = false,
  height = '320px',
  children
}) {
  const hasUserAvatar =
    Boolean(userAvatar) &&
    userAvatar.is_ai_speaker === false &&
    isPublicCompanionAssetUrl(userAvatar.image_url);

  const sceneLabel = hasUserAvatar
    ? `Park stone bench scene with ${userAvatar.label || 'Your Avatar'} listening and ${aiCompanionLabel}`
    : `Park stone bench scene with ${aiCompanionLabel}`;

  return (
    <div
      className={`park-stage ${compact ? 'park-stage--compact' : ''} ${hasUserAvatar ? 'park-stage--duo' : 'park-stage--solo'} ${isAiSpeaking ? 'park-stage--ai-speaking' : ''}`}
      style={{ height }}
      role="region"
      aria-label={sceneLabel}
      data-scene="park_stone_bench"
      data-two-character={hasUserAvatar ? 'true' : 'false'}
      data-ai-animation-state={aiAnimationState}
    >
      {/* Layered Vector Park & Carved Stone Bench Backdrop */}
      <svg
        className="park-stage__backdrop"
        viewBox="0 0 800 420"
        preserveAspectRatio="xMidYMax slice"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id="parkSkyGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#E4EFE8" />
            <stop offset="58%" stopColor="#F1F4EC" />
            <stop offset="100%" stopColor="#DCE6D3" />
          </linearGradient>
          <linearGradient id="parkMeadowGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#C9D8BD" />
            <stop offset="100%" stopColor="#B2C6A5" />
          </linearGradient>
          <linearGradient id="stoneTopGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#ECE9DF" />
            <stop offset="100%" stopColor="#DBD6C8" />
          </linearGradient>
          <linearGradient id="stoneFrontGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#CFC9BA" />
            <stop offset="100%" stopColor="#B8B1A1" />
          </linearGradient>
        </defs>

        {/* Soft sky backdrop */}
        <rect width="800" height="420" fill="url(#parkSkyGrad)" />

        {/* Sunlit warm glow */}
        <circle cx="670" cy="68" r="54" fill="#FFF8E2" opacity="0.72" />

        {/* Drifting clouds */}
        <g className="park-stage__clouds" fill="#FFFFFF" opacity="0.7">
          <ellipse cx="150" cy="66" rx="52" ry="16" />
          <ellipse cx="182" cy="59" rx="34" ry="14" />
          <ellipse cx="520" cy="82" rx="46" ry="13" />
          <ellipse cx="552" cy="76" rx="28" ry="11" />
        </g>

        {/* Distant rolling hill & soft tree silhouettes */}
        <path d="M0 245 Q210 205 420 238 T800 225 L800 420 L0 420 Z" fill="#D4E0CA" />
        <g fill="#AFC2A1" opacity="0.85">
          <circle cx="90" cy="192" r="58" />
          <circle cx="138" cy="204" r="46" />
          <circle cx="695" cy="184" r="64" />
          <circle cx="635" cy="202" r="44" />
        </g>
        <g fill="#8DA27F">
          <rect x="86" y="218" width="12" height="54" rx="4" />
          <rect x="690" y="214" width="14" height="62" rx="4" />
        </g>

        {/* Foreground meadow */}
        <path d="M0 268 Q400 244 800 268 L800 420 L0 420 Z" fill="url(#parkMeadowGrad)" />

        {/* Garden gravel/flagstone walkway under the bench */}
        <ellipse cx="400" cy="378" rx="330" ry="44" fill="#E5E1D5" opacity="0.9" />
        <ellipse cx="400" cy="382" rx="260" ry="26" fill="#D7D2C4" opacity="0.7" />

        {/* Park foliage tufts */}
        <g fill="#9BB18D">
          <ellipse cx="64" cy="296" rx="42" ry="22" />
          <ellipse cx="736" cy="296" rx="46" ry="24" />
        </g>

        {/* Carved Stone Bench (Centered behind character seats) */}
        <g className="park-stage__stone-bench">
          {/* Ground shadow */}
          <ellipse cx="400" cy="368" rx="236" ry="16" fill="#7D8873" opacity="0.32" />

          {/* Stone legs / pedestals */}
          <rect x="212" y="316" width="38" height="48" rx="5" fill="#ABA392" />
          <rect x="550" y="316" width="38" height="48" rx="5" fill="#ABA392" />
          <rect x="206" y="356" width="50" height="10" rx="3" fill="#9E9685" />
          <rect x="544" y="356" width="50" height="10" rx="3" fill="#9E9685" />

          {/* Backrest carved stone slab & subtle bevel lines */}
          <rect x="182" y="232" width="436" height="58" rx="10" fill="url(#stoneTopGrad)" stroke="#C2BCAC" strokeWidth="2" />
          <line x1="202" y1="248" x2="598" y2="248" stroke="#D3CEC0" strokeWidth="1.5" />
          <line x1="202" y1="274" x2="598" y2="274" stroke="#D3CEC0" strokeWidth="1.5" />

          {/* Seat slab */}
          <rect x="166" y="290" width="468" height="24" rx="7" fill="url(#stoneTopGrad)" stroke="#B8B2A2" strokeWidth="2" />
          <rect x="172" y="310" width="456" height="14" rx="4" fill="url(#stoneFrontGrad)" />

          {/* Carved stone armrests */}
          <rect x="162" y="268" width="24" height="42" rx="6" fill="#DFDAD0" stroke="#B8B2A2" strokeWidth="1.5" />
          <rect x="614" y="268" width="24" height="42" rx="6" fill="#DFDAD0" stroke="#B8B2A2" strokeWidth="1.5" />
        </g>

        {/* Subtle ambient floating leaves/petals */}
        <g className="park-stage__leaves" fill="#8EA87E" opacity="0.65">
          <ellipse cx="265" cy="145" rx="5" ry="2.5" transform="rotate(-24 265 145)" />
          <ellipse cx="565" cy="130" rx="4.5" ry="2.2" transform="rotate(18 565 130)" />
        </g>
      </svg>

      {/* Scene Role Badges & Subtle Bench Placement */}
      <div className="park-stage__seats">
        {hasUserAvatar && (
          <div
            className="park-stage__seat park-stage__seat--user"
            data-role="user_avatar"
            data-ai-speaker="false"
            aria-label={`${userAvatar.label || 'Your Avatar'} (You)`}
          >
            <div className="park-stage__user-avatar-motion">
              <img
                src={userAvatar.image_url}
                alt={userAvatar.label || 'Your Avatar'}
                className="park-stage__user-avatar-img"
              />
            </div>
            <span className="park-stage__seat-tag park-stage__seat-tag--user">
              {`You • ${userAvatar.gender === 'male' ? 'Male' : 'Female'}`}
            </span>
          </div>
        )}

        <div
          className="park-stage__seat park-stage__seat--companion"
          data-role="ai_companion"
          data-ai-speaker="true"
        >
          {children}
        </div>
      </div>
    </div>
  );
}

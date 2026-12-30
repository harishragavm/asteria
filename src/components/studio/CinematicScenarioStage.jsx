import React, { useEffect, useState } from 'react';
import { Volume2 } from 'lucide-react';
import { isPublicCompanionAssetUrl } from './CharacterViewer2D';
import { getCinematicScenario, resolveScenarioPoseAsset } from '../../utils/cinematicScenarios';
import '../../styles/cinematic-stage.css';

/**
 * Renders the dedicated illustrated SVG environment for each of ASTERIA's five
 * distinct Two-Character scenarios. Used both as the full-screen stage backdrop
 * and inside the 5-card scenario selector thumbnails.
 */
export function ScenarioBackdropArtwork({ scenarioId = 'sunset_park_bench', thumbnail = false }) {
  const scenario = getCinematicScenario(scenarioId);
  const gradPrefix = `${scenario.id}_${thumbnail ? 'thumb' : 'full'}`;

  if (scenario.id === 'college_campus') {
    return (
      <svg className="cinema-backdrop__svg" viewBox="0 0 1200 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        <defs>
          <linearGradient id={`${gradPrefix}_sky`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#26315E" />
            <stop offset="52%" stopColor="#7C5E8F" />
            <stop offset="100%" stopColor="#F0A57D" />
          </linearGradient>
          <radialGradient id={`${gradPrefix}_lamp`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#FFF0B8" stopOpacity="0.92" />
            <stop offset="100%" stopColor="#FFF0B8" stopOpacity="0" />
          </radialGradient>
        </defs>
        <rect width="1200" height="720" fill={`url(#${gradPrefix}_sky)`} />
        <g className={thumbnail ? '' : 'cinema-ambient-clouds'} fill="#F9D5CE" opacity="0.28">
          <ellipse cx="260" cy="140" rx="140" ry="26" />
          <ellipse cx="890" cy="115" rx="160" ry="24" />
        </g>
        {/* Campus academic hall silhouettes left & right */}
        <g fill="#363958" opacity="0.92">
          <rect x="40" y="235" width="320" height="270" rx="6" />
          <polygon points="30,238 200,165 370,238" fill="#2A2D49" />
          <rect x="850" y="255" width="310" height="250" rx="6" />
          <polygon points="840,258 1005,185 1170,258" fill="#2A2D49" />
        </g>
        {/* Warm classroom windows */}
        <g fill="#FAD588" opacity="0.78">
          <rect x="92" y="280" width="44" height="58" rx="4" />
          <rect x="176" y="280" width="44" height="58" rx="4" />
          <rect x="260" y="280" width="44" height="58" rx="4" />
          <rect x="905" y="295" width="42" height="54" rx="4" />
          <rect x="985" y="295" width="42" height="54" rx="4" />
          <rect x="1065" y="295" width="42" height="54" rx="4" />
        </g>
        {/* Campus trees */}
        <g fill="#25353B">
          <circle cx="430" cy="360" r="95" />
          <circle cx="775" cy="355" r="88" />
          <circle cx="15" cy="390" r="80" />
          <circle cx="1190" cy="380" r="90" />
        </g>
        {/* Campus walkway perspective */}
        <rect y="495" width="1200" height="225" fill="#2E3B35" />
        <polygon points="455,495 745,495 980,720 220,720" fill="#635D63" />
        <polygon points="495,495 705,495 895,720 305,720" fill="#7D7578" opacity="0.75" />
        {/* Pathway lanterns */}
        <g>
          <rect x="366" y="340" width="7" height="170" fill="#1F2233" />
          <circle cx="370" cy="336" r="46" fill={`url(#${gradPrefix}_lamp)`} />
          <circle cx="370" cy="336" r="10" fill="#FFF7CC" />
          <rect x="826" y="340" width="7" height="170" fill="#1F2233" />
          <circle cx="830" cy="336" r="46" fill={`url(#${gradPrefix}_lamp)`} />
          <circle cx="830" cy="336" r="10" fill="#FFF7CC" />
        </g>
      </svg>
    );
  }

  if (scenario.id === 'cozy_study_room') {
    return (
      <svg className="cinema-backdrop__svg" viewBox="0 0 1200 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        <defs>
          <linearGradient id={`${gradPrefix}_wall`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#3B2923" />
            <stop offset="100%" stopColor="#654331" />
          </linearGradient>
          <radialGradient id={`${gradPrefix}_glow`} cx="50%" cy="35%" r="55%">
            <stop offset="0%" stopColor="#FFE1A3" stopOpacity="0.6" />
            <stop offset="100%" stopColor="#FFE1A3" stopOpacity="0" />
          </radialGradient>
        </defs>
        <rect width="1200" height="720" fill={`url(#${gradPrefix}_wall)`} />
        <rect width="1200" height="720" fill={`url(#${gradPrefix}_glow)`} />
        {/* Bookshelves left and right */}
        <g fill="#4A2F22" stroke="#2D1B14" strokeWidth="3">
          <rect x="35" y="60" width="290" height="470" rx="6" />
          <rect x="875" y="60" width="290" height="470" rx="6" />
        </g>
        <g fill="#8B5E42">
          <rect x="52" y="165" width="256" height="10" />
          <rect x="52" y="285" width="256" height="10" />
          <rect x="52" y="405" width="256" height="10" />
          <rect x="892" y="165" width="256" height="10" />
          <rect x="892" y="285" width="256" height="10" />
          <rect x="892" y="405" width="256" height="10" />
        </g>
        {/* Colorful book spines */}
        <g opacity="0.88">
          <rect x="64" y="108" width="18" height="57" fill="#C9735B" />
          <rect x="84" y="114" width="16" height="51" fill="#6F9473" />
          <rect x="103" y="104" width="20" height="61" fill="#E0B467" />
          <rect x="128" y="118" width="22" height="47" fill="#5D779C" />
          <rect x="910" y="110" width="18" height="55" fill="#E0B467" />
          <rect x="932" y="105" width="20" height="60" fill="#7C9A7A" />
          <rect x="956" y="116" width="16" height="49" fill="#B86B5D" />
        </g>
        {/* Study room evening window center */}
        <rect x="390" y="85" width="420" height="320" rx="10" fill="#2A3960" stroke="#7A5138" strokeWidth="10" />
        <line x1="600" y1="85" x2="600" y2="405" stroke="#7A5138" strokeWidth="8" />
        <line x1="390" y1="245" x2="810" y2="245" stroke="#7A5138" strokeWidth="8" />
        {/* Hanging warm pendant lamps */}
        <line x1="470" y1="0" x2="470" y2="95" stroke="#221714" strokeWidth="3" />
        <polygon points="435,95 505,95 520,130 420,130" fill="#F2B86B" />
        <line x1="730" y1="0" x2="730" y2="95" stroke="#221714" strokeWidth="3" />
        <polygon points="695,95 765,95 780,130 680,130" fill="#F2B86B" />
      </svg>
    );
  }

  if (scenario.id === 'peaceful_beach') {
    return (
      <svg className="cinema-backdrop__svg" viewBox="0 0 1200 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        <defs>
          <linearGradient id={`${gradPrefix}_sky`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#3B87CE" />
            <stop offset="65%" stopColor="#8ED0EE" />
            <stop offset="100%" stopColor="#E1F5FA" />
          </linearGradient>
          <linearGradient id={`${gradPrefix}_sea`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#267CB8" />
            <stop offset="100%" stopColor="#5BB6D9" />
          </linearGradient>
          <linearGradient id={`${gradPrefix}_sand`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#F0DEC2" />
            <stop offset="100%" stopColor="#DEC09A" />
          </linearGradient>
        </defs>
        <rect width="1200" height="720" fill={`url(#${gradPrefix}_sky)`} />
        <circle cx="960" cy="118" r="56" fill="#FFF9E0" opacity="0.88" />
        <g className={thumbnail ? '' : 'cinema-ambient-clouds'} fill="#FFFFFF" opacity="0.84">
          <ellipse cx="320" cy="128" rx="125" ry="26" />
          <ellipse cx="720" cy="108" rx="145" ry="28" />
        </g>
        {/* Ocean horizon & soft waves */}
        <rect y="365" width="1200" height="175" fill={`url(#${gradPrefix}_sea)`} />
        <path d="M0 518 Q280 498 600 518 T1200 514 L1200 545 L0 545 Z" fill="#E8FAFF" opacity="0.72" />
        {/* Warm sandy shore */}
        <path d="M0 532 Q420 512 840 534 T1200 526 L1200 720 L0 720 Z" fill={`url(#${gradPrefix}_sand)`} />
        {/* Tropical palm silhouette upper left */}
        <path d="M-20 460 Q45 270 125 90" stroke="#4D4233" strokeWidth="18" fill="none" />
        <g fill="#2E6B47">
          <path d="M125 90 Q35 60 -15 110 Q45 108 125 90 Z" />
          <path d="M125 90 Q220 45 290 95 Q210 105 125 90 Z" />
          <path d="M125 90 Q195 140 245 210 Q165 150 125 90 Z" />
          <path d="M125 90 Q60 155 15 215 Q85 160 125 90 Z" />
        </g>
      </svg>
    );
  }

  if (scenario.id === 'night_rooftop') {
    return (
      <svg className="cinema-backdrop__svg" viewBox="0 0 1200 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        <defs>
          <linearGradient id={`${gradPrefix}_sky`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#0C1330" />
            <stop offset="60%" stopColor="#1E2C5E" />
            <stop offset="100%" stopColor="#4A4A7C" />
          </linearGradient>
        </defs>
        <rect width="1200" height="720" fill={`url(#${gradPrefix}_sky)`} />
        <circle cx="995" cy="115" r="46" fill="#F4F6FF" opacity="0.92" />
        <g className={thumbnail ? '' : 'cinema-ambient-twinkle'} fill="#FFFFFF">
          <circle cx="140" cy="70" r="2.2" />
          <circle cx="290" cy="120" r="1.8" />
          <circle cx="480" cy="65" r="2.5" />
          <circle cx="670" cy="105" r="2" />
          <circle cx="820" cy="58" r="2.2" />
          <circle cx="1090" cy="180" r="1.8" />
        </g>
        {/* Distant illuminated city skyline */}
        <g fill="#19234A">
          <rect x="35" y="255" width="95" height="270" />
          <rect x="145" y="205" width="110" height="320" />
          <rect x="280" y="280" width="85" height="245" />
          <rect x="780" y="220" width="115" height="305" />
          <rect x="920" y="185" width="125" height="340" />
          <rect x="1065" y="265" width="95" height="260" />
        </g>
        <g fill="#FFE196" opacity="0.72">
          <rect x="168" y="232" width="14" height="16" />
          <rect x="196" y="232" width="14" height="16" />
          <rect x="168" y="266" width="14" height="16" />
          <rect x="945" y="220" width="14" height="18" />
          <rect x="975" y="256" width="14" height="18" />
          <rect x="815" y="256" width="14" height="18" />
        </g>
        {/* Rooftop railing & stone ledge */}
        <line x1="0" y1="448" x2="1200" y2="448" stroke="#5E6E9E" strokeWidth="5" />
        <rect y="505" width="1200" height="215" fill="#2A3252" />
        <rect y="505" width="1200" height="18" fill="#46527C" />
      </svg>
    );
  }

  // Scenario 1 (Default): Sunset Park Bench
  return (
    <svg className="cinema-backdrop__svg" viewBox="0 0 1200 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id={`${gradPrefix}_sky`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#4F63A3" />
          <stop offset="48%" stopColor="#CA7D8E" />
          <stop offset="100%" stopColor="#F6BF7D" />
        </linearGradient>
        <linearGradient id={`${gradPrefix}_stone`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#EAE2D6" />
          <stop offset="100%" stopColor="#BEB3A4" />
        </linearGradient>
      </defs>
      <rect width="1200" height="720" fill={`url(#${gradPrefix}_sky)`} />
      <circle cx="620" cy="390" r="110" fill="#FFF0B8" opacity="0.55" />
      <g className={thumbnail ? '' : 'cinema-ambient-clouds'} fill="#FFD9C8" opacity="0.45">
        <ellipse cx="260" cy="145" rx="135" ry="26" />
        <ellipse cx="920" cy="128" rx="150" ry="28" />
      </g>
      {/* Distant campus silhouette & park hills */}
      <g fill="#6B5A7A" opacity="0.52">
        <rect x="780" y="340" width="140" height="115" />
        <rect x="940" y="315" width="120" height="140" />
      </g>
      <path d="M0 445 Q310 385 640 435 T1200 415 L1200 720 L0 720 Z" fill="#3B4D42" />
      {/* Flowering trees left & right */}
      <g fill="#D57E9B" opacity="0.82">
        <circle cx="110" cy="195" r="125" />
        <circle cx="220" cy="240" r="95" />
      </g>
      <g fill="#314B3C" opacity="0.9">
        <circle cx="1075" cy="230" r="125" />
        <circle cx="965" cy="275" r="85" />
      </g>
      {/* Foreground meadow & stone walkway */}
      <ellipse cx="600" cy="640" rx="520" ry="85" fill="#B7AE9F" opacity="0.4" />
      {/* Carved stone bench behind seated characters */}
      <g>
        <rect x="275" y="458" width="650" height="72" rx="12" fill={`url(#${gradPrefix}_stone)`} stroke="#9E9385" strokeWidth="2.5" />
        <rect x="255" y="528" width="690" height="30" rx="8" fill="#DED5C8" stroke="#9E9385" strokeWidth="2.5" />
        <rect x="315" y="556" width="52" height="76" rx="5" fill="#A69C8E" />
        <rect x="833" y="556" width="52" height="76" rx="5" fill="#A69C8E" />
      </g>
    </svg>
  );
}

/**
 * Full-screen Two-Character anime visual-novel stage integrating:
 * - Five switchable scenic compositions
 * - User avatar on the left (strictly non-speaker) and opposite-gender AI companion on the right (sole speaker)
 * - Floating speech bubbles near each speaker (real messages only, zero fabricated history)
 */
export default function CinematicScenarioStage({
  scenarioId = 'sunset_park_bench',
  userAvatar = null,
  aiCompanion = null,
  aiDisplayName = 'ASTERIA',
  userName = 'You',
  isAiSpeaking = false,
  aiAnimationState = 'idle',
  lastUserTurn = null,
  lastAssistantTurn = null,
  streamingText = null,
  isSending = false,
  emptyStateStarters = null,
  children
}) {
  const scenario = getCinematicScenario(scenarioId);
  const resolvedUserPose = userAvatar?.template_id
    ? resolveScenarioPoseAsset(userAvatar.template_id, scenario.id)
    : null;
  const resolvedUserUrl =
    resolvedUserPose?.imageUrl && isPublicCompanionAssetUrl(resolvedUserPose.imageUrl)
      ? resolvedUserPose.imageUrl
      : userAvatar?.image_url || null;
  const fallbackUserUrl =
    isPublicCompanionAssetUrl(userAvatar?.fallback_image_url)
      ? userAvatar.fallback_image_url
      : isPublicCompanionAssetUrl(resolvedUserPose?.fallbackUrl)
        ? resolvedUserPose.fallbackUrl
        : isPublicCompanionAssetUrl(userAvatar?.image_url)
          ? userAvatar.image_url
          : null;

  const [userImgUrl, setUserImgUrl] = useState(resolvedUserUrl);
  useEffect(() => {
    setUserImgUrl(resolvedUserUrl);
  }, [resolvedUserUrl]);

  const handleUserImgError = () => {
    if (fallbackUserUrl && userImgUrl !== fallbackUserUrl) {
      setUserImgUrl(fallbackUserUrl);
    }
  };

  const hasUserAvatar =
    Boolean(userAvatar) &&
    userAvatar.is_ai_speaker === false &&
    isPublicCompanionAssetUrl(userImgUrl);

  const resolvedAiPose = aiCompanion?.template_id
    ? resolveScenarioPoseAsset(aiCompanion.template_id, scenario.id)
    : null;
  const aiThumbCandidate = isPublicCompanionAssetUrl(aiCompanion?.image_url)
    ? aiCompanion.image_url
    : isPublicCompanionAssetUrl(resolvedAiPose?.imageUrl)
      ? resolvedAiPose.imageUrl
      : null;
  const fallbackAiThumbUrl =
    isPublicCompanionAssetUrl(aiCompanion?.fallback_image_url)
      ? aiCompanion.fallback_image_url
      : isPublicCompanionAssetUrl(resolvedAiPose?.fallbackUrl)
        ? resolvedAiPose.fallbackUrl
        : null;

  const [aiThumbUrl, setAiThumbUrl] = useState(aiThumbCandidate);
  useEffect(() => {
    setAiThumbUrl(aiThumbCandidate);
  }, [aiThumbCandidate]);

  const handleAiThumbError = () => {
    if (fallbackAiThumbUrl && aiThumbUrl !== fallbackAiThumbUrl) {
      setAiThumbUrl(fallbackAiThumbUrl);
      return;
    }
    setAiThumbUrl(null);
  };
  const activeAiText =
    isSending && streamingText ? streamingText : lastAssistantTurn?.content || null;

  const hasSubtitleTurns = Boolean(lastUserTurn?.content || activeAiText || isSending);

  return (
    <div
      className="cinema-stage"
      data-scene="cinematic_two_character"
      data-scenario-id={scenario.id}
      data-two-character={hasUserAvatar ? 'true' : 'false'}
      data-ai-animation-state={aiAnimationState}
    >
      <div className="cinema-characters-row">
        {/* Left Character: Human User Visual Avatar (Strictly Non-AI Listener) */}
        {hasUserAvatar && (
          <div
            className="cinema-actor-slot cinema-actor-slot--user"
            data-role="user_avatar"
            data-ai-speaker="false"
            data-pose-url={userImgUrl || undefined}
            data-has-dedicated-pose={resolvedUserPose?.hasDedicatedPose ? 'true' : 'false'}
            aria-label={`${userAvatar.label || userName} (You)`}
          >
            <div className="cinema-user-motion">
              <img
                src={userImgUrl}
                alt={userAvatar.label || 'Your visual avatar'}
                className="cinema-actor-img"
                onError={handleUserImgError}
              />
            </div>
          </div>
        )}

        {/* Right Character: Sole AI Speaker (CharacterViewer2D) */}
        <div
          className="cinema-actor-slot cinema-actor-slot--companion"
          data-role="ai_companion"
          data-ai-speaker="true"
          data-pose-url={aiThumbUrl || undefined}
          data-has-dedicated-pose={resolvedAiPose?.hasDedicatedPose ? 'true' : 'false'}
        >
          {children}
        </div>

        {/* Study desk foreground prop anchored directly below characters in Cozy Study Room */}
        {scenario.composition === 'sitting_desk' && (
          <div className="cinema-study-desk-fg" aria-hidden="true">
            <div className="cinema-study-laptop" />
          </div>
        )}
      </div>

      {/* Dedicated Layout-Safe Lower-Third Dialogue Band (never covers character faces) */}
      {hasSubtitleTurns && (
        <div className="cinema-subtitle-band" data-two-character={hasUserAvatar ? 'true' : 'false'}>
          {hasUserAvatar && lastUserTurn?.content && (
            <div
              className="cinema-bubble cinema-bubble--user"
              role="note"
              aria-label={`Your message: ${lastUserTurn.content}`}
            >
              <div className="cinema-bubble__head">
                <img
                  src={userImgUrl}
                  alt=""
                  className="cinema-bubble__mini-avatar"
                  aria-hidden="true"
                  onError={handleUserImgError}
                />
                <span className="cinema-bubble__speaker">{userName || 'You'}</span>
              </div>
              <p className="cinema-bubble__body">{lastUserTurn.content}</p>
            </div>
          )}

          {(activeAiText || isSending) && (
            <div
              className={`cinema-bubble cinema-bubble--ai ${isAiSpeaking ? 'cinema-bubble--speaking' : ''}`}
              role="status"
              aria-live="polite"
              data-streaming={Boolean(isSending && streamingText) ? 'true' : 'false'}
            >
              <div className="cinema-bubble__head">
                {aiThumbUrl && (
                  <img
                    src={aiThumbUrl}
                    alt=""
                    className="cinema-bubble__mini-avatar"
                    aria-hidden="true"
                    onError={handleAiThumbError}
                  />
                )}
                <span className="cinema-bubble__speaker">{aiDisplayName}</span>
                {isAiSpeaking && <Volume2 size={13} color="#4B6F3E" aria-hidden="true" />}
              </div>

              {activeAiText ? (
                <p className="cinema-bubble__body">{activeAiText}</p>
              ) : (
                <p className="cinema-bubble__body" style={{ fontStyle: 'italic', opacity: 0.78 }}>
                  {aiDisplayName} is thinking...
                </p>
              )}

              {!isSending && lastAssistantTurn?.content && lastAssistantTurn?.language && (
                <div className="cinema-bubble__meta">
                  <span>{lastAssistantTurn.language}</span>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {emptyStateStarters}
    </div>
  );
}

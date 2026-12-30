import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import { fetchProtectedConceptImageUrl } from '../../services/studioService';
import '../../styles/character-viewer-2d.css';

const CATEGORY_LABELS = {
  pet: '2D Virtual Pet',
  anime: '2D Anime',
  chibi: '2D Chibi',
  male: 'Male Friend',
  female: 'Female Friend',
  kid: 'Kid Friend',
  dog: 'Dog Friend',
  cat: 'Cat Friend'
};

export const SUPPORTED_2D_ANIMATION_STATES = [
  'idle',
  'floating',
  'listening',
  'thinking',
  'speaking',
  'interrupted',
  'happy',
  'sad',
  'surprised'
];

const EXPRESSION_LABELS = {
  happy: 'Happy ✦',
  sad: 'Caring',
  surprised: 'Surprised!',
  listening: 'Listening...',
  thinking: 'Thinking...',
  speaking: 'Speaking',
  interrupted: 'Listening!'
};

export function isPublicCompanionAssetUrl(url) {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (!trimmed.startsWith('/companions/')) return false;
  if (trimmed.includes('..') || trimmed.includes('\\') || trimmed.includes('?')) return false;
  return /^\/companions\/[a-z0-9_-]+\.(?:png|jpg|jpeg|webp)$/i.test(trimmed);
}

/**
 * Resolves the authoritative backend or public template image URL for a 2D character record.
 * Never persists or prefers ephemeral browser blob URLs.
 */
export function resolveCharacter2DImageUrl(character) {
  if (!character) return null;
  if (
    typeof character.image_url === 'string' &&
    character.image_url.trim() &&
    !character.image_url.startsWith('blob:') &&
    !character.image_url.startsWith('data:')
  ) {
    return character.image_url;
  }
  if (character.id && character.image_filename) {
    return `/api/v1/characters/${encodeURIComponent(character.id)}/image`;
  }
  if (
    typeof character.concept_preview_url === 'string' &&
    character.concept_preview_url.trim() &&
    !character.concept_preview_url.startsWith('blob:')
  ) {
    return character.concept_preview_url;
  }
  return null;
}

/**
 * Resolves the active CSS animation state from isSpeaking, expression, and animationState.
 */
export function resolve2DAnimationClass({ isSpeaking, animationState, expression }) {
  if (isSpeaking || animationState === 'speaking') return 'speaking';
  const normalizedState = String(animationState || 'idle').toLowerCase();
  if (normalizedState === 'interrupted') return 'interrupted';
  if (normalizedState === 'listening') return 'listening';
  if (normalizedState === 'thinking') return 'thinking';
  const normalizedExpr = String(expression || '').toLowerCase();
  if (normalizedExpr === 'happy' || normalizedExpr === 'sad' || normalizedExpr === 'surprised' || normalizedExpr === 'thinking') {
    return normalizedExpr;
  }
  if (SUPPORTED_2D_ANIMATION_STATES.includes(normalizedState)) {
    return normalizedState;
  }
  return 'idle';
}

/**
 * Lightweight 2D companion renderer for Virtual Pet, Anime, and Chibi characters.
 * Loads protected images via authenticated Bearer/cookie fetch, preserves transparency,
 * and applies GPU-free CSS idle, floating, speaking, and expression reactions.
 */
export default function CharacterViewer2D({
  character = null,
  isSpeaking = false,
  animationState = 'idle',
  speechAmplitude = 0,
  expression = 'neutral',
  height = '320px',
  compact = false,
  variant = 'stage',
  embedded = false,
  showMetadataBadge = true,
  interactive = true,
  onInteract = null
}) {
  const imageSource = resolveCharacter2DImageUrl(character);
  const rawFallbackSource = character?.fallback_image_url;
  const fallbackPublicUrl = isPublicCompanionAssetUrl(rawFallbackSource) ? rawFallbackSource.trim() : null;
  const isPublicAsset = isPublicCompanionAssetUrl(imageSource);
  const displayName = character?.name || character?.label || '2D Companion';
  const categoryKey = String(character?.companion_category || '').toLowerCase();
  const categoryLabel = CATEGORY_LABELS[categoryKey] || '2D Companion';

  const [objectUrl, setObjectUrl] = useState(isPublicAsset ? imageSource : null);
  const [loading, setLoading] = useState(Boolean(imageSource) && !isPublicAsset);
  const [errorMsg, setErrorMsg] = useState(imageSource ? null : 'No 2D companion image attached.');
  const [brokenImage, setBrokenImage] = useState(false);
  const [fallbackApplied, setFallbackApplied] = useState(false);
  const [tapExpression, setTapExpression] = useState(null);
  const tapTimerRef = useRef(null);

  useEffect(() => {
    return () => {
      if (tapTimerRef.current) {
        clearTimeout(tapTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    let active = true;
    let createdObjectUrl = null;

    setBrokenImage(false);
    setFallbackApplied(false);
    if (!imageSource) {
      setObjectUrl(null);
      setLoading(false);
      setErrorMsg('No 2D companion image attached.');
      return () => {};
    }

    if (isPublicCompanionAssetUrl(imageSource)) {
      setObjectUrl(imageSource);
      setLoading(false);
      setErrorMsg(null);
      return () => {};
    }

    setLoading(true);
    setErrorMsg(null);

    fetchProtectedConceptImageUrl(imageSource).then((res) => {
      if (!active) {
        if (res.isObjectUrl && res.objectUrl) {
          URL.revokeObjectURL(res.objectUrl);
        }
        return;
      }

      if (res.objectUrl) {
        if (res.isObjectUrl) {
          createdObjectUrl = res.objectUrl;
        }
        setObjectUrl(res.objectUrl);
        setErrorMsg(null);
      } else {
        setObjectUrl(null);
        if (res.status === 401) {
          setErrorMsg('Sign in again to load this 2D companion image (401).');
        } else if (res.status === 403) {
          setErrorMsg('Access denied for this 2D companion image (403).');
        } else if (res.status === 404) {
          setErrorMsg('2D companion image file is missing on the server (404).');
        } else {
          setErrorMsg(res.error || 'Unable to load 2D companion image.');
        }
      }
      setLoading(false);
    });

    return () => {
      active = false;
      if (createdObjectUrl) {
        URL.revokeObjectURL(createdObjectUrl);
      }
    };
  }, [imageSource]);

  const fallbackInitial = (displayName || 'C').charAt(0).toUpperCase();

  const handleImgError = () => {
    if (fallbackPublicUrl && !fallbackApplied && objectUrl !== fallbackPublicUrl) {
      setFallbackApplied(true);
      setObjectUrl(fallbackPublicUrl);
      return;
    }
    setBrokenImage(true);
  };

  if (variant === 'avatar') {
    if (loading || errorMsg || brokenImage || !objectUrl) {
      return (
        <span style={{ fontFamily: 'var(--font-serif)', fontWeight: 600 }}>
          {fallbackInitial}
        </span>
      );
    }
    return (
      <div className="cv2d-avatar-wrap">
        <img
          src={objectUrl}
          alt={displayName}
          className="cv2d-avatar-image"
          onError={handleImgError}
        />
      </div>
    );
  }

  const effectiveExpression = tapExpression || expression;
  const activeState = resolve2DAnimationClass({
    isSpeaking,
    animationState,
    expression: effectiveExpression
  });
  const clampedAmp = Math.max(0, Math.min(1, Number(speechAmplitude) || 0));
  const stageStyle = {
    height,
    '--cv2d-amp':
      activeState === 'speaking'
        ? clampedAmp > 0
          ? clampedAmp
          : 0.35
        : activeState === 'listening'
          ? clampedAmp
          : 0
  };
  const moodLabel = EXPRESSION_LABELS[activeState] || null;
  const canInteract = interactive && !loading && !errorMsg && !brokenImage && Boolean(objectUrl);

  const handleStageTap = () => {
    if (!canInteract) return;
    if (tapTimerRef.current) {
      clearTimeout(tapTimerRef.current);
    }
    setTapExpression('happy');
    tapTimerRef.current = setTimeout(() => {
      setTapExpression(null);
      tapTimerRef.current = null;
    }, 1600);
    onInteract?.();
  };

  return (
    <div
      className={`cv2d-stage cv2d-stage--${activeState} ${compact ? 'cv2d-stage--compact' : ''} ${embedded ? 'cv2d-stage--embedded' : ''} ${canInteract ? 'cv2d-stage--interactive' : ''}`}
      style={stageStyle}
      data-animation-state={activeState}
      data-expression={activeState}
      data-character-type="2d"
      data-template-id={character?.template_id || undefined}
      onClick={canInteract ? handleStageTap : undefined}
      title={canInteract ? `Tap to cheer ${displayName}` : undefined}
    >
      <div className={`cv2d-aura cv2d-aura--${activeState}`} aria-hidden="true" />

      {showMetadataBadge && (
        <div className="cv2d-badge-row">
          <span className="cv2d-badge">{categoryLabel}</span>
          {moodLabel && (
            <span className={`cv2d-badge cv2d-badge--${activeState}`}>{moodLabel}</span>
          )}
        </div>
      )}

      {canInteract && activeState === 'happy' && (
        <div className="cv2d-reaction-accents cv2d-reaction-accents--happy" aria-hidden="true">
          <span className="cv2d-sparkle cv2d-sparkle--1">✦</span>
          <span className="cv2d-sparkle cv2d-sparkle--2">✦</span>
        </div>
      )}
      {canInteract && activeState === 'surprised' && (
        <div className="cv2d-reaction-accents cv2d-reaction-accents--surprised" aria-hidden="true">
          <span className="cv2d-pop-mark">!</span>
        </div>
      )}
      {canInteract && activeState === 'thinking' && (
        <div className="cv2d-reaction-accents cv2d-reaction-accents--thinking" aria-hidden="true">
          <span className="cv2d-think-dot cv2d-think-dot--1" />
          <span className="cv2d-think-dot cv2d-think-dot--2" />
          <span className="cv2d-think-dot cv2d-think-dot--3" />
        </div>
      )}

      {loading ? (
        <div className="cv2d-state-box" role="status">
          <div className="btn__spinner" style={{ width: 18, height: 18, borderTopColor: '#252623' }} />
          <span>Loading 2D companion...</span>
        </div>
      ) : errorMsg || brokenImage || !objectUrl ? (
        <div className="cv2d-state-box cv2d-state-box--error" role="alert">
          <AlertCircle size={22} color="#B84A3A" aria-hidden="true" />
          <strong>{displayName}</strong>
          <span>{brokenImage ? 'Image could not be decoded.' : errorMsg || '2D companion image unavailable.'}</span>
        </div>
      ) : (
        <div className="cv2d-float-layer">
          <div className="cv2d-breathe-layer">
            <img
              src={objectUrl}
              alt={`${displayName} (${categoryLabel})`}
              className="cv2d-image"
              onError={handleImgError}
            />
          </div>
        </div>
      )}
    </div>
  );
}
